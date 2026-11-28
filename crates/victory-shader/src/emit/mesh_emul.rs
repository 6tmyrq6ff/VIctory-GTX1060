//! Software emulation stages for GPUs without hardware mesh shaders or
//! hardware pixel-shader `SV_Barycentrics` (e.g. NVIDIA Pascal / GTX 1080 Ti).
//!
//! 1. **Emulated mesh shaders (`mesh_emul_vs`)**:
//!    Console mesh shaders (`HwStage::Ms`) are lowered to compute shaders
//!    (`cs_6_6`) that write each vertex's attributes to `u<SLOT_MESH_VERTS>`
//!    and each primitive's 3 global vertex indices (`0xFFFF_FFFF` if culled)
//!    to `u<SLOT_MESH_PRIMS>` in `ROOT_CBV_SPACE`.
//!    [`mesh_emul_vs`] synthesizes a pass-through `vs_6_6` vertex shader drawn
//!    unindexed (`DrawInstanced(groups * max_primitives * 3, 1, 0, 0)`) that
//!    fetches `v_idx = prims[SV_VertexID]` and emits the exact vertex outputs
//!    expected by the paired pixel shader. Because vertices arrive unindexed
//!    (3 per triangle), `corner = SV_VertexID % 3` also provides synthetic
//!    `VICTORY_BARY` barycentrics `(1,0,0) / (0,1,0) / (0,0,1)` directly in
//!    the vertex shader with zero geometry-shader overhead.
//!
//! 2. **Barycentrics geometry pass (`bary_pass_gs`)**:
//!    For standard `VS + PS` pipelines where the translated pixel shader reads
//!    synthetic `VICTORY_BARY` inputs (replacing `SV_Barycentrics` on GPUs
//!    with `BarycentricsSupported == FALSE`), [`bary_pass_gs`] synthesizes a
//!    3-vertex pass-through `gs_6_6` that forwards all vertex outputs and
//!    appends `(1,0,0)`, `(0,1,0)`, `(0,0,1)` for triangle corners 0, 1, 2.

use super::bitcode::{Attr, Bin, Cast, Term, pred};
use super::container::SigElement;
use super::shader::{
    BARY_SEMANTIC, BARY_V1_SEMANTIC, BARY_V2_SEMANTIC, Geometry, SLOT_MESH_PRIMS, SLOT_MESH_VERTS,
    Shader,
};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Layout metadata attached to an emulated mesh shader (`HwStage::Ms` lowered
/// to `cs_6_6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshEmulation {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Tightly packed dwords per emitted vertex in `SLOT_MESH_VERTS`.
    pub vertex_dwords: u32,
    /// Vertex outputs written by the mesh shader (matching the paired PS ISG1).
    pub outputs: Vec<SigElement>,
}

/// Deterministic dword offset for each output element and total vertex dwords.
pub(crate) fn vertex_layout(outputs: &[SigElement]) -> (Vec<u32>, u32) {
    let mut offs = Vec::with_capacity(outputs.len());
    let mut total = 0u32;
    for e in outputs {
        offs.push(total);
        total += u32::from(e.cols);
    }
    (offs, total.max(1))
}

/// Extracts all synthetic [`BARY_SEMANTIC`] input elements declared by a
/// translated pixel shader's `ISG1`.
pub fn ps_bary_elements(ps_dxil: &[u8]) -> Vec<SigElement> {
    let Ok(c) = Container::parse(ps_dxil) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::ISG1) else {
        return Vec::new();
    };
    let Ok(inputs) = super::signature(part.data) else {
        return Vec::new();
    };
    inputs
        .into_iter()
        .filter(|e| e.name == BARY_SEMANTIC && e.row.is_some())
        .collect()
}

/// Extracts all synthetic per-vertex attribute inputs ([`BARY_V1_SEMANTIC`] /
/// [`BARY_V2_SEMANTIC`]) declared by a translated pixel shader's `ISG1` to
/// emulate `attributeAtVertex`.
pub fn ps_vertex_attr_elements(ps_dxil: &[u8]) -> Vec<SigElement> {
    let Ok(c) = Container::parse(ps_dxil) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::ISG1) else {
        return Vec::new();
    };
    let Ok(inputs) = super::signature(part.data) else {
        return Vec::new();
    };
    inputs
        .into_iter()
        .filter(|e| (e.name == BARY_V1_SEMANTIC || e.name == BARY_V2_SEMANTIC) && e.row.is_some())
        .collect()
}

/// Returns true if a translated pixel shader requires synthetic barycentrics
/// or per-vertex attribute forwarding (i.e. `bary_pass_gs` on `VS + PS`).
pub fn ps_needs_bary_gs(ps_dxil: &[u8]) -> bool {
    !ps_bary_elements(ps_dxil).is_empty() || !ps_vertex_attr_elements(ps_dxil).is_empty()
}

/// Finds the source output element matching a `VICTORY_V1`/`VICTORY_V2`
/// `SemanticIndex` (`source_row * 4 + source_col`), returning `(src_id, col_shift)`.
fn find_source_output(outputs: &[SigElement], sem_index: u32) -> Option<(usize, u8)> {
    let src_row = sem_index / 4;
    let src_col = (sem_index % 4) as u8;
    outputs
        .iter()
        .enumerate()
        .find(|(_, o)| o.row == Some(src_row) && o.col == src_col)
        .map(|(id, _)| (id, 0))
        .or_else(|| {
            outputs.iter().enumerate().find_map(|(id, o)| {
                (o.row == Some(src_row) && src_col >= o.col && src_col < o.col + o.cols)
                    .then_some((id, src_col - o.col))
            })
        })
}

/// Synthesizes a `vs_6_6` vertex shader that reads vertices and triangle
/// indices produced by an emulated mesh compute shader (`t<SLOT_MESH_VERTS>`
/// and `t<SLOT_MESH_PRIMS>` in `ROOT_CBV_SPACE`) and emits the exact outputs
/// expected by the paired pixel shader (including any synthetic
/// [`BARY_SEMANTIC`] barycentrics).
///
/// `max_verts` is the exclusive upper bound on valid global vertex indices in
/// `SLOT_MESH_VERTS` (`max_groups * max_vertices`). Any triangle corner whose
/// index is `>= max_verts` (including `0xFFFF_FFFF` culled primitives) takes
/// an early-out branch that writes zero clip-space coordinates (`w = 0`,
/// discarded by the hardware clipper) without issuing any `SLOT_MESH_VERTS`
/// root-SRV loads — preventing out-of-bounds GPU page faults and eliminating
/// wasted VRAM bandwidth on culled triangles.
pub fn mesh_emul_vs(
    emul: &MeshEmulation,
    ps_dxil: Option<&[u8]>,
    max_verts: u32,
) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if emul.outputs.is_empty() {
        return Err(unsupported("an emulated mesh shader without vertex outputs"));
    }
    let (offs, vertex_dwords) = vertex_layout(&emul.outputs);

    let mut outputs = emul.outputs.clone();
    for e in &mut outputs {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => {
                if e.interp == 0 {
                    2
                } else {
                    e.interp
                }
            }
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1u8 << e.cols) - 1;
    }

    // Append any synthetic VICTORY_BARY outputs required by the paired PS.
    let bary_wanted = ps_dxil.map(ps_bary_elements).unwrap_or_default();
    let mut bary_ids = Vec::new();
    for b in bary_wanted {
        if outputs.iter().any(|o| o.row == b.row && o.col == b.col) {
            continue;
        }
        let id = outputs.len();
        outputs.push(SigElement {
            name: b.name,
            index: b.index,
            kind: 0,
            comp: 9,
            interp: if b.interp == 0 { 2 } else { b.interp },
            row: b.row,
            col: 0,
            cols: 3,
            usage: 0x7,
            half: false,
        });
        bary_ids.push(id);
    }

    // Append any synthetic VICTORY_V1 / VICTORY_V2 per-vertex outputs required
    // by the paired PS to emulate `attributeAtVertex`.
    let vattr_wanted = ps_dxil.map(ps_vertex_attr_elements).unwrap_or_default();
    let mut vattr_out: Vec<(usize, Option<(usize, u8)>, u32, u8, u8)> = Vec::new();
    for va in vattr_wanted {
        if outputs.iter().any(|o| o.row == va.row && o.col == va.col) {
            continue;
        }
        let vk = if va.name == BARY_V1_SEMANTIC { 1u32 } else { 2u32 };
        let src = find_source_output(&emul.outputs, va.index);
        let id = outputs.len();
        let cols = va.cols;
        let comp = va.comp;
        outputs.push(SigElement {
            name: va.name,
            index: va.index,
            kind: 0,
            comp,
            interp: 1,
            row: va.row,
            col: 0,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        });
        vattr_out.push((id, src, vk, cols, comp));
    }

    let mut s = Shader::new(false);
    s.inputs = vec![SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    s.outputs = outputs;

    let b = s.entry;
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let void = s.t.void;
    let res_ret_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

    let verts_h = s.root_srv_handle(SLOT_MESH_VERTS);
    let prims_h = s.root_srv_handle(SLOT_MESH_PRIMS);

    // Load SV_VertexID (unindexed: 3 vertices per emitted triangle).
    let zero_i = s.m.i32(0);
    let zero_i8 = s.m.i8(0);
    let one_i8 = s.m.i8(1);
    let undef_i = s.m.undef(i32t);
    let vid = s.op(
        b,
        "loadInput.i32",
        Attr::ReadNone,
        i32t,
        4,
        &[zero_i, zero_i, zero_i8, undef_i],
    );

    // Fetch v_idx = prims[vid] (byte offset = vid << 2).
    let two_i = s.m.i32(2);
    let four_i = s.m.i32(4);
    let prim_byte = s.m.bin(b, Bin::Shl, vid, two_i);
    let prim_ret = s.op(
        b,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_ret_i32,
        139,
        &[prims_h, prim_byte, undef_i, one_i8, four_i],
    );
    let v_idx = s.m.extract(b, prim_ret, 0);

    // Culled triangles carry 0xFFFF_FFFF and any index >= `max_verts` would
    // read past the unbounded root SRV `verts_h`. Branch early so culled or
    // out-of-bounds vertices skip all `verts_h` / `V1` / `V2` VRAM loads.
    let limit_v = s.m.i32(max_verts.max(1));
    let culled = s.m.cmp(b, pred::IUGE, v_idx, limit_v);
    let culled_bb = s.m.new_block();
    let active_bb = s.m.new_block();
    s.m.terminate(b, Term::CondBr(culled, culled_bb, active_bb));

    let zero_f = s.m.f32(0);
    // Culled fast-path: emit zeros (SV_Position = (0,0,0,0) -> clipper culls)
    // with zero VRAM reads from `verts_h`.
    for id in 0..s.outputs.len() {
        let cols = s.outputs[id].cols;
        let comp = s.outputs[id].comp;
        let id_v = s.m.i32(id as u32);
        let (name, val) = if comp == 9 {
            ("storeOutput.f32", zero_f)
        } else {
            ("storeOutput.i32", zero_i)
        };
        for col in 0..cols {
            let col_v = s.m.i8(col);
            s.op(
                culled_bb,
                name,
                Attr::NoUnwind,
                void,
                5,
                &[id_v, zero_i, col_v, val],
            );
        }
    }
    s.m.terminate(culled_bb, Term::Ret);

    // Active vertex path: `v_idx < max_verts` is guaranteed in-bounds.
    let stride_bytes = s.m.i32(vertex_dwords * 4);
    let v_base = s.m.bin(active_bb, Bin::Mul, v_idx, stride_bytes);

    for (id, &off_dw) in offs.iter().enumerate() {
        let cols = s.outputs[id].cols;
        let comp = s.outputs[id].comp;
        let attr_byte = if off_dw == 0 {
            v_base
        } else {
            let off_b = s.m.i32(off_dw * 4);
            s.m.bin(active_bb, Bin::Add, v_base, off_b)
        };
        let mask_v = s.m.i8((1u8 << cols) - 1);
        let ret = s.op(
            active_bb,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_ret_i32,
            139,
            &[verts_h, attr_byte, undef_i, mask_v, four_i],
        );
        let id_v = s.m.i32(id as u32);
        for col in 0..cols {
            let raw = s.m.extract(active_bb, ret, u32::from(col));
            let (name, val) = if comp == 9 {
                ("storeOutput.f32", s.m.cast(active_bb, Cast::Bitcast, raw, f32t))
            } else {
                ("storeOutput.i32", raw)
            };
            let col_v = s.m.i8(col);
            s.op(
                active_bb,
                name,
                Attr::NoUnwind,
                void,
                5,
                &[id_v, zero_i, col_v, val],
            );
        }
    }

    let need_corner = !bary_ids.is_empty() || !vattr_out.is_empty();
    let corner = if need_corner {
        let three_i = s.m.i32(3);
        Some(s.m.bin(active_bb, Bin::URem, vid, three_i))
    } else {
        None
    };

    if let Some(corner) = corner
        && !bary_ids.is_empty()
    {
        let one_i = s.m.i32(1);
        let one_f = s.m.f32(1.0f32.to_bits());
        let is0 = s.m.cmp(active_bb, pred::EQ, corner, zero_i);
        let is1 = s.m.cmp(active_bb, pred::EQ, corner, one_i);
        let is2 = s.m.cmp(active_bb, pred::EQ, corner, two_i);
        let w = [
            s.m.select(active_bb, is0, one_f, zero_f),
            s.m.select(active_bb, is1, one_f, zero_f),
            s.m.select(active_bb, is2, one_f, zero_f),
        ];
        for id in bary_ids {
            let id_v = s.m.i32(id as u32);
            for (col, &val) in w.iter().enumerate() {
                let col_v = s.m.i8(col as u8);
                s.op(
                    active_bb,
                    "storeOutput.f32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero_i, col_v, val],
                );
            }
        }
    }

    if let Some(corner) = corner
        && !vattr_out.is_empty()
    {
        // All three corners of a triangle share `prim_start = vid - corner`.
        // Fetch vertex 1 and vertex 2 indices from `prims` once, bounds-check
        // against `limit_v`, and read the requested attributes from `verts`.
        let prim_start = s.m.bin(active_bb, Bin::Sub, vid, corner);
        let mut vk_bases = [None; 3];
        for &(_, _, vk, _, _) in &vattr_out {
            let k = vk as usize;
            if vk_bases[k].is_none() {
                let k_v = s.m.i32(vk);
                let p_vid = s.m.bin(active_bb, Bin::Add, prim_start, k_v);
                let p_byte = s.m.bin(active_bb, Bin::Shl, p_vid, two_i);
                let p_ret = s.op(
                    active_bb,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    res_ret_i32,
                    139,
                    &[prims_h, p_byte, undef_i, one_i8, four_i],
                );
                let idx = s.m.extract(active_bb, p_ret, 0);
                let c_k = s.m.cmp(active_bb, pred::IUGE, idx, limit_v);
                let safe = s.m.select(active_bb, c_k, zero_i, idx);
                let base = s.m.bin(active_bb, Bin::Mul, safe, stride_bytes);
                vk_bases[k] = Some(base);
            }
        }
        for (out_id, src, vk, cols, comp) in vattr_out {
            let id_v = s.m.i32(out_id as u32);
            if let Some((src_id, col_shift)) = src {
                let vk_base = vk_bases[vk as usize].expect("vk base loaded");
                let off_dw = offs[src_id] + u32::from(col_shift);
                let attr_byte = if off_dw == 0 {
                    vk_base
                } else {
                    let off_b = s.m.i32(off_dw * 4);
                    s.m.bin(active_bb, Bin::Add, vk_base, off_b)
                };
                let mask_v = s.m.i8((1u8 << cols) - 1);
                let ret = s.op(
                    active_bb,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    res_ret_i32,
                    139,
                    &[verts_h, attr_byte, undef_i, mask_v, four_i],
                );
                for col in 0..cols {
                    let raw = s.m.extract(active_bb, ret, u32::from(col));
                    let (name, val) = if comp == 9 {
                        ("storeOutput.f32", s.m.cast(active_bb, Cast::Bitcast, raw, f32t))
                    } else {
                        ("storeOutput.i32", raw)
                    };
                    let col_v = s.m.i8(col);
                    s.op(
                        active_bb,
                        name,
                        Attr::NoUnwind,
                        void,
                        5,
                        &[id_v, zero_i, col_v, val],
                    );
                }
            } else {
                let (name, val) = if comp == 9 {
                    ("storeOutput.f32", zero_f)
                } else {
                    ("storeOutput.i32", zero_i)
                };
                for col in 0..cols {
                    let col_v = s.m.i8(col);
                    s.op(
                        active_bb,
                        name,
                        Attr::NoUnwind,
                        void,
                        5,
                        &[id_v, zero_i, col_v, val],
                    );
                }
            }
        }
    }

    s.m.terminate(active_bb, Term::Ret);
    Ok(s.finish())
}

/// Synthesizes a 3-vertex pass-through `gs_6_6` geometry shader for a regular
/// `VS + PS` pipeline whose pixel shader reads synthetic [`BARY_SEMANTIC`]
/// barycentrics (replacing hardware `SV_Barycentrics`).
pub fn bary_pass_gs(vs_dxil: &[u8], ps_dxil: &[u8]) -> Result<Vec<u8>, ShaderError> {
    const VERTICES: u32 = 3;
    const MAX_SCALARS: u32 = 1024;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };

    let sig = |dxil: &[u8], fourcc| -> Result<Vec<SigElement>, ShaderError> {
        let c = Container::parse(dxil)?;
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let mut inputs = sig(vs_dxil, FourCC::OSG1)?;
    let ps_inputs = sig(ps_dxil, FourCC::ISG1)?;
    if inputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported("a barycentrics pass-through output without a register"));
    }
    for e in &mut inputs {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => {
                if e.interp == 0 {
                    2
                } else {
                    e.interp
                }
            }
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1u8 << e.cols) - 1;
    }

    let mut outputs = inputs.clone();
    let mut bary_ids = Vec::new();
    for b in ps_inputs
        .iter()
        .filter(|e| e.name == BARY_SEMANTIC && e.row.is_some())
    {
        if outputs.iter().any(|o| o.row == b.row && o.col == b.col) {
            continue;
        }
        let id = outputs.len();
        outputs.push(SigElement {
            name: b.name.clone(),
            index: b.index,
            kind: 0,
            comp: 9,
            interp: if b.interp == 0 { 2 } else { b.interp },
            row: b.row,
            col: 0,
            cols: 3,
            usage: 0x7,
            half: false,
        });
        bary_ids.push(id);
    }

    // Forward synthetic VICTORY_V1 / VICTORY_V2 per-vertex outputs for
    // `attributeAtVertex` emulation.
    let mut vattr_out: Vec<(usize, Option<(usize, u8)>, u32, u8, u8)> = Vec::new();
    for va in ps_inputs
        .iter()
        .filter(|e| (e.name == BARY_V1_SEMANTIC || e.name == BARY_V2_SEMANTIC) && e.row.is_some())
    {
        if outputs.iter().any(|o| o.row == va.row && o.col == va.col) {
            continue;
        }
        let vk = if va.name == BARY_V1_SEMANTIC { 1u32 } else { 2u32 };
        let src = find_source_output(&inputs, va.index);
        let id = outputs.len();
        let cols = va.cols;
        let comp = va.comp;
        outputs.push(SigElement {
            name: va.name.clone(),
            index: va.index,
            kind: 0,
            comp,
            interp: 1,
            row: va.row,
            col: 0,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        });
        vattr_out.push((id, src, vk, cols, comp));
    }

    // Forward SV_PrimitiveID if the PS declares it (the GS stage owns it).
    let prim_wanted = ps_inputs
        .iter()
        .find(|e| e.kind == 10 && e.row.is_some())
        .filter(|_| !outputs.iter().any(|o| o.kind == 10));
    let prim_id_out = match prim_wanted {
        Some(e) => {
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return Err(unsupported("barycentrics GS primitive id clashes with vertex output"));
            }
            let id = outputs.len();
            outputs.push(SigElement {
                interp: 1,
                usage: (1u8 << e.cols) - 1,
                ..e.clone()
            });
            Some(id)
        }
        None => None,
    };

    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * VERTICES > MAX_SCALARS {
        return Err(unsupported("barycentrics GS exceeds max geometry output scalars"));
    }

    let mut s = Shader::new(false);
    s.geometry = Some(Geometry {
        max_vertices: VERTICES,
    });
    s.inputs = inputs;
    s.outputs = outputs;

    let b = s.entry;
    let zero_i = s.m.i32(0);
    let zero_f = s.m.f32(0);
    let one_f = s.m.f32(1.0f32.to_bits());
    let void = s.t.void;
    let i32t = s.t.i32;

    let prim_val = prim_id_out.map(|_| s.op(b, "primitiveID.i32", Attr::ReadNone, i32t, 108, &[]));
    let stream0 = s.m.i8(0);

    for v in 0..3u32 {
        let v_val = s.m.i32(v);
        for id in 0..s.inputs.len() {
            let cols = s.inputs[id].cols;
            let is_f = s.inputs[id].comp == 9;
            let (lname, sname, ty) = if is_f {
                ("loadInput.f32", "storeOutput.f32", s.t.f32)
            } else {
                ("loadInput.i32", "storeOutput.i32", i32t)
            };
            let id_v = s.m.i32(id as u32);
            for col in 0..cols {
                let col_v = s.m.i8(col);
                let val = s.op(
                    b,
                    lname,
                    Attr::ReadNone,
                    ty,
                    4,
                    &[id_v, zero_i, col_v, v_val],
                );
                s.op(
                    b,
                    sname,
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero_i, col_v, val],
                );
            }
        }
        for &id in &bary_ids {
            let id_v = s.m.i32(id as u32);
            for col in 0..3u8 {
                let col_v = s.m.i8(col);
                let val = if u32::from(col) == v { one_f } else { zero_f };
                s.op(
                    b,
                    "storeOutput.f32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero_i, col_v, val],
                );
            }
        }
        for &(out_id, src, vk, cols, comp) in &vattr_out {
            let out_v = s.m.i32(out_id as u32);
            let is_f = comp == 9;
            let (lname, sname, ty) = if is_f {
                ("loadInput.f32", "storeOutput.f32", s.t.f32)
            } else {
                ("loadInput.i32", "storeOutput.i32", i32t)
            };
            if let Some((src_id, col_shift)) = src {
                let src_v = s.m.i32(src_id as u32);
                let vk_v = s.m.i32(vk);
                for col in 0..cols {
                    let in_col_v = s.m.i8(col + col_shift);
                    let out_col_v = s.m.i8(col);
                    let val = s.op(b, lname, Attr::ReadNone, ty, 4, &[src_v, zero_i, in_col_v, vk_v]);
                    s.op(b, sname, Attr::NoUnwind, void, 5, &[out_v, zero_i, out_col_v, val]);
                }
            } else {
                let z = if is_f { zero_f } else { zero_i };
                for col in 0..cols {
                    let out_col_v = s.m.i8(col);
                    s.op(b, sname, Attr::NoUnwind, void, 5, &[out_v, zero_i, out_col_v, z]);
                }
            }
        }
        if let (Some(id), Some(pid)) = (prim_id_out, prim_val) {
            let id_v = s.m.i32(id as u32);
            s.op(
                b,
                "storeOutput.i32",
                Attr::NoUnwind,
                void,
                5,
                &[id_v, zero_i, stream0, pid],
            );
        }
        s.op(b, "emitStream", Attr::NoUnwind, void, 97, &[stream0]);
    }
    s.op(b, "cutStream", Attr::NoUnwind, void, 98, &[stream0]);
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(name: &str, index: u32, kind: u8, comp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp: if kind == 3 { 4 } else if comp == 9 { 2 } else { 1 },
            row: Some(row),
            col: 0,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn mesh_emul_vs_emits_valid_dxil_with_barycentrics() {
        let outputs = vec![
            elem("SV_Position", 0, 3, 9, 0, 4),
            elem("TEXCOORD", 0, 0, 9, 1, 4),
            elem("TEXCOORD", 1, 0, 5, 2, 2),
        ];
        let (_, vd) = vertex_layout(&outputs);
        assert_eq!(vd, 10);
        let emul = MeshEmulation {
            max_vertices: 64,
            max_primitives: 126,
            vertex_dwords: vd,
            outputs: outputs.clone(),
        };
        // Minimal PS with VICTORY_BARY at row 30 and VICTORY_V1/V2 for row 1.
        let mut ps = Shader::new(true);
        ps.inputs = vec![
            elem("SV_Position", 0, 3, 9, 0, 4),
            elem(BARY_SEMANTIC, 0, 0, 9, 30, 3),
            SigElement {
                interp: 1,
                ..elem(BARY_V1_SEMANTIC, 4, 0, 9, 29, 4)
            },
            SigElement {
                interp: 1,
                ..elem(BARY_V2_SEMANTIC, 4, 0, 9, 28, 4)
            },
        ];
        ps.outputs = vec![SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        }];
        let ps_b = ps.entry;
        let zf = ps.m.f32(0);
        let zi = ps.m.i32(0);
        let void = ps.t.void;
        for c in 0..4u8 {
            let cv = ps.m.i8(c);
            ps.op(ps_b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[zi, zi, cv, zf]);
        }
        ps.m.terminate(ps_b, Term::Ret);
        let ps_dxil = ps.finish();

        let vs = mesh_emul_vs(&emul, Some(&ps_dxil), 64).unwrap();
        let c = Container::parse(&vs).unwrap();
        // Vertex shader (kind 1), SM 6.6.
        assert_eq!(c.part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 1, 0]);
        let osg = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert_eq!(osg.len(), 6);
        assert!(osg.iter().any(|e| e.name == BARY_SEMANTIC && e.row == Some(30)));
        assert!(osg.iter().any(|e| e.name == BARY_V1_SEMANTIC && e.row == Some(29)));
        assert!(osg.iter().any(|e| e.name == BARY_V2_SEMANTIC && e.row == Some(28)));

        // Also test bary_pass_gs on that VS + PS pair.
        let gs = bary_pass_gs(&mesh_emul_vs(&emul, None, 64).unwrap(), &ps_dxil).unwrap();
        let gc = Container::parse(&gs).unwrap();
        assert_eq!(gc.part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 2, 0]);

        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.clone()).unwrap();
            v.validate(&mut gs.clone()).unwrap();
        }
    }
}
