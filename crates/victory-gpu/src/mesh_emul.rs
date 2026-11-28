//! Software mesh-shader emulation runtime for GPUs without hardware
//! `DispatchMesh` (e.g. NVIDIA Pascal / GTX 1080 Ti).
//!
//! Each emulated mesh pipeline consists of:
//! - a compute shader (`cs_6_6`) lowered from the console mesh shader, writing
//!   vertex attributes to `verts` (`u<SLOT_MESH_VERTS>`) and triangle vertex
//!   indices (`0xFFFF_FFFF` when culled) to `prims` (`u<SLOT_MESH_PRIMS>`),
//! - a synthesized vertex shader (`vs_6_6`) that reads `verts` and `prims` as
//!   raw SRVs and outputs the exact attributes (plus synthetic `VICTORY_BARY`
//!   barycentrics if needed) expected by the paired pixel shader.
//!
//! To maximize GPU 3D utilization and avoid serializing consecutive mesh draws:
//! - Eight independent `(verts, prims)` scratch slots plus a shared indirect
//!   argument array form a ring buffer so consecutive mesh draws do not depend
//!   on each other's scratch resources and multi-record indirect calls run in
//!   batched compute -> graphics chunks of up to 8 records.
//! - Each `HostList` tracks the current D3D12 resource state of every slot via
//!   [`ListSlots`]: slots transition directly between `UNORDERED_ACCESS` and
//!   `NON_PIXEL_SHADER_RESOURCE` / `INDIRECT_ARGUMENT` within a command list
//!   (no mid-list `COMMON` round-trips), and return to `COMMON` once in a
//!   single batched barrier when the command list closes.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::s;

use crate::host::{host, transition};

/// Number of independent ring-buffered scratch slots (16 slots let cross-call
/// deferred mesh batching run up to 16 mesh CS dispatches concurrently across
/// GPU SMs before one Compute -> Graphics barrier and VS+PS wave while keeping
/// scratch VRAM compact at 240 MiB on 11 GB cards).
pub(crate) const SLOTS: usize = 16;
/// Maximum indirect mesh records translated per `ExecuteIndirect` call.
pub(crate) const MAX_RECORDS: u32 = 64;
/// Jobs per pre-pass batched indirect mesh args table (matches `indirect::batch`).
pub(crate) const BATCH_JOBS: u32 = crate::indirect::batch::JOBS;
/// Upload bytes of one pre-pass batched indirect mesh args table.
pub(crate) const BATCH_TABLE: u64 = crate::indirect::batch::TABLE;
/// Source buffers bound by one pre-pass batched indirect mesh args pass.
pub(crate) const BATCH_SOURCES: usize = crate::indirect::batch::SOURCES;
/// Default vertex attribute scratch size per slot (12 MiB; 192 MiB across 16 slots,
/// fitting >= 690 groups even for worst-case 71-dword shaders).
const DEFAULT_VERTS_MB: u64 = 12;
/// Default primitive index scratch size per slot (3 MiB; 48 MiB across 16 slots).
const DEFAULT_PRIMS_MB: u64 = 3;
/// Byte stride per indirect record in [`Scratch::args`] (Dispatch 12 B + pad 4 B + Draw 16 B).
pub(crate) const ARGS_STRIDE: u64 = 32;
/// Total indirect argument buffer size holding up to [`MAX_RECORDS`] records.
const ARGS_BYTES: u64 = MAX_RECORDS as u64 * ARGS_STRIDE;
/// Default emulated meshlet group budget per command list (`262_144` groups =
/// `512` budget units/group against the shared `2^27` list budget). High enough
/// that dense 7,000+ draw indoor/outdoor scenes never exhaust the shared budget
/// and drop shadow-caster walls or tiled lighting passes, while still guarding
/// against corrupt `0xFFFF_FFFF` counts causing 2s Windows TDR hangs.
const DEFAULT_LIST_BUDGET_GROUPS: u32 = 262_144;
/// Small direct/indirect mesh draws (e.g. sky dome `MSNC_vs_sky_main`) at or
/// below this group count are always granted so dense world geometry never
/// starves the skybox at the end of a command list.
pub(crate) const SKY_SAFE_GROUPS: u32 = 32;

const ARGS_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint src_offset;
    uint stride;
    uint records;
    uint max_groups;
    uint max_primitives;
    uint has_count;
    uint count_offset;
    uint cost_per_group;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWStructuredBuffer<uint> dst_args : register(u0);
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint rec = id.x;
    if (rec >= records) {
        return;
    }
    uint gx = 0u;
    bool active = true;
    if (has_count != 0u) {
        active = rec < count_buf.Load(count_offset);
    }
    if (active) {
        uint3 g = src_args.Load3(src_offset + rec * stride);
        // Console mesh dispatches are 1D; reject unwritten/corrupt slots whose
        // y/z counts look like garbage bit patterns or whose x exceeds 65,535.
        if (g.x > 0u && g.x <= 65535u && g.y > 0u && g.y <= 64u && g.z > 0u && g.z <= 64u) {
            gx = min(g.x, max_groups);
        }
    }
    if (gx > 32u && cost_per_group > 0u) {
        // Charge larger draws against the list's shared GPU TDR budget (`budget[0]`),
        // clamping `gx` to whatever remains while always letting tiny passes
        // (<= 32 groups, e.g. sky dome) run so dense geometry never drops the skybox.
        uint cur;
        InterlockedOr(budget[0], 0u, cur);
        uint granted = 0u;
        while (cur < BUDGET) {
            uint rem_groups = (BUDGET - cur) / cost_per_group;
            if (rem_groups == 0u) {
                break;
            }
            uint take = min(gx, rem_groups);
            uint next = cur + take * cost_per_group;
            uint prev;
            InterlockedCompareExchange(budget[0], cur, next, prev);
            if (prev == cur) {
                granted = take;
                break;
            }
            cur = prev;
        }
        gx = granted;
    }
    uint base = rec * 8u;
    // Dispatch indirect args at byte offset `rec * 32` (12 bytes).
    dst_args[base + 0u] = gx;
    dst_args[base + 1u] = gx > 0u ? 1u : 0u;
    dst_args[base + 2u] = gx > 0u ? 1u : 0u;
    dst_args[base + 3u] = 0u;
    // DrawInstanced indirect args at byte offset `rec * 32 + 16` (16 bytes).
    dst_args[base + 4u] = gx * max_primitives * 3u;
    dst_args[base + 5u] = gx > 0u ? 1u : 0u;
    dst_args[base + 6u] = 0u;
    dst_args[base + 7u] = 0u;
}
"#;

const BATCH_ARGS_HLSL: &str = r#"
cbuffer BatchParams : register(b0) {
    uint cost_per_group;
    uint unused_pad;
};
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// Count at byte 0 (16 B header), then per job (16 B):
// job.x = (src_idx & 3) | (max_primitives << 16)
// job.y = src_offset (bytes)
// job.z = max_groups
// job.w = dst_byte_offset (bytes, multiple of 32)
ByteAddressBuffer jobs : register(t4);
RWStructuredBuffer<uint> dst_args : register(u0);
RWStructuredBuffer<uint> budget : register(u1);
static const uint BUDGET = 1u << 27;

uint3 load3(uint source, uint at) {
    if (source == 0u) return src0.Load3(at);
    if (source == 1u) return src1.Load3(at);
    if (source == 2u) return src2.Load3(at);
    return src3.Load3(at);
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint count = jobs.Load(0);
    if (id.x >= count) {
        return;
    }
    uint4 job = jobs.Load4(16u + id.x * 16u);
    uint src_idx = job.x & 3u;
    uint max_prims = job.x >> 16u;
    uint3 g = load3(src_idx, job.y);
    uint gx = 0u;
    if (g.x > 0u && g.x <= 65535u && g.y > 0u && g.y <= 64u && g.z > 0u && g.z <= 64u) {
        gx = min(g.x, job.z);
    }
    if (gx > 32u && cost_per_group > 0u) {
        uint cur;
        InterlockedOr(budget[0], 0u, cur);
        uint granted = 0u;
        while (cur < BUDGET) {
            uint rem_groups = (BUDGET - cur) / cost_per_group;
            if (rem_groups == 0u) {
                break;
            }
            uint take = min(gx, rem_groups);
            uint next = cur + take * cost_per_group;
            uint prev;
            InterlockedCompareExchange(budget[0], cur, next, prev);
            if (prev == cur) {
                granted = take;
                break;
            }
            cur = prev;
        }
        gx = granted;
    }
    uint base = job.w >> 2u;
    // Dispatch indirect args at byte offset `job.w` (12 bytes).
    dst_args[base + 0u] = gx;
    dst_args[base + 1u] = gx > 0u ? 1u : 0u;
    dst_args[base + 2u] = gx > 0u ? 1u : 0u;
    dst_args[base + 3u] = 0u;
    // DrawInstanced indirect args at byte offset `job.w + 16` (16 bytes).
    dst_args[base + 4u] = gx * max_prims * 3u;
    dst_args[base + 5u] = gx > 0u ? 1u : 0u;
    dst_args[base + 6u] = 0u;
    dst_args[base + 7u] = 0u;
}
"#;

/// One independent ring-buffer slot of GPU geometry scratch buffers.
pub(crate) struct Slot {
    pub(crate) verts: ID3D12Resource,
    pub(crate) verts_gpu: u64,
    pub(crate) prims: ID3D12Resource,
    pub(crate) prims_gpu: u64,
}

/// Process-lifetime GPU scratch ring and indirect helpers for emulated mesh
/// draws.
pub(crate) struct Scratch {
    pub(crate) slots: [Slot; SLOTS],
    pub(crate) args: ID3D12Resource,
    pub(crate) args_gpu: u64,
    args_root: ID3D12RootSignature,
    args_pso: ID3D12PipelineState,
    batch_args_root: ID3D12RootSignature,
    batch_args_pso: ID3D12PipelineState,
    pub(crate) dispatch_sig: ID3D12CommandSignature,
    pub(crate) draw_sig: ID3D12CommandSignature,
}

// SAFETY: D3D12 resources, pipelines, root signatures and command signatures
// are free-threaded; all fields are immutable after initialization.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

/// Per-`HostList` tracked resource states for the emulated mesh scratch ring.
///
/// Every command list starts and ends with all slots and the shared indirect
/// argument array in `COMMON`, while keeping them in
/// `NON_PIXEL_SHADER_RESOURCE` / `INDIRECT_ARGUMENT` between draws inside the
/// list.
pub(crate) struct ListSlots {
    next: usize,
    used: bool,
    geom: [D3D12_RESOURCE_STATES; SLOTS],
    args: D3D12_RESOURCE_STATES,
}

impl Default for ListSlots {
    fn default() -> Self {
        Self {
            next: 0,
            used: false,
            geom: [D3D12_RESOURCE_STATE_COMMON; SLOTS],
            args: D3D12_RESOURCE_STATE_COMMON,
        }
    }
}

/// Fixed-capacity stack barrier buffer (zero heap allocations on hot mesh paths).
struct BarrierBuf<const N: usize> {
    buf: [std::mem::MaybeUninit<D3D12_RESOURCE_BARRIER>; N],
    len: usize,
}

impl<const N: usize> BarrierBuf<N> {
    fn new() -> Self {
        Self {
            buf: [const { std::mem::MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    fn push(&mut self, barrier: D3D12_RESOURCE_BARRIER) {
        debug_assert!(self.len < N);
        if self.len < N {
            self.buf[self.len].write(barrier);
            self.len += 1;
        }
    }

    fn as_slice(&self) -> &[D3D12_RESOURCE_BARRIER] {
        // SAFETY: `buf[..len]` elements were initialized via `MaybeUninit::write`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast(), self.len) }
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const N: usize> Drop for BarrierBuf<N> {
    fn drop(&mut self) {
        for slot in &mut self.buf[..self.len] {
            // SAFETY: initialized via `MaybeUninit::write`.
            unsafe { slot.assume_init_drop() };
        }
    }
}

impl ListSlots {
    /// Resets tracked slot states when a `HostList` is reset.
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns the next scratch slot index in round-robin order.
    pub(crate) fn next_slot(&mut self) -> usize {
        let s = self.next;
        self.next = (self.next + 1) % SLOTS;
        s
    }

    /// Transitions `verts`/`prims` for every slot in `slots` into
    /// `UNORDERED_ACCESS` in a single batched barrier.
    pub(crate) fn begin_geom_chunk(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        s: &Scratch,
        slots: &[usize],
    ) {
        self.used = true;
        let mut barriers = BarrierBuf::<{ SLOTS * 2 }>::new();
        for &slot in slots {
            let before = self.geom[slot];
            if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                let target = &s.slots[slot];
                barriers.push(transition(
                    &target.verts,
                    before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                barriers.push(transition(
                    &target.prims,
                    before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
                self.geom[slot] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
        }
        if !barriers.is_empty() {
            // SAFETY: an open command list and process-lifetime scratch resources.
            unsafe { l.ResourceBarrier(barriers.as_slice()) };
        }
    }

    /// Transitions [`Scratch::args`] into `UNORDERED_ACCESS` (optionally
    /// preceded by one global UAV barrier when earlier compute work may have
    /// written the title's indirect argument or count buffer).
    pub(crate) fn begin_args(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        s: &Scratch,
        uav_wait: bool,
    ) {
        self.used = true;
        let mut barriers = BarrierBuf::<2>::new();
        if uav_wait {
            barriers.push(uav_barrier());
        }
        if self.args != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            barriers.push(transition(
                &s.args,
                self.args,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            self.args = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        if !barriers.is_empty() {
            // SAFETY: an open command list and process-lifetime scratch resources.
            unsafe { l.ResourceBarrier(barriers.as_slice()) };
        }
    }

    /// Transitions [`Scratch::args`] from `UNORDERED_ACCESS` to
    /// `INDIRECT_ARGUMENT`. The state transition synchronizes `args_pso` writes.
    pub(crate) fn args_to_indirect(&mut self, l: &ID3D12GraphicsCommandList, s: &Scratch) {
        if self.args != D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT {
            let b = [transition(
                &s.args,
                self.args,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )];
            self.args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
            // SAFETY: an open command list and process-lifetime scratch resources.
            unsafe { l.ResourceBarrier(&b) };
        }
    }

    /// Transitions `verts`/`prims` for every slot in `slots` from
    /// `UNORDERED_ACCESS` to `NON_PIXEL_SHADER_RESOURCE`.
    pub(crate) fn cs_to_vs_chunk(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        s: &Scratch,
        slots: &[usize],
    ) {
        let mut barriers = BarrierBuf::<{ SLOTS * 2 }>::new();
        for &slot in slots {
            let before = self.geom[slot];
            if before != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
                let target = &s.slots[slot];
                barriers.push(transition(
                    &target.verts,
                    before,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
                barriers.push(transition(
                    &target.prims,
                    before,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
                self.geom[slot] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }
        }
        if !barriers.is_empty() {
            // SAFETY: an open command list and process-lifetime scratch resources.
            unsafe { l.ResourceBarrier(barriers.as_slice()) };
        }
    }

    /// Transitions every scratch buffer touched by this list back to `COMMON`
    /// right before `ID3D12GraphicsCommandList::Close()`.
    pub(crate) fn close_slots(&mut self, l: &ID3D12GraphicsCommandList, s: &Scratch) {
        if !self.used {
            return;
        }
        let mut barriers = BarrierBuf::<{ SLOTS * 2 + 1 }>::new();
        for slot in 0..SLOTS {
            let target = &s.slots[slot];
            let g = self.geom[slot];
            if g != D3D12_RESOURCE_STATE_COMMON {
                barriers.push(transition(&target.verts, g, D3D12_RESOURCE_STATE_COMMON));
                barriers.push(transition(&target.prims, g, D3D12_RESOURCE_STATE_COMMON));
                self.geom[slot] = D3D12_RESOURCE_STATE_COMMON;
            }
        }
        if self.args != D3D12_RESOURCE_STATE_COMMON {
            barriers.push(transition(&s.args, self.args, D3D12_RESOURCE_STATE_COMMON));
            self.args = D3D12_RESOURCE_STATE_COMMON;
        }
        self.used = false;
        if !barriers.is_empty() {
            // SAFETY: an open command list and process-lifetime scratch resources.
            unsafe { l.ResourceBarrier(barriers.as_slice()) };
        }
    }

    /// Whether any emulated mesh scratch buffer was transitioned in this list.
    pub(crate) fn any_used(&self) -> bool {
        self.used
    }
}

/// Maximum emulated meshlet groups allowed per command list (`0`: unlimited).
/// Defaults to `16_384` (`VICTORY_MESH_LIST_BUDGET_GROUPS`) so object-dense
/// lists stay comfortably inside Windows' 2-second TDR limit on Pascal GPUs.
pub(crate) fn list_budget_groups() -> u32 {
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_MESH_LIST_BUDGET_GROUPS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_LIST_BUDGET_GROUPS)
    })
}

fn scratch_sizes() -> (u64, u64) {
    static SIZES: OnceLock<(u64, u64)> = OnceLock::new();
    *SIZES.get_or_init(|| {
        let parse = |var: &str, default: u64, min: u64, max: u64| {
            std::env::var(var)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
                .clamp(min, max)
                << 20
        };
        (
            parse("VICTORY_MESH_VERTS_MB", DEFAULT_VERTS_MB, 8, 128),
            parse("VICTORY_MESH_PRIMS_MB", DEFAULT_PRIMS_MB, 2, 32),
        )
    })
}

/// Maximum number of meshlet threadgroups that fit in one scratch slot for a
/// mesh shader with the given vertex/primitive maxima and stride.
pub(crate) fn max_groups(max_vertices: u32, max_primitives: u32, vertex_dwords: u32) -> u32 {
    let (verts_bytes, prims_bytes) = scratch_sizes();
    let v_per_group = u64::from(max_vertices.max(1)) * u64::from(vertex_dwords.max(1)) * 4;
    let p_per_group = u64::from(max_primitives.max(1)) * 12;
    let by_v = verts_bytes / v_per_group;
    let by_p = prims_bytes / p_per_group;
    // Keep `groups * max_primitives * 3` within `u32::MAX`.
    let by_draw = u64::from(u32::MAX / 3) / u64::from(max_primitives.max(1));
    by_v.min(by_p).min(by_draw).min(65_535).max(1) as u32
}

/// Returns the shared mesh-emulation scratch ring for the host device.
pub(crate) fn scratch() -> Option<&'static Scratch> {
    static SCRATCH: OnceLock<Option<Scratch>> = OnceLock::new();
    SCRATCH
        .get_or_init(|| {
            let device = &host()?.device;
            match Scratch::new(device) {
                Ok(s) => {
                    let (vb, pb) = scratch_sizes();
                    tracing::info!(
                        slots = SLOTS,
                        verts_mb_per_slot = vb >> 20,
                        prims_mb_per_slot = pb >> 20,
                        total_mb = ((vb + pb) * SLOTS as u64) >> 20,
                        "mesh-shader software emulation scratch ring ready"
                    );
                    Some(s)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "failed to create mesh-emulation scratch ring");
                    None
                }
            }
        })
        .as_ref()
}

fn default_uav_buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: plain default-heap buffer allocation in initial state COMMON.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )?;
    }
    resource.ok_or_else(windows::core::Error::empty)
}

fn build_args_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let view = |kind: D3D12_ROOT_PARAMETER_TYPE, register: u32| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: if kind == D3D12_ROOT_PARAMETER_TYPE_UAV {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                } else {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                },
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 8,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        constants,
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: `desc` points at live `params`; blobs are read before release.
    unsafe {
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("mesh_emul args root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

fn build_batch_args_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let view = |kind: D3D12_ROOT_PARAMETER_TYPE, register: u32| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: if kind == D3D12_ROOT_PARAMETER_TYPE_UAV {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                } else {
                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                },
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let constants = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 2,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        constants,
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 3),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 4),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: `desc` points at live `params`; blobs are read before release.
    unsafe {
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("mesh_emul batch args root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

fn build_args_pso_from(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    source: &str,
    label: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source and entry names live through the call.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("mesh_emul_args"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("{label}: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: bytecode blob and root signature live through PSO creation.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })
    }
}

fn build_args_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> windows::core::Result<ID3D12PipelineState> {
    build_args_pso_from(device, root, ARGS_HLSL, "mesh_emul args shader")
}

fn command_signature(
    device: &ID3D12Device,
    kind: D3D12_INDIRECT_ARGUMENT_TYPE,
    stride: u32,
) -> windows::core::Result<ID3D12CommandSignature> {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &arg,
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: `desc` points at live `arg`.
    unsafe { device.CreateCommandSignature(&desc, None, &mut sig)? };
    sig.ok_or_else(windows::core::Error::empty)
}

impl Scratch {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let (verts_bytes, prims_bytes) = scratch_sizes();
        let mut slots_vec = Vec::with_capacity(SLOTS);
        for i in 0..SLOTS {
            let verts = default_uav_buffer(device, verts_bytes)?;
            let prims = default_uav_buffer(device, prims_bytes)?;
            // SAFETY: live default-heap buffer resources.
            let (verts_gpu, prims_gpu) = unsafe {
                (
                    verts.GetGPUVirtualAddress(),
                    prims.GetGPUVirtualAddress(),
                )
            };
            crate::host::name(&verts, || format!("victory mesh_emul verts[{i}]"));
            crate::host::name(&prims, || format!("victory mesh_emul prims[{i}]"));
            slots_vec.push(Slot {
                verts,
                verts_gpu,
                prims,
                prims_gpu,
            });
        }
        let args = default_uav_buffer(device, ARGS_BYTES)?;
        // SAFETY: live default-heap buffer resource.
        let args_gpu = unsafe { args.GetGPUVirtualAddress() };
        crate::host::name(&args, || "victory mesh_emul args".to_owned());
        let slots: [Slot; SLOTS] = slots_vec
            .try_into()
            .unwrap_or_else(|_| unreachable!("exactly SLOTS elements pushed"));
        let args_root = build_args_root(device)?;
        let args_pso = build_args_pso(device, &args_root)?;
        let batch_args_root = build_batch_args_root(device)?;
        let batch_args_pso = build_args_pso_from(
            device,
            &batch_args_root,
            BATCH_ARGS_HLSL,
            "mesh_emul batch args shader",
        )?;
        let dispatch_sig =
            command_signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?;
        let draw_sig = command_signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16)?;
        Ok(Self {
            slots,
            args,
            args_gpu,
            args_root,
            args_pso,
            batch_args_root,
            batch_args_pso,
            dispatch_sig,
            draw_sig,
        })
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Validates alignment for an indirect mesh record before recording barriers.
pub(crate) fn valid_indirect_layout(
    stride: u32,
    src_offset: u64,
    count_offset: Option<u64>,
) -> bool {
    stride >= 12
        && stride.is_multiple_of(4)
        && src_offset.is_multiple_of(4)
        && count_offset.is_none_or(|off| off.is_multiple_of(4))
}

/// Translates `records` (`1..=MAX_RECORDS`) indirect mesh dispatch records into
/// paired `Dispatch` (offset `rec * 32`) and `DrawInstanced` (offset
/// `rec * 32 + 16`) indirect arguments inside [`Scratch::args`] in a single
/// 64-thread compute dispatch, charging against `budget_gpu` to keep every
/// command list inside Windows' 2-second TDR limit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_indirect_args_batch(
    l: &ID3D12GraphicsCommandList,
    s: &Scratch,
    (src, base_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    records: u32,
    stride: u32,
    max_groups: u32,
    max_primitives: u32,
    budget_gpu: Option<u64>,
) -> bool {
    if records == 0 || records > MAX_RECORDS {
        return false;
    }
    let Some(span) = u64::from(records - 1)
        .checked_mul(u64::from(stride))
        .and_then(|d| d.checked_add(12))
    else {
        return false;
    };
    // SAFETY: live D3D12 buffer resource.
    let src_base = unsafe { src.GetGPUVirtualAddress() };
    if !src_base.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, src_off32) = match base_offset
        .checked_add(span)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, base_offset as u32),
        None => {
            if span > u64::from(u32::MAX) {
                return false;
            }
            let Some(rebased) = src_base.checked_add(base_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_off32) = match count {
        Some((buf, off)) => {
            // SAFETY: live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let limit = list_budget_groups();
    let (budget_addr, cost_per_group) = match (budget_gpu, limit) {
        (Some(addr), n) if n > 0 => (addr, (1u32 << 27).div_ceil(n).max(1)),
        _ => (s.args_gpu, 0u32),
    };
    let constants = [
        src_off32,
        stride,
        records,
        max_groups,
        max_primitives,
        has_count,
        count_off32,
        cost_per_group,
    ];
    // SAFETY: open command list, live compute PSO, valid aligned buffers.
    unsafe {
        l.SetComputeRootSignature(&s.args_root);
        l.SetPipelineState(&s.args_pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, s.args_gpu);
        l.SetComputeRootUnorderedAccessView(4, budget_addr);
        l.Dispatch(1, 1, 1);
    }
    true
}

/// CPU-filled upload table feeding a single pre-pass `batch_args_pso` compute
/// dispatch that translates up to [`BATCH_JOBS`] single-record indirect mesh
/// draws across arbitrary pipelines, offsets, and up to [`BATCH_SOURCES`]
/// argument buffers without any mid-pass barriers or `mesh_batch` flushes.
pub(crate) struct ArgsBatchTable {
    at: usize,
    base: u32,
    sources: [u64; BATCH_SOURCES],
    count: u32,
    known: std::collections::HashMap<
        (u32, u32, u32, u32),
        u32,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
}

impl ArgsBatchTable {
    /// # Safety
    /// `at` points to [`BATCH_TABLE`] bytes of 4-byte-aligned mapped upload
    /// memory that stay valid until the command list finishes on the GPU.
    unsafe fn new(at: *mut u8, base: u32, sources: [u64; BATCH_SOURCES]) -> Self {
        // SAFETY: caller guarantees mapped upload memory.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Self {
            at: at as usize,
            base,
            sources,
            count: 0,
            known: Default::default(),
        }
    }

    /// Appends (or reuses) a job translating `(id, offset, max_groups,
    /// max_primitives)` and returns its byte offset in the batch's `dst` buffer
    /// (Dispatch args at `off`, DrawInstanced args at `off + 16`).
    pub(crate) fn place(
        &mut self,
        id: u64,
        offset: u64,
        max_groups: u32,
        max_primitives: u32,
    ) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(12)?;
        if max_primitives > u32::from(u16::MAX) {
            return None;
        }
        let key = (source, offset, max_groups, max_primitives);
        if let Some(&i) = self.known.get(&key) {
            return Some(u64::from(self.base + i * (ARGS_STRIDE as u32)));
        }
        if self.count >= BATCH_JOBS {
            return None;
        }
        let i = self.count;
        self.count += 1;
        self.known.insert(key, i);
        let dst_off = self.base + i * (ARGS_STRIDE as u32);
        let table = self.at as *mut u32;
        // SAFETY: `i < BATCH_JOBS`, within the `BATCH_TABLE`-byte upload buffer.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(source | (max_primitives << 16));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(max_groups);
            to.add(3).write_volatile(dst_off);
            table.write_volatile(self.count);
        }
        Some(u64::from(dst_off))
    }
}

/// Opens a pre-pass batched indirect mesh args translation pass in `list`,
/// backed by `HostList::batch_place()` (automatically transitioned back to
/// `COMMON` on `Close()`). Replaces the list's compute root signature and PSO.
pub(crate) fn open_args_batch(
    list: &crate::host::HostList,
    s: &Scratch,
    source: (u64, &ID3D12Resource),
    recent: &[(u64, ID3D12Resource)],
    uav_wait: bool,
) -> Option<(ArgsBatchTable, ID3D12Resource)> {
    let budget = list.budget()?;
    let (jobs_gpu, jobs_at) = list.scratch(BATCH_TABLE)?;
    let (dst, base, before) = list.batch_place()?;
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: live D3D12 buffer resource.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|a| a.is_multiple_of(4))
    };
    let mut ids = [0u64; BATCH_SOURCES];
    let mut sources = [gpu(source.1)?; BATCH_SOURCES];
    ids[0] = source.0;
    for (i, (id, buffer)) in recent
        .iter()
        .filter(|r| r.0 != source.0)
        .take(BATCH_SOURCES - 1)
        .enumerate()
    {
        if let Some(at) = gpu(buffer) {
            list.keep(buffer);
            ids[i + 1] = *id;
            sources[i + 1] = at;
        }
    }
    let limit = list_budget_groups();
    let cost_per_group = if limit > 0 {
        (1u32 << 27).div_ceil(limit).max(1)
    } else {
        0u32
    };
    let constants = [cost_per_group, 0u32];
    let l = &list.list;
    // SAFETY: open command list, live pipelines/buffers, `dst` in `before`.
    unsafe {
        let mut pre = BarrierBuf::<2>::new();
        if uav_wait {
            pre.push(uav_barrier());
        }
        if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            pre.push(transition(&dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
        if !pre.is_empty() {
            l.ResourceBarrier(pre.as_slice());
        }
        l.SetComputeRootSignature(&s.batch_args_root);
        l.SetPipelineState(&s.batch_args_pso);
        l.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
        for (i, src_gpu) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(1 + i as u32, src_gpu);
        }
        l.SetComputeRootShaderResourceView(1 + BATCH_SOURCES as u32, jobs_gpu);
        l.SetComputeRootUnorderedAccessView(2 + BATCH_SOURCES as u32, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3 + BATCH_SOURCES as u32, budget);
        l.Dispatch(BATCH_JOBS.div_ceil(64), 1, 1);
        l.ResourceBarrier(&[transition(
            &dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )]);
        Some((ArgsBatchTable::new(jobs_at, base, ids), dst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain_debug_errors(iq: Option<&ID3D12InfoQueue>) -> Vec<String> {
        let mut errs = Vec::new();
        let Some(iq) = iq else { return errs };
        // SAFETY: reads queued D3D12 debug messages into properly sized buffers.
        unsafe {
            let n = iq.GetNumStoredMessages();
            for i in 0..n {
                let mut len = 0usize;
                let _ = iq.GetMessage(i, None, &mut len);
                if len == 0 {
                    continue;
                }
                let mut buf = vec![0u8; len];
                if iq.GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len).is_ok() {
                    let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                    let text = std::slice::from_raw_parts(
                        msg.pDescription,
                        msg.DescriptionByteLength.saturating_sub(1),
                    );
                    let s = String::from_utf8_lossy(text).into_owned();
                    if msg.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                        || msg.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                    {
                        errs.push(s);
                    }
                }
            }
            iq.ClearStoredMessages();
        }
        errs
    }

    /// `D3D12CreateDevice` shares one singleton device + InfoQueue per adapter
    /// per process, so D3D12 debug-layer tests must serialize their InfoQueue use.
    static DEBUG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn debug_device() -> Option<(ID3D12Device, Option<ID3D12InfoQueue>)> {
        use windows::core::Interface;
        let mut debug: Option<ID3D12Debug> = None;
        // SAFETY: plain D3D12 debug layer probe.
        unsafe {
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(d) = &debug
            {
                d.EnableDebugLayer();
            }
        }
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: create device on default hardware adapter.
        if unsafe {
            D3D12CreateDevice(
                None,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                &mut dev,
            )
        }
        .is_err()
        {
            return None;
        }
        let device = dev?;
        let iq = device.cast::<ID3D12InfoQueue>().ok();
        Some((device, iq))
    }

    #[test]
    fn max_groups_respects_scratch_limits() {
        // Worst-case GTA VI mesh shader: 18,176 B/group (64v * 71dw * 4) fits >= 600 groups in 24 MiB slot.
        let g = max_groups(64, 126, 71);
        assert!(g >= 600 && g <= 65_535, "groups = {g}");
        let g2 = max_groups(64, 126, 16);
        assert!(g2 >= g);
    }

    #[test]
    fn scratch_allocates_on_host_device() {
        let Some(s) = scratch() else {
            return;
        };
        assert_ne!(s.args_gpu, 0);
        for slot in &s.slots {
            assert_ne!(slot.verts_gpu, 0);
            assert_ne!(slot.prims_gpu, 0);
        }
    }

    #[test]
    fn ring_indirect_and_chunked_sequences_pass_d3d12_debug_layer() {
        let _guard = DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((device, queue_info)) = debug_device() else {
            return;
        };
        let _ = drain_debug_errors(queue_info.as_ref());
        let scratch = Scratch::new(&device).expect("Scratch::new");
        let src_args = default_uav_buffer(&device, 1024).expect("src_args");

        let srv_param = |slot: u8| D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: u32::from(slot),
                    RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        };
        let gfx_params = [
            srv_param(victory_shader::emit::SLOT_MESH_VERTS),
            srv_param(victory_shader::emit::SLOT_MESH_PRIMS),
        ];
        let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: gfx_params.len() as u32,
                    pParameters: gfx_params.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    ..Default::default()
                },
            },
        };
        let gfx_root: ID3D12RootSignature = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, None).unwrap();
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device.CreateRootSignature(0, bytes).unwrap()
        };

        let emul = victory_shader::emit::MeshEmulation {
            max_vertices: 3,
            max_primitives: 1,
            vertex_dwords: 4,
            outputs: vec![victory_shader::emit::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xf,
                half: false,
            }],
        };
        let vs = victory_shader::emit::mesh_emul_vs(&emul, None, 48).expect("mesh_emul_vs");
        let gfx_pso: ID3D12PipelineState = unsafe {
            device
                .CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&gfx_root),
                    VS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: vs.as_ptr().cast(),
                        BytecodeLength: vs.len(),
                    },
                    BlendState: D3D12_BLEND_DESC::default(),
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                })
                .expect("CreateGraphicsPipelineState")
        };

        let view_heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap()
        };
        let sampler_heap: ID3D12DescriptorHeap = unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                    NumDescriptors: 16,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap()
        };
        let alloc: ID3D12CommandAllocator = unsafe {
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap()
        };
        let list: ID3D12GraphicsCommandList = unsafe {
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap()
        };
        let budget_buf = default_uav_buffer(&device, 256).expect("budget_buf");
        let budget_gpu = unsafe { budget_buf.GetGPUVirtualAddress() };
        let mut tracker = ListSlots::default();

        // A) 8 consecutive single-record indirect draws cycling through all 4 slots twice.
        for draw_idx in 0..8u32 {
            let slot = tracker.next_slot();
            tracker.begin_args(&list, &scratch, draw_idx == 0);
            assert!(dispatch_indirect_args_batch(
                &list,
                &scratch,
                (&src_args, u64::from(draw_idx) * 12),
                None,
                1,
                12,
                16,
                1,
                Some(budget_gpu),
            ));
            tracker.args_to_indirect(&list, &scratch);
            tracker.begin_geom_chunk(&list, &scratch, &[slot]);
            unsafe {
                if draw_idx == 0 {
                    list.SetDescriptorHeaps(&[Some(view_heap.clone()), Some(sampler_heap.clone())]);
                }
                list.SetComputeRootSignature(&scratch.args_root);
                list.SetPipelineState(&scratch.args_pso);
                list.ExecuteIndirect(&scratch.dispatch_sig, 1, &scratch.args, 0, None, 0);
            }
            tracker.cs_to_vs_chunk(&list, &scratch, &[slot]);
            unsafe {
                list.SetGraphicsRootSignature(&gfx_root);
                list.SetPipelineState(&gfx_pso);
                list.SetGraphicsRootShaderResourceView(0, scratch.slots[slot].verts_gpu);
                list.SetGraphicsRootShaderResourceView(1, scratch.slots[slot].prims_gpu);
                list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
                list.ExecuteIndirect(&scratch.draw_sig, 1, &scratch.args, 16, None, 0);
            }
        }

        // B) Batched multi-record indirect draw (6 records translated in ONE args dispatch,
        //    then executed in chunks of 4 + 2 with single compute/graphics root binding).
        tracker.begin_args(&list, &scratch, false);
        assert!(dispatch_indirect_args_batch(
            &list,
            &scratch,
            (&src_args, 0),
            None,
            6,
            12,
            16,
            1,
            Some(budget_gpu),
        ));
        tracker.args_to_indirect(&list, &scratch);
        for chunk_start in [0u32, 4u32] {
            let len = if chunk_start == 0 { 4 } else { 2 };
            let mut slots = [0usize; SLOTS];
            for s in &mut slots[..len] {
                *s = tracker.next_slot();
            }
            let active = &slots[..len];
            tracker.begin_geom_chunk(&list, &scratch, active);
            unsafe {
                list.SetPipelineState(&scratch.args_pso);
                for (i, _) in active.iter().enumerate() {
                    let arg_off = u64::from(chunk_start + i as u32) * ARGS_STRIDE;
                    list.ExecuteIndirect(&scratch.dispatch_sig, 1, &scratch.args, arg_off, None, 0);
                }
            }
            tracker.cs_to_vs_chunk(&list, &scratch, active);
            unsafe {
                list.SetPipelineState(&gfx_pso);
                for (i, &slot) in active.iter().enumerate() {
                    let arg_off = u64::from(chunk_start + i as u32) * ARGS_STRIDE + 16;
                    list.SetGraphicsRootShaderResourceView(0, scratch.slots[slot].verts_gpu);
                    list.SetGraphicsRootShaderResourceView(1, scratch.slots[slot].prims_gpu);
                    list.ExecuteIndirect(&scratch.draw_sig, 1, &scratch.args, arg_off, None, 0);
                }
            }
        }

        // C) Direct mesh draw + simulated early-abort left in UAV + close_slots.
        let direct_slot = tracker.next_slot();
        tracker.begin_geom_chunk(&list, &scratch, &[direct_slot]);
        // Simulate abort before cs_to_vs, followed by close_slots!
        tracker.close_slots(&list, &scratch);

        let closed = unsafe { list.Close() };
        drop((view_heap, sampler_heap));
        let errors = drain_debug_errors(queue_info.as_ref());
        assert!(closed.is_ok(), "Close failed: {closed:?}, debug errors: {errors:#?}");
        assert!(errors.is_empty(), "D3D12 debug layer errors: {errors:#?}");
    }

    #[test]
    fn real_cached_mesh_cs_vs_and_bary_ps_pass_d3d12_debug_layer() {
        use std::path::Path;

        let cache_dir = Path::new(r"M:\HelixSR-3.4.1\cache\shaders");
        if !cache_dir.is_dir() {
            return;
        }
        let _guard = DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((device, queue_info)) = debug_device() else {
            return;
        };
        let _ = drain_debug_errors(queue_info.as_ref());

        let mut ms_checked = 0usize;
        let mut bary_ps_checked = 0usize;
        let mut failures = Vec::new();
        let mut sample_emul_ms: Option<victory_shader::emit::MeshEmulation> = None;

        // First collect a sample mesh_emul and test 40 cached MS shaders (CS PSO + mesh_emul_vs PSO)
        // AND 40 cached VICTORY_BARY / VICTORY_V12 PS shaders paired with mesh_emul_vs & bary_pass_gs!
        'walk: for entry in std::fs::read_dir(cache_dir).unwrap().flatten() {
            if !entry.path().is_dir() {
                continue;
            }
            for f in std::fs::read_dir(entry.path()).unwrap().flatten() {
                if ms_checked >= 40 && bary_ps_checked >= 40 {
                    break 'walk;
                }
                let Ok(bytes) = std::fs::read(f.path()) else {
                    continue;
                };
                if !bytes.starts_with(b"VSH2") {
                    continue;
                }
                let Some(shader) = crate::shader_cache::decode_for_test(&bytes) else {
                    continue;
                };
                if let Some(emul) = &shader.mesh_emul {
                    if sample_emul_ms.is_none() {
                        sample_emul_ms = Some(emul.clone());
                    }
                    if ms_checked >= 40 {
                        continue;
                    }
                    ms_checked += 1;

                    // 1) Verify real CS root signature + Compute PSO for the lowered mesh shader.
                    let mut cs_params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
                    let mut cs_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
                    let dwords = shader.user_data_dwords();
                    if dwords > 0 {
                        cs_params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Constants: D3D12_ROOT_CONSTANTS {
                                    ShaderRegister: 0,
                                    RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                                    Num32BitValues: dwords,
                                },
                            },
                            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                        });
                    }
                    for (slots, kind) in [
                        (&shader.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV),
                        (&shader.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV),
                        (&shader.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV),
                    ] {
                        for &slot in slots {
                            let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                            let ours = if uav {
                                matches!(
                                    slot,
                                    victory_shader::emit::SLOT_FAULTS
                                        | victory_shader::emit::SLOT_MESH_VERTS
                                        | victory_shader::emit::SLOT_MESH_PRIMS
                                )
                            } else {
                                matches!(
                                    slot,
                                    victory_shader::emit::SLOT_STRIDES
                                        | victory_shader::emit::SLOT_TABLE_STRIDES
                                        | victory_shader::emit::SLOT_MEMORY
                                        | victory_shader::emit::SLOT_MESH_VERTS
                                        | victory_shader::emit::SLOT_MESH_PRIMS
                                )
                            };
                            if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours {
                                cs_ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                                    RangeType: if uav {
                                        D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                    } else {
                                        D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                    },
                                    NumDescriptors: 1,
                                    BaseShaderRegister: u32::from(slot),
                                    RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                                    Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                        | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                                    OffsetInDescriptorsFromTableStart: 0,
                                }));
                                let range: *const D3D12_DESCRIPTOR_RANGE1 = &**cs_ranges.last().unwrap();
                                cs_params.push(D3D12_ROOT_PARAMETER1 {
                                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                            NumDescriptorRanges: 1,
                                            pDescriptorRanges: range,
                                        },
                                    },
                                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                                });
                            } else {
                                cs_params.push(D3D12_ROOT_PARAMETER1 {
                                    ParameterType: kind,
                                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                            ShaderRegister: u32::from(slot),
                                            RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                        },
                                    },
                                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                                });
                            }
                        }
                    }
                    let cs_samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = shader
                        .static_samplers
                        .iter()
                        .enumerate()
                        .map(|(n, s)| D3D12_STATIC_SAMPLER_DESC {
                            Filter: D3D12_FILTER(s.filter_for_host(false) as i32),
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                            MipLODBias: s.mip_lod_bias,
                            MaxAnisotropy: s.max_anisotropy,
                            ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                            BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                            MinLOD: s.min_lod,
                            MaxLOD: s.max_lod,
                            ShaderRegister: n as u32,
                            RegisterSpace: victory_shader::emit::SAMPLER_SPACE,
                            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                        })
                        .collect();
                    let cs_rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                                NumParameters: cs_params.len() as u32,
                                pParameters: cs_params.as_ptr(),
                                NumStaticSamplers: cs_samplers.len() as u32,
                                pStaticSamplers: cs_samplers.as_ptr(),
                                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                            },
                        },
                    };
                    let cs_ok = unsafe {
                        let mut blob: Option<ID3DBlob> = None;
                        D3D12SerializeVersionedRootSignature(&cs_rs_desc, &mut blob, None)
                            .and_then(|()| {
                                let b = blob.unwrap();
                                let sl = std::slice::from_raw_parts(
                                    b.GetBufferPointer().cast::<u8>(),
                                    b.GetBufferSize(),
                                );
                                device.CreateRootSignature::<ID3D12RootSignature>(0, sl)
                            })
                            .and_then(|rs| {
                                device.CreateComputePipelineState::<ID3D12PipelineState>(
                                    &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                                    pRootSignature: std::mem::transmute_copy(&rs),
                                    CS: D3D12_SHADER_BYTECODE {
                                        pShaderBytecode: shader.dxil.as_ptr().cast(),
                                        BytecodeLength: shader.dxil.len(),
                                    },
                                    ..Default::default()
                                })
                            })
                    };
                    drop(cs_ranges);
                    let errs = drain_debug_errors(queue_info.as_ref());
                    if cs_ok.is_err() || !errs.is_empty() {
                        failures.push(format!("MS CS {:?}: res={cs_ok:?} errs={errs:?}", f.path()));
                    }
                } else if shader.stage == victory_shader::HwStage::Ps
                    && bary_ps_checked < 40
                    && victory_shader::emit::ps_needs_bary_gs(&shader.dxil)
                {
                    let Some(ref emul) = sample_emul_ms else {
                        continue;
                    };
                    bary_ps_checked += 1;
                    // Verify mesh_emul_vs (with early-out bounds check) synthesized for this VICTORY_BARY/V12 PS!
                    let max_v = max_groups(emul.max_vertices, emul.max_primitives, emul.vertex_dwords)
                        .saturating_mul(emul.max_vertices.max(1));
                    match victory_shader::emit::mesh_emul_vs(emul, Some(&shader.dxil), max_v) {
                        Ok(vs) => {
                            let errs = drain_debug_errors(queue_info.as_ref());
                            if vs.is_empty() || !errs.is_empty() {
                                failures.push(format!("Bary PS {:?}: errs={errs:?}", f.path()));
                            }
                        }
                        Err(e) => {
                            failures.push(format!("Bary PS {:?}: mesh_emul_vs err={e}", f.path()));
                        }
                    }
                }
            }
        }
        eprintln!(
            "[probe] checked {ms_checked} real MS CS PSOs + {bary_ps_checked} bary PS shaders, failures={}",
            failures.len()
        );
        assert!(failures.is_empty(), "D3D12 debug layer failures: {failures:#?}");
    }

    #[test]
    fn texture_state_sanitizes_unsupported_and_mixed_states() {
        use crate::host::{legal_for, texture_state};
        // SHADING_RATE_SOURCE (0x1000000) is rejected by Pascal GPUs (no VRS Tier 2).
        assert_eq!(texture_state(0x0100_0000), 0);
        // DXR acceleration structure + video states + undefined console bits stripped.
        assert_eq!(texture_state(0x0040_0000 | 0x0001_0000 | 0x4000 | 0x8000), 0);
        // Read combinations stay intact.
        assert_eq!(texture_state(0x20 | 0x40 | 0x80 | 0x800), 0x20 | 0x40 | 0x80 | 0x800);
        // Write + read combination is reduced to a single write state.
        assert_eq!(texture_state(0x4 | 0x80), 0x4);
        assert_eq!(texture_state(0x10 | 0x40), 0x10);
        // Two write bits reduce to a single write state.
        assert_eq!(texture_state(0x4 | 0x400), 0x4);
        // legal_for strips unsupported flags + forbids RENDER_TARGET without flag 0x1.
        assert_eq!(legal_for(0, 0x4 | 0x0100_0000), 0);
        assert_eq!(legal_for(0x1, 0x4 | 0x80), 0x4);
    }

    #[test]
    fn failed_command_list_close_recovers_cleanly_under_d3d12_debug_layer() {
        let _guard = DEBUG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some((device, queue_info)) = debug_device() else {
            return;
        };
        let _ = drain_debug_errors(queue_info.as_ref());
        let Some(host) = host() else {
            return;
        };

        // 1) Create a real `HostList` and deliberately poison it with a
        //    `StateBefore == StateAfter` barrier so `Close()` returns `E_FAIL`.
        let poisoned = host.new_list().expect("new_list");
        let buf = default_uav_buffer(&device, 256).expect("buf");
        poisoned.mark_op(crate::host::ListOp::Barrier);
        unsafe {
            poisoned.list.ResourceBarrier(&[transition(
                &buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        poisoned.close();
        assert!(
            poisoned.discarded(),
            "failed HostList::close() must mark list discarded instead of aborting"
        );
        // Clear the intentional debug message from the poisoned barrier.
        let _ = drain_debug_errors(queue_info.as_ref());

        // 2) Submitting a discarded HostList must be a clean no-op with 0 D3D12 errors.
        host.execute_sync_internal(&poisoned);
        // 3) Dropping the discarded HostList and creating a fresh replacement
        //    must work cleanly and run normally on the GPU queue.
        drop(poisoned);
        let replacement = host.new_list().expect("replacement new_list");
        assert!(!replacement.discarded());
        replacement.close();
        assert!(!replacement.discarded());
        host.execute_sync_internal(&replacement);
        replacement.reset();
        replacement.close();

        let errors = drain_debug_errors(queue_info.as_ref());
        assert!(errors.is_empty(), "D3D12 debug errors after discard+replace recovery: {errors:#?}");
    }
}
