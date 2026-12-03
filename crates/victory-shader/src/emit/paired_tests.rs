//! The paired form (`paired.rs`, [`super::paired`]) of console wave64 compute programs on a host
//! of 32-lane waves: hand-written fixtures of what the form must keep exact, each lowered in the
//! paired form, validated by `dxil.dll` when present, and run on the host GPU when it takes waves
//! of 32 (NVIDIA). The expected values are what the console computes. Most fixtures are from
//! TaynanGT/Vice-Tay 5e588e8 `wave64_after_loop.rs` (GPL-3.0; the loop after darkworldhm 08fdf0b,
//! the encoders after fxceless/victory-fork #993), the others this tree's own wave64 and water
//! fixtures, which the other forms could not run on a 32-lane host.

use super::host::{Dispatch, Host, Root, View};
use super::wave64_tests::native_of;
use super::{HostShader, PairedLanes, lower, validator};
use crate::native::{NativeProgram, RootType, StageIo};
use crate::{dxbc, io, resource, structure};

const EXEC: u32 = 126;
const LIT: u32 = 255;

const fn v(n: u32) -> u32 {
    256 + n
}

const fn k(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}

const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op << 23 | sdst << 16 | src1 << 8 | src0
}

/// A branch by `imm` dwords from the next instruction.
const fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u16 as u32
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9]
}

/// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen offset:<offset>`
const fn store(data: u32, addr: u32, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x8002_0000 | data << 8 | addr]
}

/// `v<regs>` stored as each thread's four dwords of the UAV, from the thread's index (v0) times 16.
fn stores(regs: [u32; 4]) -> Vec<u32> {
    let mut w = vec![vop2(0x1A, 15, k(4), 0)]; // v_lshlrev_b32 v15, 4, v0
    for (n, r) in regs.into_iter().enumerate() {
        w.extend(store(r, 15, 4 * n as u32));
    }
    w
}

/// A console wave64 program of `threads` threads in one dimension (the thread index in v0), with
/// 512 bytes of LDS when `lds`.
fn program(body: &[u32], threads: u32, lds: bool) -> NativeProgram {
    let mut native = native_of(body, true, threads);
    if lds && let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    native
}

/// `native` in the paired form for a host of 32-lane waves, validated when `dxil.dll` is there.
fn paired(native: &NativeProgram) -> HostShader {
    let p = crate::spill::build(native).expect("build");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::paired(&c, native, &p, false);
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = shader.expect("the paired form takes the program");
    assert_eq!(wave, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Runs `shader` in one group with the root constants `s0`, `s1` and gives the first `dwords`
/// dwords of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2], dwords: u32) -> Option<Vec<u32>> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][..dwords as usize].to_vec())
}

/// `native` in the paired form, run with each case's root constants and compared with what the
/// console stores (four dwords a thread); whether it ran.
fn runs_as_the_console(
    native: &NativeProgram,
    cases: &[(u32, u32)],
    console: impl Fn(u32, u32) -> Vec<u32>,
) -> bool {
    let shader = paired(native);
    let StageIo::Cs(cs) = native.io else {
        unreachable!()
    };
    let threads = cs.threads.iter().product::<u32>();
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for &(s0, s1) in cases {
        // (twice: a group of a later dispatch finds what the first left in the LDS)
        for _ in 0..2 {
            let Some(out) = on_the_card(&shader, [s0, s1], 4 * threads) else {
                return false;
            };
            let want = console(s0, s1);
            if out != want {
                let at = out.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                panic!(
                    "s0 {s0}, s1 {s1}: thread {} dword {} is {:#x}, the console's {:#x}",
                    at / 4,
                    at % 4,
                    out[at],
                    want[at]
                );
            }
        }
    }
    true
}

#[test]
fn the_switch_reads_its_modes() {
    assert_eq!(super::parse_paired_lanes(None), PairedLanes::BeforeWide);
    assert_eq!(
        super::parse_paired_lanes(Some("1")),
        PairedLanes::BeforeWide
    );
    assert_eq!(super::parse_paired_lanes(Some("0")), PairedLanes::Off);
    assert_eq!(
        super::parse_paired_lanes(Some(" first ")),
        PairedLanes::First
    );
    assert_eq!(super::parse_paired_lanes(Some("exact")), PairedLanes::Exact);
    // (each mode is another translation: the shader cache keys on its number)
    assert_eq!(PairedLanes::Exact as u8, 3);
}

#[test]
fn the_lds_operations_the_paired_form_takes() {
    assert!(lower::supports_paired_lds("ds_add_u32"));
    assert!(lower::supports_paired_lds("ds_or_b32"));
    assert!(lower::supports_paired_lds("ds_read2_b32"));
    // (the decal heap's relocations: pairs 64 dwords apart, a counter and a compare-and-store
    // with the old value back; plus wide b64..b128 and sub-dword accesses)
    assert!(lower::supports_paired_lds("ds_read2st64_b32"));
    assert!(lower::supports_paired_lds("ds_write2st64_b32"));
    assert!(lower::supports_paired_lds("ds_read2st64_b64"));
    assert!(lower::supports_paired_lds("ds_write2st64_b64"));
    assert!(lower::supports_paired_lds("ds_read_b64"));
    assert!(lower::supports_paired_lds("ds_write_b128"));
    assert!(lower::supports_paired_lds("ds_write_b16"));
    assert!(lower::supports_paired_lds("ds_read_i8_d16_hi"));
    assert!(lower::supports_paired_lds("ds_add_rtn_u32"));
    assert!(lower::supports_paired_lds("ds_sub_rtn_u32"));
    assert!(lower::supports_paired_lds("ds_cmpst_rtn_b32"));
    assert!(!lower::supports_paired_lds("ds_cmpst_b32"));
    assert!(!lower::supports_paired_lds("ds_add_f32"));
    assert!(!lower::supports_paired_lds("ds_add_rtn_f32"));
}

/// Two console waves (128 threads) whose way branches on a root constant: with the group's
/// barrier where both ways meet again, every wave passes it once and the paired form takes the
/// program (`emit::barriers_on_every_way`, the decal heap's relocations); with the barrier inside
/// one way, a wave that went the other way would never meet it, and the form is refused.
#[test]
fn a_barrier_every_way_passes_lets_several_waves_pair() {
    // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 over the next dword
    let (cmp, skip) = (0xBF00_0000 | 6 << 16 | k(0) << 8, sopp(5, 1));
    let (set, barrier, end) = (vop1(1, 1, k(1)), sopp(10, 0), sopp(1, 0));
    let try_paired = |body: &[u32]| {
        let native = program(body, 128, false);
        let p = crate::spill::build(&native).expect("build");
        let bytes = dxbc::build(&[]);
        let c = dxbc::Container::parse(&bytes).expect("container");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let shader = super::paired(&c, &native, &p, false);
        lower::TEST_HOST_WAVE.set(was);
        shader.map(|(_, wave)| wave)
    };
    // the barrier after the join: on every way to the end
    assert_eq!(try_paired(&[cmp, skip, set, barrier, end]).ok(), Some(Some(32)));
    // the barrier on one way only
    assert!(try_paired(&[cmp, skip, barrier, set, end]).is_err());
}

/// One console wave of 64 threads. Lane t goes round a loop `(t & s0) + 1` times, adding
/// `t & s1` to its sum each round; the loop is the compiler's usual one for lanes that leave
/// apart (a mask of the lanes still going round, the wave's branch back while some lane is
/// left). After it, over the lanes whose `t & s1` is not 0: their count (`s_bcnt1_i32_b64`),
/// the first of them (`v_readfirstlane_b32` of the thread index) and each one's number among
/// them (`v_mbcnt_lo/hi`). Every thread stores its sum, its number (0x55 where it has none),
/// the count and the first.
fn after_loop_program(threads: u32) -> NativeProgram {
    let mut w = vec![
        vop2(0x1B, 4, 0, 0), // v_and_b32 v4, s0, v0: the lane's last round
        vop2(0x1B, 5, 1, 0), // v_and_b32 v5, s1, v0: what the lane adds a round
        vop1(0x01, 7, k(0)), // v_mov_b32 v7, 0
        vop1(0x01, 8, LIT),  // v_mov_b32 v8, 0x55
        0x55,
        sop1(0x03, 6, k(0)),      // s_mov_b32 s6, 0: the round
        sop1(0x04, 2, EXEC),      // s_mov_b64 s[2:3], exec
        sop1(0x04, 12, EXEC),     // s_mov_b64 s[12:13], exec: the lanes still going round
        sop1(0x04, 14, EXEC),     // s_mov_b64 s[14:15], exec
        sop2(0x0F, EXEC, 14, 12), // loop: s_and_b64 exec, s[14:15], s[12:13]
        vop2(0x25, 7, v(5), 7),   // v_add_nc_u32 v7, v5, v7
        sop1(0x04, EXEC, 14),     // s_mov_b64 exec, s[14:15]
        sop2(0x02, 6, 6, k(1)),   // s_add_i32 s6, s6, 1
    ];
    w.extend(vop3(0xC4, 14, 6, v(4))); // v_cmp_gt_u32 s[14:15], s6, v4: the lanes that are done
    w.extend([
        sop1(0x24, 14, 14),       // s_and_saveexec_b64 s[14:15], s[14:15]
        sop2(0x15, 12, 12, EXEC), // s_andn2_b64 s[12:13], s[12:13], exec
        sopp(0x05, -9),           // s_cbranch_scc1 loop
        sop1(0x04, EXEC, 2),      // s_mov_b64 exec, s[2:3]
        vopc(0xD5, k(0), 5),      // v_cmpx_ne_u32 exec, 0, v5
        sop1(0x10, 7, EXEC),      // s_bcnt1_i32_b64 s7, exec
        vop1(0x02, 16, v(0)),     // v_readfirstlane_b32 s16, v0
    ]);
    w.extend(vop3(0x365, 8, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
    w.extend(vop3(0x366, 8, EXEC + 1, v(8))); // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
    w.extend([
        sop1(0x04, EXEC, 2), // s_mov_b64 exec, s[2:3]
        vop1(0x01, 9, 7),    // v_mov_b32 v9, s7
        vop1(0x01, 10, 16),  // v_mov_b32 v10, s16
    ]);
    w.extend(stores([7, 8, 9, 10]));
    program(&w, threads, false)
}

/// What the console's lanes of [`after_loop_program`] store with the root constants `s0`, `s1`.
fn after_loop_console(threads: u32, s0: u32, s1: u32) -> Vec<u32> {
    (0..threads)
        .flat_map(|t| {
            let first = t / 64 * 64;
            let counted: Vec<u32> = (first..first + 64).filter(|t| t & s1 != 0).collect();
            let number = if t & s1 != 0 {
                counted.iter().filter(|&&u| u < t).count() as u32
            } else {
                0x55
            };
            [
                (t & s1) * ((t & s0) + 1),
                number,
                counted.len() as u32,
                counted[0],
            ]
        })
        .collect()
}

#[test]
fn lane_counts_first_lanes_and_ranks_after_a_loop_lanes_leave_apart() {
    let cases = [(0, 1), (3, 1), (7, 5), (24, 63), (7, 32), (7, 16), (63, 9)];
    if runs_as_the_console(&after_loop_program(64), &cases, |s0, s1| {
        after_loop_console(64, s0, s1)
    }) {
        eprintln!(
            "ran on the hardware device: counts, first lanes and ranks over both halves after the loop"
        );
    }
}

/// Every lane writes its thread index + 1 to LDS dword `lane`, then reads the dword of lane `t ^ 32`
/// (the other half of its console wave) with no barrier between (the console's wave is in step),
/// and its rank (`v_mbcnt` of all lanes). In a group of two console waves (128 threads) each
/// wave reads its own half's partner.
fn lds_between_halves(threads: u32) -> NativeProgram {
    let mut body = vec![
        vop2(0x1A, 1, k(2), 0), // v_lshlrev_b32 v1, 2, v0: this lane's byte address
        vop2(0x25, 2, k(1), 0), // v_add_nc_u32 v2, 1, v0
        0xD834_0000,
        0x0000_0201,             // ds_write_b32 v1, v2
        vop2(0x1D, 3, k(32), 0), // v_xor_b32 v3, 32, v0: the partner
        vop2(0x1A, 3, k(2), 3),
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
    ];
    body.extend(vop3(0x365, 5, 193, k(0))); // v_mbcnt_lo_u32_b32 v5, -1, 0
    body.extend(vop3(0x366, 5, 193, v(5))); // v_mbcnt_hi_u32_b32 v5, -1, v5
    body.extend(stores([4, 5, 2, 0]));
    program(&body, threads, true)
}

#[test]
fn lds_written_by_one_half_is_read_by_the_other_without_a_barrier() {
    for threads in [64u32, 128] {
        let ran = runs_as_the_console(&lds_between_halves(threads), &[(0, 0)], |_, _| {
            (0..threads)
                .flat_map(|t| [(t ^ 32) + 1, t % 64, t + 1, t])
                .collect()
        });
        if !ran {
            return;
        }
    }
    eprintln!(
        "ran on the hardware device: each lane read what the other half of its console wave wrote"
    );
}

/// `ds_write2_b32` of two dwords a lane, `ds_read2_b32` of the partner's (`t ^ 32`).
#[test]
fn lds_pairs_written_and_read_across_the_halves() {
    let mut body = vec![
        vop2(0x1A, 1, k(3), 0),  // v_lshlrev_b32 v1, 3, v0
        vop2(0x25, 2, k(1), 0),  // v2 = t + 1
        vop2(0x25, 3, k(64), 0), // v3 = t + 64
        0xD838_0100,
        0x0003_0201,             // ds_write2_b32 v1, v2, v3 offset1:1
        vop2(0x1D, 4, k(32), 0), // v_xor_b32 v4, 32, v0
        vop2(0x1A, 4, k(3), 4),
        0xD8DC_0001,
        0x0700_0004, // ds_read2_b32 v[7:8], v4 offset0:1
    ];
    body.extend(stores([7, 8, 2, 3]));
    let ran = runs_as_the_console(&program(&body, 64, true), &[(0, 0)], |_, _| {
        (0..64)
            .flat_map(|t| [(t ^ 32) + 64, (t ^ 32) + 1, t + 1, t + 64])
            .collect()
    });
    if ran {
        eprintln!("ran on the hardware device: pairs of dwords across the halves");
    }
}

/// The water's tiles: lane 0 stores a starting maximum (0) and minimum (-1); the lanes whose
/// `t ^ s1` is below s0 go on (the others skip, `s_cbranch_execz`) and `ds_max_u32` and `ds_min_u32`
/// (`add`: `ds_add_u32`) their key `t + 1` in; every lane reads both back.
fn masked_atomics(add: bool) -> NativeProgram {
    let mut body = vec![
        vop2(0x1A, 1, k(3), 0), // v_lshlrev_b32 v1, 3, v0
        vop1(0x01, 2, k(0)),    // v_mov_b32 v2, 0
        vop1(0x01, 3, 193),     // v_mov_b32 v3, -1
        0xD838_0100,
        0x0003_0201, // ds_write2_b32 v1, v2, v3 offset1:1 (lane 0's are the tile's)
        vop1(0x01, 4, k(0)), // v_mov_b32 v4, 0
        vop2(0x25, 5, k(1), 0), // v5 = t + 1
        vop2(0x1D, 6, 1, 0), // v_xor_b32 v6, s1, v0
        sop1(0x04, 2, EXEC), // s_mov_b64 s[2:3], exec
        vopc(0xD4, 0, 6), // v_cmpx_gt_u32 exec, s0, v6
        sopp(0x08, 4), // s_cbranch_execz past the atomics
        if add { 0xD800_0004 } else { 0xD81C_0004 },
        0x0000_0504, // ds_add_u32 / ds_min_u32 v4, v5 offset:4
        0xD820_0000,
        0x0000_0504,         // ds_max_u32 v4, v5
        sop1(0x04, EXEC, 2), // s_mov_b64 exec, s[2:3]
        0xD8DC_0100,
        0x0700_0004, // ds_read2_b32 v[7:8], v4 offset1:1
    ];
    body.extend(stores([7, 8, 0, 5]));
    program(&body, 64, true)
}

const MASKED_CASES: [(u32, u32); 6] = [(0, 0), (1, 0), (31, 0), (32, 32), (33, 32), (64, 0)];

#[test]
fn the_tiles_minimum_and_maximum_of_the_lanes_that_go_on() {
    let ran = runs_as_the_console(&masked_atomics(false), &MASKED_CASES, |limit, xor| {
        let on = (0..64).filter(|t| (t ^ xor) < limit).map(|t| t + 1);
        let max = on.clone().max().unwrap_or(0);
        let min = on.min().unwrap_or(u32::MAX);
        (0..64).flat_map(|t| [max, min, t, t + 1]).collect()
    });
    if ran {
        eprintln!("ran on the hardware device: the tile's minimum and maximum over both halves");
    }
}

#[test]
fn a_count_added_by_the_lanes_that_go_on() {
    let ran = runs_as_the_console(&masked_atomics(true), &MASKED_CASES, |limit, xor| {
        let on = (0..64).filter(|t| (t ^ xor) < limit).map(|t| t + 1);
        let max = on.clone().max().unwrap_or(0);
        let sum = on.fold(u32::MAX, |s, x: u32| s.wrapping_add(x));
        (0..64).flat_map(|t| [max, sum, t, t + 1]).collect()
    });
    if ran {
        eprintln!("ran on the hardware device: the lanes' adds over both halves");
    }
}

/// A wave OR of `(t >> 5) + 1` (the lower half's bit 0, the upper half's bit 1: the compiler's
/// DPP tree, [`super::wave::WAVE_OR_V7_TO_S7`]) and `v_readlane_b32` of lane 37.
#[test]
fn a_wave_or_and_a_lane_read_over_both_halves() {
    let mut body = vec![vop2(0x16, 7, k(5), 0), vop2(0x25, 7, k(1), 7)]; // v7 = (t >> 5) + 1
    body.extend(super::wave::WAVE_OR_V7_TO_S7);
    body.extend(vop3(0x360, 16, v(0), k(37))); // v_readlane_b32 s16, v0, 37
    body.extend([vop1(0x01, 9, 7), vop1(0x01, 10, 16)]);
    body.extend(stores([9, 10, 0, 0]));
    if runs_as_the_console(&program(&body, 64, false), &[(0, 0)], |_, _| {
        (0..64).flat_map(|t| [3, 37, t, t]).collect()
    }) {
        eprintln!("ran on the hardware device: the wave's OR and lane 37");
    }
}

/// `ds_bpermute_b32` of `t + 1` from lane `(t ^ 33) + offset / 4` of the same half, with only the
/// lanes below s0 in EXEC: an inactive source gives 0, an inactive lane keeps its 17.
#[test]
fn a_backward_permute_stays_in_its_half_and_reads_exec_there() {
    for offset in [0u32, 4, 128] {
        let mut body = vec![
            sop1(0x04, 2, EXEC),     // s_mov_b64 s[2:3], exec
            vop2(0x25, 2, k(1), 0),  // v2 = t + 1
            vop2(0x1D, 3, k(33), 0), // v_xor_b32 v3, 33, v0
            vop2(0x1A, 3, k(2), 3),
            vop1(0x01, 4, k(17)), // v_mov_b32 v4, 17
            vopc(0xD4, 0, 0),     // v_cmpx_gt_u32 exec, s0, v0
            0xDACC_0000 | offset,
            0x0400_0203,         // ds_bpermute_b32 v4, v3, v2 offset:<offset>
            sop1(0x04, EXEC, 2), // s_mov_b64 exec, s[2:3]
        ];
        body.extend(stores([4, 0, 2, 0]));
        let cases = [(0, 0), (1, 0), (31, 0), (32, 0), (33, 0), (63, 0), (64, 0)];
        let ran = runs_as_the_console(&program(&body, 64, false), &cases, |limit, _| {
            (0..64)
                .flat_map(|t| {
                    let partner = (t & 32) | (((t ^ 33) + offset / 4) & 31);
                    let value = if t >= limit {
                        17
                    } else if partner >= limit {
                        0
                    } else {
                        partner + 1
                    };
                    [value, t, t + 1, t]
                })
                .collect()
        });
        if !ran {
            return;
        }
    }
    eprintln!("ran on the hardware device: permutes within each half, EXEC per half");
}

/// The water's tile program ([`super::water_tests::tile_program`]): another exact form takes it
/// (without its skips), so `LEONIDA_PAIRED_LANES` unset leaves it alone; with `first` `emit`
/// takes it in the paired form, which gives the console's minimum and maximum whichever thread
/// returned early.
/// One 8 x 8 console wave64 (thread ids in v0 and v1) with 512 bytes of LDS
/// modelling `CS_TransmissionVolumetrics`'s per-lane early return + LDS tile min/max.
fn water_tile_program() -> NativeProgram {
    let ds = |op: u32, vdst: u32, addr: u32, data0: u32, data1: u32, offset0: u32, offset1: u32| -> [u32; 2] {
        [0x36 << 26 | op << 18 | offset1 << 8 | offset0, vdst << 24 | data1 << 16 | data0 << 8 | addr]
    };
    const V: u32 = 256;
    const K_M1: u32 = 193;
    const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
    const S_AND_SAVEEXEC_VCC: u32 = 0xBE8C_246A;
    const S_RESTORE_EXEC: u32 = 0xBEFE_040C;
    const SAVE_EXEC_14: u32 = 0xBE8E_047E;
    const RESTORE_EXEC_14: u32 = 0xBEFE_040E;

    let mut after = vec![
        vop2(0x1C, 3, V + 1, 0),
        SAVE_EXEC_14,
        vopc(0xD2, k(0), 3),
        vop1(1, 4, k(0)),
        vop1(1, 5, K_M1),
    ];
    after.extend(ds(0x0E, 0, 4, 4, 5, 0, 1)); // ds_write2_b32
    after.push(RESTORE_EXEC_14);
    after.extend([
        vop2(0x25, 6, k(10), 2),
        vop1(1, 4, k(0)),
    ]);
    after.extend(ds(0x07, 0, 4, 6, 0, 4, 0)); // ds_min_u32
    after.extend(ds(0x08, 0, 4, 6, 0, 0, 0)); // ds_max_u32
    after.extend([S_WAITCNT_LGKM0]);
    after.extend(ds(0x37, 7, 4, 0, 0, 0, 1)); // ds_read2_b32
    after.extend([S_WAITCNT_LGKM0, vop2(0x1A, 9, k(3), 2)]);
    after.extend(store(7, 9, 0));
    after.extend(store(8, 9, 4));
    let mut body = vec![
        vop2(0x1A, 2, k(3), 1),
        vop2(0x25, 2, V + 2, 0),
        vopc(0xC5, 0, 2),
        S_AND_SAVEEXEC_VCC,
        0xBF88_0000 | after.len() as u32,
    ];
    body.extend(after);
    body.push(S_RESTORE_EXEC);
    let mut native = native_of(&body, true, 64);
    native.io = StageIo::Cs(crate::native::ComputeIo {
        rsrc2: 5 << 1 | 1 << 11 | 1 << 15,
        threads: [8, 8, 1],
    });
    native
}

#[test]
fn the_water_tile_program_in_the_paired_form_first() {
    let native = water_tile_program();
    let p = crate::spill::build(&native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut syncs = Vec::new();
    let mut shaders = Vec::new();
    for mode in [PairedLanes::First, PairedLanes::BeforeWide] {
        let was_mode = super::TEST_PAIRED_LANES.replace(Some(mode));
        let taken = super::TEST_PAIRED_TAKEN.get();
        lower::TEST_GROUP_SYNCS.set(0);
        let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        syncs.push(lower::TEST_GROUP_SYNCS.get());
        assert_eq!(
            super::TEST_PAIRED_TAKEN.get() - taken,
            u32::from(mode == PairedLanes::First),
            "{mode:?}"
        );
        super::TEST_PAIRED_LANES.set(was_mode);
        shaders.push(shader);
    }
    lower::TEST_HOST_WAVE.set(was);
    eprintln!(
        "group barriers made: {} in the paired form, {} in the form taken without it",
        syncs[0], syncs[1]
    );
    let shader = &shaders[0];
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for returned in [0u32, 5, 32, 63, 64] {
        let keys: Vec<u32> = (0..64).filter(|&t| t != returned).map(|t| t + 10).collect();
        let (max, min) = (*keys.iter().max().unwrap(), *keys.iter().min().unwrap());
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| if t == returned { [0, 0] } else { [max, min] })
            .collect();
        for _ in 0..2 {
            let Some(out) = on_the_card(shader, [returned, 0], 128) else {
                return;
            };
            assert_eq!(out, want, "thread {returned} returned early");
        }
    }
    eprintln!("ran on the hardware device: the paired tile program for every early return");
}

/// The console's 16-bit wave sum (`v_add_f16` in the compiler's tree, each addition rounded):
/// the paired form gives it bit for bit, in the whole wave and where the lanes at or past s0
/// have left the program (they add +0). The other forms run neither on a 32-lane host.
#[test]
fn a_sum_of_halves_is_the_consoles_tree_with_and_without_lanes_gone() {
    let terms = [
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0,           // s_cbranch_execz to the end (filled in below)
    ];
    words.extend(terms);
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| {
        if w >> 25 == 28 {
            w & 0x01FF_FFFF | 50 << 25
        } else {
            w
        }
    }));
    words.extend([
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let shader = paired(&program(&words, 64, false));
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let mut tree: Vec<u16> = (0..64u32)
            .map(|t| {
                if t < stay {
                    (0x3C00 + 37 * t) as u16
                } else {
                    0
                }
            })
            .collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0], 1) else {
            return;
        };
        // (the high half is lane 0's term's: zero)
        assert_eq!(
            got[0],
            u32::from(tree[0]),
            "{stay} lanes stay: got {:#x}, the console's tree {:#x}",
            got[0],
            tree[0]
        );
    }
    eprintln!("ran on the hardware device: the console's 16-bit tree, lanes gone or not");
}

/// "Some lane is left" of a mask operation as a number (`v_mbcnt` ranks, `s_and_b64` with EXEC,
/// `s_cselect`, `s_orn2_b64`'s SCC), as the upscaler's wait loop takes it: the paired form asks
/// both halves.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = program(
        &[
            0xD765_0001,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0xD766_0001,
            0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
            0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
            0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
            0xBF09_8501, // s_cmp_ge_u32 s1, 5
            0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
            0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
            0x8506_8081, // s_cselect_b32 s6, 1, 0
            0x7E04_0206, // v_mov_b32 v2, s6
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
        ],
        64,
        false,
    );
    let shader = paired(&native);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [
        (0, 0, 0),
        (37, 4, 0),
        (63, 4, 0),
        (64, 0, 1),
        (37, 5, 1),
        (64, 9, 1),
    ] {
        let Some(out) = on_the_card(&shader, [wait, rounds], 1) else {
            return;
        };
        assert_eq!(out[0], done, "lane {wait} after {rounds} rounds");
    }
    eprintln!("ran on the hardware device: the wave's answer over both halves");
}

/// The console threads of an 8 x 8 group of one console wave: each host thread is two of them,
/// (x, y) of `t` and of `t + 32`. Thread (x, y) stores its rank (`v_mbcnt`) at dword 8y + x.
#[test]
fn the_console_threads_of_an_8_by_8_group_are_each_given_once() {
    let mut body = vec![
        vop2(0x1A, 2, k(3), 1), // v_lshlrev_b32 v2, 3, v1
        vop2(0x25, 2, v(2), 0), // v_add_nc_u32 v2, v2, v0: 8y + x
        vop2(0x1A, 2, k(2), 2), // v_lshlrev_b32 v2, 2, v2
    ];
    body.extend(vop3(0x365, 3, 193, k(0))); // v_mbcnt_lo_u32_b32 v3, -1, 0
    body.extend(vop3(0x366, 3, 193, v(3))); // v_mbcnt_hi_u32_b32 v3, -1, v3
    body.extend(store(3, 2, 0));
    let mut native = program(&body, 64, false);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= 1 << 11; // thread ids x and y
    }
    let shader = paired(&native);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(out) = on_the_card(&shader, [0, 0], 64) else {
        return;
    };
    // the console's lane of (x, y) is 8y + x
    assert_eq!(out, (0..64).collect::<Vec<u32>>());
    eprintln!(
        "ran on the hardware device: 64 of 64 console threads of the 8 x 8 group, each in its lane"
    );
}

/// `LEONIDA_PAIRED_LANES=exact` (after aki-gta6/aki-runtime fe9c736): a console wave's OR taken
/// inside a lane branch ([`super::wave64_tests::program`] with `s_cbranch_scc0`) is no form's
/// that is exact without a group barrier, so by default each host half-wave is given an OR of
/// its own (`local waves (APPROXIMATE)`); with `exact` the paired form takes it first, where the
/// OR is of the console wave's 64 lanes. With `0` and by default the paired form is not asked.
/// (No card: which form translates the program. What the paired form computes for it is
/// `a_wave_or_and_a_lane_read_over_both_halves`.)
#[test]
fn the_paired_form_before_the_approximate_ones_when_asked() {
    let native = super::wave64_tests::program(0xBF84_0000);
    let p = crate::spill::build(&native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let mut shaders = Vec::new();
    for (mode, paired) in [
        (PairedLanes::BeforeWide, 0),
        (PairedLanes::Exact, 1),
        (PairedLanes::Off, 0),
    ] {
        let was_mode = super::TEST_PAIRED_LANES.replace(Some(mode));
        let taken = super::TEST_PAIRED_TAKEN.get();
        let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(super::TEST_PAIRED_TAKEN.get() - taken, paired, "{mode:?}");
        super::TEST_PAIRED_LANES.set(was_mode);
        shaders.push(shader);
    }
    lower::TEST_HOST_WAVE.set(was);
    // the paired program is another one; without the form the translation is the default's
    assert_ne!(shaders[1].dxil, shaders[0].dxil);
    assert_eq!(shaders[2].dxil, shaders[0].dxil);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shaders[1].dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

/// A program asked for by name ([`super::with_forms_for`], what `leonida-gpu`'s
/// `LEONIDA_PAIRED_FOR` does): the water's tile program
/// ([`super::water_tests::tile_program`]), which another exact form takes by default, takes the
/// paired form before every other, as with [`PairedLanes::First`] for every program; the
/// choice ends with the call. Asked for the wave-wide form instead, the form taken is the
/// default's (an exact form came first). (No card: which form translates the program. What the
/// paired form computes for it is `the_water_tile_program_in_the_paired_form_first`.)
/// After edsuuu/VI-BR-PORT cf3394b.
#[test]
fn a_program_named_takes_the_paired_form_first() {
    let native = water_tile_program();
    let p = crate::spill::build(&native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let emit = |mode: PairedLanes, forms: super::FormsFor| {
        let was_mode = super::TEST_PAIRED_LANES.replace(Some(mode));
        let taken = super::TEST_PAIRED_TAKEN.get();
        let shader = super::with_forms_for(forms, || super::emit(&c, &native, &p, &st, &io, &res)).expect("emit");
        super::TEST_PAIRED_LANES.set(was_mode);
        (shader.dxil, super::TEST_PAIRED_TAKEN.get() - taken)
    };
    let none = super::FormsFor::default();
    let named = super::FormsFor { paired_first: true, ..Default::default() };
    let wide = super::FormsFor { wide: true, ..Default::default() };
    let (default, taken) = emit(PairedLanes::BeforeWide, none);
    assert_eq!(taken, 0);
    let (first, taken) = emit(PairedLanes::First, none);
    assert_eq!(taken, 1);
    assert_ne!(first, default);
    // named: the paired form, whatever the switch says
    for mode in [PairedLanes::BeforeWide, PairedLanes::Off] {
        let (by_name, taken) = emit(mode, named);
        assert_eq!(taken, 1, "{mode:?}");
        assert_eq!(by_name, first, "{mode:?}");
    }
    // the choice ended with the call
    assert_eq!(emit(PairedLanes::BeforeWide, none), (default.clone(), 0));
    // named for the wave-wide form: this program's exact form still comes first
    assert_eq!(emit(PairedLanes::BeforeWide, wide), (default, 0));
    lower::TEST_HOST_WAVE.set(was);
}

/// Runs `shader` on the 32-lane hardware card and, when WARP also supports 32-lane waves, on
/// Microsoft WARP as well.
fn on_hosts(
    shader: &HostShader,
    constants: [u32; 2],
    dwords: u32,
    groups: [u32; 3],
) -> Vec<(&'static str, Vec<u32>)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let mut results = Vec::new();
    for (warp, label) in [(false, "hardware"), (true, "warp")] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: `waves` has the layout and byte length expected by `OPTIONS1`.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                size_of_val(&waves) as u32,
            )
        }
        .is_ok();
        if !ok
            || !waves.WaveOps.as_bool()
            || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32)
        {
            continue;
        }
        let Ok((root, pso)) = host.compute_pipeline(shader) else {
            if !warp {
                panic!("hardware device rejected 32-lane compute pipeline");
            }
            continue;
        };
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = constants[d as usize];
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(dwords)],
                    samplers: &[],
                    groups,
                },
            )
            .unwrap_or_else(|e| panic!("{label} dispatch failed: {e}"));
        results.push((label, out[0][..dwords as usize].to_vec()));
    }
    results
}

/// DS `op` with its destination, address and two data VGPRs, and `offset0` / `offset1`.
const fn ds_raw(
    op: u32,
    vdst: u32,
    addr: u32,
    data0: u32,
    data1: u32,
    offset0: u32,
    offset1: u32,
) -> [u32; 2] {
    [
        0x36 << 26 | op << 18 | offset1 << 8 | offset0,
        vdst << 24 | data1 << 16 | data0 << 8 | addr,
    ]
}

/// 1) `all_lane_blocks` marks a per-lane loop's latch block as not run by every lane;
/// 2) `CS_TransmissionVolumetrics_GenerateTiles` pattern (8 x 8 Wave64 group: per-lane loop
///    over local lights followed by a skipped `s_bcnt1` + `v_mbcnt` + `buffer_atomic_add` +
///    `v_readfirstlane` tile-list append) keeps every host half-wave converged across the loop
///    by default (`LEONIDA_LOOPS_WAVE` unset) and drops zero tiles across 64 groups;
/// 3) a refused 1-D `[64, 1, 1]` Wave64 compute program with divergent cross-half LDS reads
///    and writes is rescued by the paired form at `BeforeWide` instead of failing with
///    `"no wave32 lowering for this wave64 program"`.
#[test]
fn post_loop_wave_append_and_1d_refused_group_translate_cleanly_on_wave32() {
    use crate::native::ComputeIo;

    // 1) Inside a per-lane loop, the latch itself is revisited only by remaining lanes.
    let loop_native = after_loop_program(64);
    let loop_ir = crate::spill::build(&loop_native).expect("build");
    let loop_st = structure::structure(&loop_ir).expect("structure");
    let latch = (0..loop_ir.blocks.len())
        .find(|&b| {
            loop_ir.blocks[b]
                .insts
                .last()
                .is_some_and(|i| i.name() == "s_cbranch_scc1")
        })
        .expect("loop latch");
    let all = lower::all_lane_blocks(&loop_st).expect("all_lane_blocks");
    assert!(
        !all[latch],
        "per-lane loop latch B{latch} must not be marked as run by every lane"
    );

    // 2) `GenerateTiles` pattern: 8 x 8 group (s6 = GroupId(0), v0/v1 = thread x/y), per-lane
    //    loop where lane t runs ((t * 7 + s0) & 15) + 1 iterations, then a skipped tile append.
    let mut append = vec![
        sop1(0x10, 7, EXEC), // s_bcnt1_i32_b64 s7, exec
    ];
    append.extend(vop3(0x365, 8, EXEC, k(0))); // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
    append.extend(vop3(0x366, 8, EXEC + 1, v(8))); // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
    append.extend([
        vop1(0x01, 9, 7),         // v_mov_b32 v9, s7
        vopc(0xC2, k(0), 8),      // v_cmp_eq_u32 vcc, 0, v8
        sop1(0x24, 14, 106),      // s_and_saveexec_b64 s[14:15], vcc
        0xE000_4000 | 0x32 << 18, // buffer_atomic_add v9, off, s[8:11], 0 glc
        0x8002_0900,
        sop1(0x04, EXEC, 14),      // s_mov_b64 exec, s[14:15]
        vop1(0x02, 16, v(9)),      // v_readfirstlane_b32 s16, v9
        vop2(0x25, 10, 16, 8),     // v_add_nc_u32 v10, s16, v8
        vop2(0x25, 10, k(1), 10),  // v_add_nc_u32 v10, 1, v10
        vop2(0x1A, 10, k(2), 10),  // v_lshlrev_b32 v10, 2, v10
        sop2(0x1E, 17, 6, k(8)),   // s_lshl_b32 s17, s6, 8
        vop2(0x1C, 11, 17, 2),     // v_or_b32 v11, s17, v2
        vop2(0x1C, 11, LIT, 11),   // v_or_b32 v11, 0x10000, v11
        0x0001_0000,
    ]);
    append.extend(store(11, 10, 0));

    let mut gen_words = vec![
        vop2(0x1A, 2, k(3), 1),  // v_lshlrev_b32 v2, 3, v1
        vop2(0x25, 2, v(2), 0),  // v_add_nc_u32 v2, v2, v0
        vop2(0x25, 4, 0, 2),     // v_add_nc_u32 v4, s0, v2
        vop2(0x1B, 4, k(15), 4), // v_and_b32 v4, 15, v4
        vop2(0x1B, 5, 1, 2),     // v_and_b32 v5, s1, v2
        vop1(0x01, 7, k(0)),     // v_mov_b32 v7, 0
        sop1(0x03, 18, k(0)),    // s_mov_b32 s18, 0
        sop1(0x04, 2, EXEC),     // s_mov_b64 s[2:3], exec
        sop1(0x04, 12, EXEC),    // s_mov_b64 s[12:13], exec
        sop1(0x04, 14, EXEC),    // s_mov_b64 s[14:15], exec
        sop2(0x0F, EXEC, 14, 12), // loop: s_and_b64 exec, s[14:15], s[12:13]
        vop2(0x25, 7, k(1), 7),  // v_add_nc_u32 v7, 1, v7
        sop1(0x04, EXEC, 14),    // s_mov_b64 exec, s[14:15]
        sop2(0x02, 18, 18, k(1)), // s_add_i32 s18, s18, 1
    ];
    gen_words.extend(vop3(0xC4, 14, 18, v(4))); // v_cmp_gt_u32 s[14:15], s18, v4
    gen_words.extend([
        sop1(0x24, 14, 14),       // s_and_saveexec_b64 s[14:15], s[14:15]
        sop2(0x15, 12, 12, EXEC), // s_andn2_b64 s[12:13], s[12:13], exec
        sopp(0x05, -9),           // s_cbranch_scc1 loop
        sop1(0x04, EXEC, 2),      // s_mov_b64 exec, s[2:3]
        vopc(0xC5, k(0), 5),      // v_cmp_ne_u32 vcc, 0, v5
        sop1(0x24, 12, 106),      // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, append.len() as i16), // s_cbranch_execz past append
    ]);
    gen_words.extend(append);
    gen_words.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]

    let mut gen_native = native_of(&gen_words, true, 64);
    gen_native.io = StageIo::Cs(ComputeIo {
        rsrc2: 6 << 1 | 1 << 7 | 1 << 11, // 6 user SGPRs -> GroupId(0) in s6, thread x/y in v0/v1
        threads: [8, 8, 1],
    });
    let p = crate::spill::build(&gen_native).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &gen_native.layout, gen_native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &gen_native).expect("raise");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let loops_before = super::TEST_LOOPS_TAKEN.get();
    let gen_shader = super::emit(&c, &gen_native, &p, &st, &io, &res).expect("emit GenerateTiles");
    let loops_taken = super::TEST_LOOPS_TAKEN.get() - loops_before;
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut gen_shader.dxil.clone())
            .expect("DXIL validation failed");
    }

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let num_groups = 64u32;
    for (s0, s1) in [(3u32, 0x3Fu32), (7, 0x15), (11, 0x20)] {
        let mut want_tiles: Vec<u32> = (0..num_groups)
            .flat_map(|g| {
                (0..64u32)
                    .filter(move |&t| t & s1 != 0)
                    .map(move |t| 0x0001_0000 | (g << 8) | t)
            })
            .collect();
        want_tiles.sort_unstable();
        for (label, out) in on_hosts(&gen_shader, [s0, s1], 1 + num_groups * 64, [num_groups, 1, 1])
        {
            assert_eq!(
                out[0] as usize,
                want_tiles.len(),
                "{label} (s0={s0}, s1={s1:#x}): tile count {} != {}",
                out[0],
                want_tiles.len()
            );
            let mut got = out[1..=want_tiles.len()].to_vec();
            got.sort_unstable();
            assert_eq!(
                got, want_tiles,
                "{label} (s0={s0}, s1={s1:#x}): corrupted or overwritten tile slots"
            );
        }
    }
    assert!(
        loops_taken >= 1,
        "default Wave64-on-32 lowering must keep host waves together across per-lane loops"
    );

    // 3) 1-D `[64, 1, 1]` Wave64 group with divergent cross-half LDS read+write and scalar update.
    let mut branch = vec![
        sop1(0x03, 20, k(2)),    // s_mov_b32 s20, 2 (scalar modified inside branch)
        vop2(0x1A, 1, k(2), 0),  // v_lshlrev_b32 v1, 2, v0
        vop2(0x25, 2, k(10), 0), // v_add_nc_u32 v2, 10, v0
        0xD834_0000,
        0x0000_0201,             // ds_write_b32 v1, v2
        vop2(0x1D, 3, k(32), 0), // v_xor_b32 v3, 32, v0
        vop2(0x1A, 3, k(2), 3),  // v_lshlrev_b32 v3, 2, v3
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
    ];
    let mut one_d_words = vec![
        sop1(0x03, 20, k(1)),               // s_mov_b32 s20, 1
        vop1(0x01, 4, k(0)),                // v_mov_b32 v4, 0
        vopc(0xC4, 0, 0),                   // v_cmp_gt_u32 vcc, s0, v0
        sop1(0x24, 12, 106),                // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, branch.len() as i16),    // s_cbranch_execz past branch
    ];
    one_d_words.append(&mut branch);
    one_d_words.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        vop1(0x01, 5, 20),    // v_mov_b32 v5, s20
    ]);
    one_d_words.extend(stores([4, 5, 0, 0]));
    let one_d = program(&one_d_words, 64, true);
    let p = crate::spill::build(&one_d).expect("build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &one_d.layout, one_d.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &one_d).expect("raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let paired_before = super::TEST_PAIRED_TAKEN.get();
    let one_d_shader =
        super::emit(&c, &one_d, &p, &st, &io, &res).expect("1-D Wave64 group rescued by paired");
    assert_eq!(super::TEST_PAIRED_TAKEN.get() - paired_before, 1);
    lower::TEST_HOST_WAVE.set(was);
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut one_d_shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    for limit in [0u32, 1, 17, 32, 45, 64] {
        for (label, out) in on_hosts(&one_d_shader, [limit, 0], 256, [1, 1, 1]) {
            let expected_s20 = if limit == 0 { 1 } else { 2 };
            for t in 0..64u32 {
                let base = (4 * t) as usize;
                assert_eq!(out[base + 1], expected_s20, "{label} limit={limit} t={t} s20");
                if t >= limit {
                    assert_eq!(out[base], 0, "{label} limit={limit} inactive t={t}");
                } else if (t ^ 32) < limit {
                    assert_eq!(
                        out[base],
                        (t ^ 32) + 10,
                        "{label} limit={limit} active partner t={t}"
                    );
                }
            }
        }
    }
}

/// A whole-wave section (`s_or_saveexec_b64 -1` .. `s_mov_b64 exec, saved`) that broadcasts a
/// fixed console lane via `v_readlane_b32` (both into an SGPR and copied into a VGPR) preserves
/// the source lane's provenance `0..63` instead of collapsing `Sym::Own` to each lane's own
/// value, both across the whole wave and inside a divergent branch where the read lane was
/// inactive in `EXEC`.
#[test]
fn whole_wave_section_fixed_lane_broadcast_preserves_lane_provenance() {
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    for lane in [0u32, 19, 31, 32, 37, 63] {
        let mut sec = vec![
            sop1(0x03, 20, k(2)), // s_mov_b32 s20, 2 (keeps the per-lane branch when s0 > 0)
            0xBE84_25C1,          // s_or_saveexec_b64 s[4:5], -1
        ];
        sec.extend(vop3(0x360, 6, v(7), k(lane))); // v_readlane_b32 s6, v7, <lane>
        sec.extend([
            vop1(0x01, 8, 6), // v_mov_b32 v8, s6 (VGPR broadcast of the fixed lane)
            0xBEFE_0404,      // s_mov_b64 exec, s[4:5]
            vop1(0x01, 9, 6), // v_mov_b32 v9, s6 (SGPR read after the section)
        ]);
        // Store inside the branch too so `without_early_outs` / `without_skips` cannot drop it.
        sec.extend(stores([8, 9, 7, 0]));

        let mut words = vec![
            vop2(0x25, 7, LIT, 0), // v_add_nc_u32 v7, 0x12340000, v0
            0x1234_0000,
            sop1(0x03, 20, k(1)),            // s_mov_b32 s20, 1
            vopc(0xC3, 0, 0),                // v_cmp_le_u32 vcc, s0, v0 (lanes v0 >= s0 run)
            sop1(0x24, 12, 106),             // s_and_saveexec_b64 s[12:13], vcc
            sopp(0x08, sec.len() as i16),    // s_cbranch_execz past sec
        ];
        words.extend(sec);
        words.extend([
            sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
            vop1(0x01, 10, 20),   // v_mov_b32 v10, s20
        ]);
        let native = program(&words, 64, false);
        let paired_shader = paired(&native);

        let p = crate::spill::build(&native).expect("build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("raise");
        let was = lower::TEST_HOST_WAVE.replace(Some(32));
        let emitted_shader = super::emit(&c, &native, &p, &st, &io, &res).expect("emit");
        lower::TEST_HOST_WAVE.set(was);
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut emitted_shader.dxil.clone())
                .expect("DXIL validation failed");
        }

        for (form, shader) in [("paired", &paired_shader), ("emit", &emitted_shader)] {
            for start in [0u32, 16, 40] {
                for (label, out) in on_hosts(shader, [start, 0], 256, [1, 1, 1]) {
                    let broadcast = 0x1234_0000 + lane;
                    for t in 0..64u32 {
                        let got = &out[(4 * t) as usize..(4 * t + 4) as usize];
                        let want = if t >= start {
                            [broadcast, broadcast, 0x1234_0000 + t, t]
                        } else {
                            [0, 0, 0, 0]
                        };
                        assert_eq!(
                            got, want,
                            "{form}/{label} lane={lane} start={start} thread={t}"
                        );
                    }
                }
            }
        }
    }
}

/// `v_readlane_b32` in the paired form for the two compiler patterns `Lower::valu` handles
/// before lane shuffles:
/// 1) reading the one lane of a whole-wave section VGPR that holds the completed reduction
///    (`Section::reads`, e.g. lane 63 after `WAVE_OR_V7_TO_S7[..14]` + `v_readlane s7, v1, 0` +
///    `v_or v1, s7, v1`, where lanes 0..31 hold only the lower half's OR so `Section::shapes`
///    is empty);
/// 2) restoring a uniform scalar parked via `v_writelane_b32` in a scratch VGPR whose other
///    lanes hold an unmodelled whole-wave section value (`Resources::restored_lanes`).
#[test]
fn paired_readlane_after_whole_wave_section_and_restored_parked_scalar() {
    let mut words = vec![
        vop1(0x01, 5, k(1)),   // v_mov_b32 v5, 1
        vop2(0x16, 6, k(1), 0), // v_lshrrev_b32 v6, 1, v0
        vop2(0x1A, 7, v(6), 5), // v_lshlrev_b32 v7, v6, v5: 1 << (t >> 1)
    ];
    // Asymmetric whole-wave OR: only lanes 32..63 end up holding all 64 lanes' OR in v1.
    words.extend(&super::wave::WAVE_OR_V7_TO_S7[..14]);
    words.extend([
        0xD760_0007,
        0x0001_0101, // v_readlane_b32 s7, v1, 0
        0x3802_0207, // v_or_b32 v1, s7, v1
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        0xD760_0006,
        0x0001_7F01, // v_readlane_b32 s6, v1, 63 (`Section::reads`)
        // Scratch VGPR v10 clobbered by an unmodelled whole-wave `v_bfrev_b32` of a VGPR:
        0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
        vop1(0x38, 10, v(0)), // v_bfrev_b32 v10, v0 (`Sym::Unknown` in every lane)
        0xBEFE_0404, // s_mov_b64 exec, s[4:5]
        // Park uniform root constant s0 in lane 5 of v10 and restore into s16:
        0xD761_000A,
        (128 + 5) << 9, // v_writelane_b32 v10, s0, 5
        0xD760_0010,
        (128 + 5) << 9 | (256 + 10), // v_readlane_b32 s16, v10, 5 (`restored_lanes`)
        vop1(0x01, 8, 6),            // v_mov_b32 v8, s6
        vop1(0x01, 9, 16),           // v_mov_b32 v9, s16
    ]);
    words.extend(stores([8, 9, 0, 0]));
    let native = program(&words, 64, false);
    let shader = paired(&native);
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for parked_val in [0xCAFE_BABEu32, 0x1357_9BDF, 42] {
        for (label, out) in on_hosts(&shader, [parked_val, 0], 256, [1, 1, 1]) {
            let want: Vec<u32> = (0..64)
                .flat_map(|t| [u32::MAX, parked_val, t, t])
                .collect();
            assert_eq!(out, want, "{label} parked_val={parked_val:#x}");
        }
    }
}

/// Bounds-checked multi-dword (`ds_write_b64` / `ds_read_b64`), strided-64
/// (`ds_write2st64_b32` / `ds_read2st64_b32`), and concurrent sub-dword
/// (`ds_write_b16` / `ds_read_u16` / `ds_read_i16` with lower and upper halves sharing each
/// LDS dword) operations in the paired form, including out-of-bounds reads returning 0 and
/// out-of-bounds writes being dropped cleanly.
#[test]
fn paired_lds_wide_strided_and_subdword_accesses_across_halves() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1) `ds_write_b64` (0x4D) & `ds_read_b64` (0x76) across halves + out-of-bounds (512 B LDS).
    let mut b64_words = vec![
        vop2(0x1A, 1, k(3), 0), // v1 = 8 * t
        vop2(0x25, 2, LIT, 0),
        0x0000_A000, // v2 = 0xA000 + t
        vop2(0x25, 3, LIT, 0),
        0x0000_B000, // v3 = 0xB000 + t
    ];
    b64_words.extend(ds_raw(0x4D, 0, 1, 2, 0, 0, 0)); // ds_write_b64 v1, v[2:3]
    // Out-of-bounds write at 512 + 8 * t (`offset1 = 2` -> 512 bytes): must be dropped.
    b64_words.extend(ds_raw(0x4D, 0, 1, 2, 0, 0, 2)); // ds_write_b64 v1, v[2:3] offset:512
    b64_words.extend([
        vop2(0x1D, 4, k(32), 0), // v4 = t ^ 32
        vop2(0x1A, 4, k(3), 4),  // v4 = 8 * (t ^ 32)
    ]);
    b64_words.extend(ds_raw(0x76, 6, 4, 0, 0, 0, 0)); // ds_read_b64 v[6:7], v4
    b64_words.extend(ds_raw(0x76, 8, 1, 0, 0, 0, 2)); // ds_read_b64 v[8:9], v1 offset:512 (OOB -> 0)
    b64_words.extend(stores([6, 7, 8, 9]));
    let b64_shader = paired(&program(&b64_words, 64, true));
    for (label, out) in on_hosts(&b64_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| [0xA000 + (t ^ 32), 0xB000 + (t ^ 32), 0, 0])
            .collect();
        assert_eq!(out, want, "{label} ds_read_b64 / ds_write_b64");
    }

    // 2) `ds_write2st64_b32` (0x0F) & `ds_read2st64_b32` (0x38) with 1,024 B LDS (256 dwords).
    let mut st64_words = vec![
        vop2(0x1A, 1, k(2), 0), // v1 = 4 * t
        vop2(0x25, 2, LIT, 0),
        100, // v2 = 100 + t
        vop2(0x25, 3, LIT, 0),
        200, // v3 = 200 + t
    ];
    st64_words.extend(ds_raw(0x0F, 0, 1, 2, 3, 0, 1)); // ds_write2st64_b32 v1, v2, v3 offset1:1 (+256 B)
    st64_words.extend([
        vop2(0x1D, 4, k(32), 0), // v4 = t ^ 32
        vop2(0x1A, 4, k(2), 4),  // v4 = 4 * (t ^ 32)
    ]);
    st64_words.extend(ds_raw(0x38, 6, 4, 0, 0, 1, 0)); // ds_read2st64_b32 v[6:7], v4 offset0:1, offset1:0
    st64_words.extend(stores([6, 7, 2, 3]));
    let mut st64_prog = program(&st64_words, 64, false);
    if let StageIo::Cs(cs) = &mut st64_prog.io {
        cs.rsrc2 |= 2 << 15; // 1,024 bytes of LDS
    }
    let st64_shader = paired(&st64_prog);
    for (label, out) in on_hosts(&st64_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| [200 + (t ^ 32), 100 + (t ^ 32), 100 + t, 200 + t])
            .collect();
        assert_eq!(out, want, "{label} ds_read2st64_b32 / ds_write2st64_b32");
    }

    // 3) `ds_write_b16` (0x1F) + `ds_read_u16` (0x3C) + `ds_read_i16` (0x3B):
    //    lower lane n (0..31) writes low half of dword n (`4 * n + 0`), upper lane n + 32
    //    writes high half of the SAME dword n (`4 * n + 2`) with negative sign bit set!
    let mut b16_words = vec![
        vop2(0x1B, 1, k(31), 0), // v1 = t & 31
        vop2(0x1A, 1, k(2), 1),  // v1 = (t & 31) * 4
        vop2(0x16, 2, k(4), 0),  // v2 = t >> 4
        vop2(0x1B, 2, k(2), 2),  // v2 = (t >> 4) & 2 (0 for 0..31, 2 for 32..63)
        vop2(0x1C, 3, v(2), 1),  // v3 = dword_byte + half_byte
        vop2(0x25, 4, LIT, 0),
        0x8100, // v4 = 0x8100 + t (bit 15 set -> negative as i16!)
    ];
    b16_words.extend(ds_raw(0x1F, 0, 3, 4, 0, 0, 0)); // ds_write_b16 v3, v4
    b16_words.push(vop2(0x1D, 5, k(2), 3)); // v5 = v3 ^ 2 (partner half of the same dword!)
    b16_words.extend(ds_raw(0x3C, 6, 5, 0, 0, 0, 0)); // ds_read_u16 v6, v5
    b16_words.extend(ds_raw(0x3B, 7, 5, 0, 0, 0, 0)); // ds_read_i16 v7, v5
    b16_words.extend(stores([6, 7, 0, 0]));
    let b16_shader = paired(&program(&b16_words, 64, true));
    for (label, out) in on_hosts(&b16_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| {
                let u = 0x8100 + (t ^ 32);
                let s = (u as u16 as i16) as i32 as u32;
                [u, s, t, t]
            })
            .collect();
        assert_eq!(out, want, "{label} concurrent ds_write_b16 / ds_read_u16 / ds_read_i16");
    }

    // 4) `ds_write_b8` (0x1E) + `ds_read_u8` (0x3A) + `ds_read_i8` (0x39):
    //    four console lanes (`n`, `n + 16`, `n + 32`, `n + 48`) share each LDS dword `n`.
    let mut b8_words = vec![
        vop2(0x1B, 1, k(15), 0), // v1 = t & 15
        vop2(0x1A, 1, k(2), 1),  // v1 = (t & 15) * 4
        vop2(0x16, 2, k(4), 0),  // v2 = t >> 4 (0..3)
        vop2(0x1C, 3, v(2), 1),  // v3 = 4 * (t & 15) + (t >> 4)
        vop2(0x25, 4, LIT, 0),
        0x80, // v4 = 0x80 + t (bit 7 set -> negative as i8!)
    ];
    b8_words.extend(ds_raw(0x1E, 0, 3, 4, 0, 0, 0)); // ds_write_b8 v3, v4
    b8_words.push(vop2(0x1D, 5, k(2), 3)); // v5 = v3 ^ 2 (cross-half partner byte in same dword)
    b8_words.extend(ds_raw(0x3A, 6, 5, 0, 0, 0, 0)); // ds_read_u8 v6, v5
    b8_words.extend(ds_raw(0x39, 7, 5, 0, 0, 0, 0)); // ds_read_i8 v7, v5
    b8_words.extend(stores([6, 7, 0, 0]));
    let b8_shader = paired(&program(&b8_words, 64, true));
    for (label, out) in on_hosts(&b8_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| {
                let u = (0x80 + (t ^ 32)) & 0xFF;
                let s = (u as u8 as i8) as i32 as u32;
                [u, s, t, t]
            })
            .collect();
        assert_eq!(out, want, "{label} concurrent ds_write_b8 / ds_read_u8 / ds_read_i8");
    }

    // 5) `_d16` and `_d16_hi` half preservation:
    //    `ds_write_b16_d16_hi` (0xA1) writes the source VGPR's high half, `ds_read_u16_d16` (0xA6)
    //    replaces only the low half, and `ds_read_u16_d16_hi` (0xA7) replaces only the high half.
    let mut d16_words = vec![
        vop2(0x1B, 1, k(31), 0), // v1 = t & 31
        vop2(0x1A, 1, k(2), 1),  // v1 = (t & 31) * 4
        vop2(0x16, 2, k(4), 0),  // v2 = t >> 4
        vop2(0x1B, 2, k(2), 2),  // v2 = (t >> 4) & 2
        vop2(0x1C, 3, v(2), 1),  // v3 = byte offset
        vop2(0x25, 4, LIT, 0),
        0xC000,                  // v4 = 0xC000 + t
        vop2(0x1A, 4, k(16), 4), // v4 = (0xC000 + t) << 16
        vop2(0x1C, 4, LIT, 4),
        0x0000_BEEF, // v4 = ((0xC000 + t) << 16) | 0xBEEF
        vop1(0x01, 6, LIT),
        0xDEAD_1111,
        vop1(0x01, 7, LIT),
        0x2222_FACE,
    ];
    d16_words.extend(ds_raw(0xA1, 0, 3, 4, 0, 0, 0)); // ds_write_b16_d16_hi v3, v4
    d16_words.push(vop2(0x1D, 5, k(2), 3)); // v5 = partner half-word
    d16_words.extend(ds_raw(0xA6, 6, 5, 0, 0, 0, 0)); // ds_read_u16_d16 v6, v5
    d16_words.extend(ds_raw(0xA7, 7, 5, 0, 0, 0, 0)); // ds_read_u16_d16_hi v7, v5
    d16_words.extend(stores([6, 7, 0, 0]));
    let d16_shader = paired(&program(&d16_words, 64, true));
    for (label, out) in on_hosts(&d16_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| {
                let p = 0xC000 + (t ^ 32);
                [0xDEAD_0000 | p, (p << 16) | 0xFACE, t, t]
            })
            .collect();
        assert_eq!(out, want, "{label} ds_write_b16_d16_hi / ds_read_u16_d16 / _d16_hi");
    }

    // 6) `ds_write_b128` (0xDF) / `ds_read_b96` (0xFE) / `ds_read_b128` (0xFF) and
    //    `ds_write2st64_b64` (0x4F) / `ds_read2st64_b64` (0x78) with 2,048 B LDS (512 dwords).
    let mut wide_words = vec![
        vop2(0x1A, 1, k(4), 0), // v1 = 16 * t (0..1024 B)
        vop2(0x25, 4, LIT, 0),
        0x1000,
        vop2(0x25, 5, LIT, 0),
        0x2000,
        vop2(0x25, 6, LIT, 0),
        0x3000,
        vop2(0x25, 7, LIT, 0),
        0x4000,
    ];
    wide_words.extend(ds_raw(0xDF, 0, 1, 4, 0, 0, 0)); // ds_write_b128 v1, v[4:7]
    wide_words.extend([
        vop2(0x1D, 2, k(32), 0), // v2 = t ^ 32
        vop2(0x1A, 3, k(4), 2),  // v3 = 16 * (t ^ 32)
    ]);
    wide_words.extend(ds_raw(0xFE, 8, 3, 0, 0, 0, 0)); // ds_read_b96 v[8:10], v3
    wide_words.extend(ds_raw(0xFF, 12, 3, 0, 0, 0, 0)); // ds_read_b128 v[12:15], v3
    // `ds_write2st64_b64` / `ds_read2st64_b64` in the upper 1,024 B (`1024 + 8 * t`, stride 512 B).
    wide_words.extend([
        vop2(0x1A, 1, k(3), 0), // v1 = 8 * t
        vop2(0x25, 1, LIT, 1),
        1024, // v1 = 1024 + 8 * t
        vop2(0x1A, 3, k(3), 2),
        vop2(0x25, 3, LIT, 3),
        1024, // v3 = 1024 + 8 * (t ^ 32)
    ]);
    wide_words.extend(ds_raw(0x4F, 0, 1, 4, 6, 0, 1)); // ds_write2st64_b64 v1, v[4:5], v[6:7] offset1:1 (+512 B)
    wide_words.extend(ds_raw(0x78, 16, 3, 0, 0, 1, 0)); // ds_read2st64_b64 v[16:19], v3 offset0:1, offset1:0
    wide_words.extend([
        vop1(0x01, 11, v(15)),     // v11 = v15 (`stores` clobbers v15)
        vop2(0x25, 16, v(18), 16), // v16 = v16 + v18
        vop2(0x25, 17, v(19), 17), // v17 = v17 + v19
    ]);
    wide_words.extend(stores([8, 10, 11, 16]));
    let mut wide_prog = program(&wide_words, 64, false);
    if let StageIo::Cs(cs) = &mut wide_prog.io {
        cs.rsrc2 |= 4 << 15; // 2,048 bytes of LDS
        wide_prog.vgprs = 24;
    }
    let wide_shader = paired(&wide_prog);
    for (label, out) in on_hosts(&wide_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| {
                let p = t ^ 32;
                [0x1000 + p, 0x3000 + p, 0x4000 + p, (0x3000 + p) + (0x1000 + p)]
            })
            .collect();
        assert_eq!(out, want, "{label} ds_write_b128 / ds_read_b96 / ds_read_b128 / 2st64_b64");
    }

    // 7) `ds_sub_rtn_u32` (0x21, CAS loop) & `ds_cmpst_rtn_b32` (0x30) + OOB return 0.
    let mut rtn_words = vec![
        vop2(0x1A, 1, k(2), 0), // v1 = 4 * t
        vop2(0x25, 2, LIT, 0),
        10_000, // v2 = 10_000 + t
    ];
    rtn_words.extend(ds_raw(0x0D, 0, 1, 2, 0, 0, 0)); // ds_write_b32 v1, v2
    rtn_words.extend([
        vop2(0x1D, 3, k(32), 0), // v3 = p = t ^ 32
        vop2(0x1A, 4, k(2), 3),  // v4 = 4 * p
        vop2(0x25, 5, LIT, 0),
        100, // v5 = 100 + t
    ]);
    rtn_words.extend(ds_raw(0x21, 6, 4, 5, 0, 0, 0)); // ds_sub_rtn_u32 v6, v4, v5
    rtn_words.extend([
        vop2(0x25, 8, LIT, 3),
        100,                     // v8 = 100 + p
        vop2(0x26, 7, v(2), 8),  // v7 = (10_000 + t) - (100 + p)
        vop2(0x25, 9, LIT, 0),
        0x7700,                  // v9 = 0x7700 + t
    ]);
    rtn_words.extend(ds_raw(0x30, 10, 1, 7, 9, 0, 0)); // ds_cmpst_rtn_b32 v10, v1, v7, v9
    rtn_words.extend(ds_raw(0x21, 11, 1, 5, 0, 0, 2)); // OOB ds_sub_rtn_u32 (+512 B) -> 0
    rtn_words.extend(ds_raw(0x36, 12, 4, 0, 0, 0, 0)); // ds_read_b32 v12, v4
    rtn_words.extend(stores([6, 10, 11, 12]));
    let rtn_shader = paired(&program(&rtn_words, 64, true));
    for (label, out) in on_hosts(&rtn_shader, [0, 0], 256, [1, 1, 1]) {
        let want: Vec<u32> = (0..64u32)
            .flat_map(|t| {
                let p = t ^ 32;
                [10_000 + p, (10_000 + t) - (100 + p), 0, 0x7700 + p]
            })
            .collect();
        assert_eq!(out, want, "{label} ds_sub_rtn_u32 / ds_cmpst_rtn_b32");
    }
}

/// A spilled 64-thread Wave64 compute program dispatched by thread count
/// (`USER_DISPATCH_THREADS_X`) in the paired form across two groups (`[2, 1, 1]`):
/// - `USER_DISPATCH_THREADS_X` reports console group width `64` (not the host's `32`);
/// - all 32 host threads stay in the wave so cross-half LDS barriers (`group_sync`) and wave
///   intrinsics never deadlock or lose threads, even when a group has 0, 1, 16, 33, or 45
///   active console lanes;
/// - `s_bcnt1_i32_b64(exec)` (`mask_dword`), `WAVE_OR_V7_TO_S7` (`paired_shape`), and
///   cross-half LDS (`ds_write_b32` + `ds_read_b32`) mask lower (`0..31`) and upper (`32..63`)
///   halves independently.
#[test]
fn paired_partial_thread_counted_dispatch_masks_both_halves_and_keeps_barriers() {
    use crate::native::{ComputeIo, HwStage, ResourceType, RootParam, UsedResource};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let mut words = vec![
        // Spilled user-data table load from s[0:1] + 0 (user_data 16).
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25,   // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        // s6 = s_bcnt1_i32_b64(exec)
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        // Cross-half LDS write + read: lane writes (t + 100) to lds[t], reads lds[t ^ 32].
        vop2(0x1A, 8, k(2), 0), // v8 = 4 * v0
        vop2(0x25, 9, LIT, 0),
        100, // v9 = 100 + v0
        0xD834_0000,
        0x0000_0908,             // ds_write_b32 v8, v9
        vop2(0x1D, 10, k(32), 0), // v10 = v0 ^ 32
        vop2(0x1A, 10, k(2), 10), // v10 = 4 * (v0 ^ 32)
        0xD8D8_0000,
        0x0B00_000A, // ds_read_b32 v11, v10
        // Whole-wave OR of `1 << (v0 >> 1)` into s7.
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    // Store 4 dwords at ((s12 * 64 + v0) * 16): s12 is GroupId(0) (user_sgprs = 2 -> s2? Wait:
    // spilled user_sgprs = 2 uses s0..s1, so GroupId(0) is in s2 BEFORE `s_mov_b32 s2, s0`!
    // Copy s2 into s18 right at entry!).
    let mut entry = vec![sop1(0x03, 18, 2)]; // s_mov_b32 s18, s2 (GroupId(0))
    entry.append(&mut words);
    entry.extend([
        sop2(0x1E, 19, 18, k(6)),  // s_lshl_b32 s19, s18, 6 (group * 64)
        vop2(0x25, 12, 19, 0),     // v_add_nc_u32 v12, s19, v0 (global thread x)
        vop2(0x1A, 12, k(4), 12),  // v_lshlrev_b32 v12, 4, v12 (* 16 bytes)
        vop1(0x01, 2, 6),          // v2 = s6 (launched count in wave)
        vop1(0x01, 3, 7),          // v3 = s7 (wave OR)
    ]);
    for (n, r) in [2u32, 3, 11, 9].into_iter().enumerate() {
        entry.extend(store(r, 12, 4 * n as u32));
    }
    entry.push(0xBF81_0000); // s_endpgm

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 1 << 7 | 1 << 15, // 2 user SGPRs (spilled), GroupId(0) in s2, 512 B LDS
            threads: [64, 1, 1],
        }),
        code: entry.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    assert!(crate::spill::is_spilled(&native));
    let shader = paired(&native);
    let limit_ud = *shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("USER_DISPATCH_THREADS_X");
    assert_eq!(
        limit_ud.dword, 64,
        "paired thread-counted dispatch must report console group width 64"
    );

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (warp, label) in [(false, "hardware"), (true, "warp")] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: `waves` has the layout and byte length expected by `OPTIONS1`.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                size_of_val(&waves) as u32,
            )
        }
        .is_ok();
        if !ok
            || !waves.WaveOps.as_bool()
            || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32)
        {
            continue;
        }
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            if !warp {
                panic!("hardware rejected paired partial-dispatch pipeline");
            }
            continue;
        };
        for count in [0u32, 1, 16, 31, 32, 33, 45, 63, 64, 65, 96, 97, 127, 128] {
            let total = if count == 0 { 128 } else { count };
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            ud[limit_ud.index as usize] = count;
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128 * 4)],
                        samplers: &[],
                        groups: [2, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label} dispatch (count {count}) failed: {e}"));
            for g in 0..2u32 {
                let active = total.saturating_sub(g * 64).min(64);
                let want_or = (0..active).fold(0u32, |acc, l| acc | (1 << (l >> 1)));
                for l in 0..64u32 {
                    let idx = ((g * 64 + l) * 4) as usize;
                    let got = &out[0][idx..idx + 4];
                    if l >= active {
                        assert_eq!(got, [0, 0, 0, 0], "{label} count={count} g={g} inactive l={l}");
                    } else {
                        assert_eq!(got[0], active, "{label} count={count} g={g} l={l} bcnt");
                        assert_eq!(got[1], want_or, "{label} count={count} g={g} l={l} wave_or");
                        assert_eq!(got[3], 100 + l, "{label} count={count} g={g} l={l} self");
                        if (l ^ 32) < active {
                            assert_eq!(
                                got[2],
                                100 + (l ^ 32),
                                "{label} count={count} g={g} l={l} partner_lds"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Regression tests for Cycle-2 Wave64-on-Wave32 lowering invariants:
/// 1) `Lower::wave_wide`'s `host_wide` branch masks `mine` by `self.partial_active` for both
///    `any == true` (`s_cbranch_execnz`) and `any == false` (`s_cbranch_execz`) so unlaunched
///    threads past `USER_DISPATCH_THREADS_X` in spilled `halves`/`exchange` Wave64 shaders never
///    spin `waveAnyTrue` to `LOOP_LIMIT` or hold `waveAllTrue` false;
/// 2) `lower::lane_regions` (`all_lane_blocks`, `branches_around`) merges multi-latch loop bodies
///    sharing a header so a per-lane `continue` back-edge (direct or trampolined) before a
///    uniform latch marks post-dominating loop-body blocks `all_lane_blocks == false` and names
///    the `continue` branch in `branches_around`, avoiding divergent barriers;
/// 3) `lower::lane_regions` intersects each retreating edge's backward walk with forward
///    reachability from `head` so an irreducible 2-entry loop marks only the loop SCC without
///    leaking into entry block `0`.
#[test]
fn counted_host_wide_loop_and_continue_or_irreducible_lane_regions() {
    use crate::native::{ComputeIo, HwStage, ResourceType, RootParam, UsedResource};
    use crate::structure::{Bool, LaneExit};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
    };

    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    // 1) Spilled 1-D `[64, 1, 1]` Wave64 shader in `halves`/`exchange` + `host_wide` mode:
    //    - `v7` starts at `0x7FFF_FFFF`; `buffer_atomic_and ... glc` on a zeroed UAV overwrites
    //      `v7` with `0` ONLY in launched threads (`memory_guard`), leaving `v7 = 0x7FFF_FFFF` in
    //      unlaunched threads kept for barriers (`partial_active == false`).
    //    - Loop 1 (`s_cbranch_execnz`, `any == true`) runs `v7 + 3` rounds (`3` in launched
    //      threads, `0x8000_0002` -> `LOOP_LIMIT` abort if unlaunched threads are unmasked!).
    //    - Loop 2 (`s_cbranch_execz`, `any == false`) loops while `exec == 0` (`v6 < target`,
    //      where `target = 4` in launched threads and `0` in unlaunched threads: unlaunched
    //      threads have `v6 >= target` -> `exec != 0` on iteration 1, which would cut Loop 2
    //      short after 1 iteration instead of 4 if unlaunched threads were not masked!).
    let mut entry = vec![
        sop1(0x03, 18, 2), // s_mov_b32 s18, s2 (GroupId(0))
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0x3D << 26 | 4 << 6 | 1,
        125 << 25,   // s_load_dword s4, s[2:3], 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,                // s_load_dwordx4 s[8:11], s[4:5], 0
        sop2(0x1E, 19, 18, k(6)), // s_lshl_b32 s19, s18, 6 (group * 64)
        vop2(0x25, 1, 19, 0),     // v_add_nc_u32 v1, s19, v0 (global thread x)
        vop2(0x1A, 2, k(4), 1),   // v_lshlrev_b32 v2, 4, v1 (byte offset = 16 * global_x)
        vop1(0x01, 7, LIT),
        0x7FFF_FFFF, // v7 = 0x7FFF_FFFF in all threads
        // Guarded `buffer_atomic_and v7, v2, s[8:11], 0 offen glc` (opcode 0x35 = atomic_and):
        // launched threads read 0 from zeroed UAV -> v7 = 0; unlaunched keep 0x7FFF_FFFF!
        0xE000_5000 | 0x35 << 18,
        0x8002_0702,
        // Make unlaunched target 0 for Loop 2: `v_cmp_eq_u32 vcc, 0, v7; v_cndmask_b32 v8, 0, v4, vcc`
        vop1(0x01, 4, k(4)),      // v4 = 4
        vopc(0xC2, k(0), 7),      // vcc = (0 == v7): 1 in launched, 0 in unlaunched
        vop2(0x01, 8, k(0), 4),   // v8 = launched ? 4 : 0
        vop2(0x25, 7, k(3), 7),   // v7 = launched ? 3 : 0x8000_0002
        vop1(0x01, 5, k(0)),    // v5 = 0
        sop1(0x04, 14, EXEC),   // s_mov_b64 s[14:15], exec
        // Loop 1 (`s_cbranch_execnz`, `any == true`):
        vop2(0x25, 5, k(1), 5), // loop1: v5 += 1
        0x7DA8_0B07,            // v_cmpx_gt_u32 exec, v7, v5
        sopp(0x09, -3),         // s_cbranch_execnz loop1
        sop1(0x04, EXEC, 14),   // s_mov_b64 exec, s[14:15]
        // Loop 2 (`s_cbranch_execz`, `any == false`): loops while `exec == 0` (`v6 < v8`)
        vop1(0x01, 6, k(0)),        // v6 = 0
        sop1(0x04, EXEC, 14),       // loop2: s_mov_b64 exec, s[14:15]
        vop2(0x25, 6, k(1), 6),     // v6 += 1
        vopc(0xC3, v(8), 6),        // v_cmp_le_u32 vcc, v8, v6 (1 when v6 >= v8)
        sop2(0x0F, EXEC, 14, 106),  // s_and_b64 exec, s[14:15], vcc
        sopp(0x08, -5),             // s_cbranch_execz loop2
        sop1(0x04, EXEC, 14),       // s_mov_b64 exec, s[14:15]
        // Cross-half lane reads so `emit` uses `halves`/`exchange` + `host_wide` (`TEST_LOOPS_TAKEN >= 1`),
        // and reading lane 40's `v6` proves an unlaunched upper half-wave (`count_in_group <= 32`)
        // exits Loop 2 on iteration 1 (`v6 == 1`) instead of spinning to `LOOP_LIMIT`.
        0xD760_0006,
        0x0001_0105, // v_readlane_b32 s6, v5, 0
        0xD760_0007,
        (128 + 40) << 9 | (256 + 6), // v_readlane_b32 s7, v6, 40
        vop1(0x01, 3, 6),            // v3 = s6
        vop1(0x01, 9, 7),            // v9 = s7 (lane 40's Loop 2 count)
    ];
    for (n, r) in [5u32, 6, 9, 1].into_iter().enumerate() {
        entry.extend(store(r, 2, 4 * n as u32));
    }
    entry.push(0xBF81_0000); // s_endpgm

    let counted_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 12,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 16,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1 | 1 << 7,
            threads: [64, 1, 1],
        }),
        code: entry.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cp = crate::spill::build(&counted_native).expect("build");
    let cst = structure::structure(&cp).expect("structure");
    let cres =
        resource::track(&cp, &counted_native.layout, counted_native.stage, Some(&cst)).expect("track");
    let cio = io::raise(&cp, &counted_native).expect("raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let loops_before = super::TEST_LOOPS_TAKEN.get();
    let paired_before = super::TEST_PAIRED_TAKEN.get();
    let counted_shader =
        super::emit(&c, &counted_native, &cp, &cst, &cio, &cres).expect("emit counted host_wide");
    let loops_delta = super::TEST_LOOPS_TAKEN.get() - loops_before;
    let paired_delta = super::TEST_PAIRED_TAKEN.get() - paired_before;
    lower::TEST_HOST_WAVE.set(was);
    assert!(loops_delta >= 1, "expected host_wide loop lowering");
    assert_eq!(paired_delta, 0, "expected halves/exchange lowering rather than paired");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut counted_shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    let limit_ud = *counted_shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("USER_DISPATCH_THREADS_X");
    for (warp, label) in [(false, "hardware"), (true, "warp")] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        // SAFETY: `waves` has the layout and byte length expected by `OPTIONS1`.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                size_of_val(&waves) as u32,
            )
        }
        .is_ok();
        if !ok
            || !waves.WaveOps.as_bool()
            || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32)
        {
            continue;
        }
        let (root, pso) = host
            .compute_pipeline(&counted_shader)
            .unwrap_or_else(|e| panic!("{label} rejected counted host_wide pipeline: {e}"));
        for count in [1u32, 16, 31, 32, 33, 45, 64, 80] {
            let mut ud = vec![0u32; counted_shader.user_data_dwords().max(1) as usize];
            ud[limit_ud.index as usize] = count;
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(128 * 4)],
                        samplers: &[],
                        groups: [2, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label} counted host_wide ({count}) failed: {e}"));
            for idx in 0..128u32 {
                let got = &out[0][(4 * idx) as usize..(4 * idx + 4) as usize];
                if idx < count {
                    let g = idx / 64;
                    let active_in_group = count.saturating_sub(g * 64).min(64);
                    // Upper half-wave (lanes 32..63) has `waveAnyTrue(a) == false` when
                    // `active_in_group <= 32`, exiting Loop 2 on iteration 1 (`v6 == 1`);
                    // when `active_in_group > 32`, it runs all 4 iterations (`v6 == 4`).
                    let want_lane40 = if active_in_group <= 32 { 1 } else { 4 };
                    assert_eq!(
                        got,
                        [3, 4, want_lane40, idx],
                        "{label} count={count} active idx={idx}"
                    );
                } else {
                    assert_eq!(got, [0, 0, 0, 0], "{label} count={count} inactive idx={idx}");
                }
            }
        }
    }

    // 2) Counterexample A: per-lane `continue` back-edge (`B2 -> B1`) before a uniform latch
    //    (`B4 -> B1`), with cross-half LDS inside post-dominating loop body `B3`.
    let cont_words = [
        vop1(0x01, 2, k(0)),       // B0: v2 = 0
        vop1(0x01, 4, k(0)),       // v4 = 0
        sop1(0x03, 18, k(0)),      // s18 = 0
        sop1(0x04, 14, EXEC),      // s[14:15] = exec
        // B1 (header):
        sop2(0x02, 18, 18, k(1)),  // s18 += 1
        sop1(0x04, EXEC, 14),      // exec = s[14:15]
        vop2(0x25, 2, k(1), 2),    // v2 += 1
        vopc(0xC4, 0, 0),          // vcc = (s0 > v0): lanes < s0 stay in Body, lanes >= s0 continue!
        sop1(0x24, 12, 106),       // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, -6),            // s_cbranch_execz B1 (per-lane continue to header!)
        // B2 (Body — post-dominates the continue branch via later iterations, yet divergent!):
        vop2(0x1A, 1, k(2), 0),    // v1 = 4 * v0
        vop2(0x25, 3, k(50), 0),   // v3 = 50 + v0
        0xD834_0000,
        0x0000_0301,               // ds_write_b32 v1, v3
        vop2(0x1D, 5, k(32), 0),   // v5 = v0 ^ 32
        vop2(0x1A, 5, k(2), 5),    // v5 = 4 * (v0 ^ 32)
        0xD8D8_0000,
        0x0400_0005,               // ds_read_b32 v4, v5
        sop1(0x04, EXEC, 14),             // exec = s[14:15]
        0xBF0A_0000 | k(3) << 8 | 18,     // s_cmp_lt_u32 s18, 3
        sopp(0x05, -17),                  // s_cbranch_scc1 B1 (uniform latch!)
    ];
    let mut cont_full = cont_words.to_vec();
    cont_full.extend(stores([2, 4, 0, 0]));
    let cont_prog = program(&cont_full, 64, true);
    let cont_ir = crate::spill::build(&cont_prog).expect("build continue prog");
    let cont_st = structure::structure(&cont_ir).expect("structure continue prog");
    let cont_all = lower::all_lane_blocks(&cont_st).expect("all_lane_blocks");
    let lds_block = (0..cont_ir.blocks.len())
        .find(|&b| cont_ir.blocks[b].insts.iter().any(|i| i.name() == "ds_write_b32"))
        .expect("LDS body block");
    let cont_branch = (0..cont_ir.blocks.len())
        .find(|&b| cont_ir.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("continue branch");
    let after_block = cont_ir.blocks.len() - 1;
    assert!(cont_all[0], "entry B0 must stay all-lanes");
    assert!(
        !cont_all[lds_block],
        "post-dominating loop body B{lds_block} after per-lane continue must NOT be all-lanes"
    );
    assert!(cont_all[after_block], "post-loop exit B{after_block} must reconverge");
    assert_eq!(
        lower::branches_around(&cont_st, &[lds_block]),
        Some(vec![cont_branch]),
        "branches_around must identify the per-lane continue branch"
    );
    let cont_res =
        resource::track(&cont_ir, &cont_prog.layout, cont_prog.stage, Some(&cont_st)).expect("track");
    let cont_io = io::raise(&cont_ir, &cont_prog).expect("raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let cont_shader =
        super::emit(&c, &cont_prog, &cont_ir, &cont_st, &cont_io, &cont_res).expect("emit continue");
    lower::TEST_HOST_WAVE.set(was);
    for limit in [1u32, 16, 40, 64] {
        for (label, out) in on_hosts(&cont_shader, [limit, 0], 256, [1, 1, 1]) {
            for t in 0..64u32 {
                let got = &out[(4 * t) as usize..(4 * t + 4) as usize];
                assert_eq!(got[0], 3, "{label} limit={limit} t={t} iter count");
                if t < limit && (t ^ 32) < limit {
                    assert_eq!(got[1], 50 + (t ^ 32), "{label} limit={limit} t={t} lds");
                } else if t >= limit {
                    assert_eq!(got[1], 0, "{label} limit={limit} t={t} skipped lds");
                }
            }
        }
    }

    // 3) Counterexample B (irreducible 2-entry loop, both entry branch orders) + trampolined continue.
    let LaneExit::Branch { when: lane_when, .. } = cont_st.exits[cont_branch] else {
        panic!("expected per-lane branch");
    };
    for (taken, not_taken) in [(1usize, 2usize), (2, 1)] {
        let mut irr = cont_st.clone();
        irr.wide.clear();
        irr.host_wide.clear();
        irr.exits = vec![
            LaneExit::Branch {
                when: Bool::TRUE, // uniform 2-way entry into {1, 2}
                taken,
                not_taken,
            },
            LaneExit::Jump(2),
            LaneExit::Branch {
                when: lane_when,
                taken: 1,
                not_taken: 3,
            },
            LaneExit::End,
        ];
        assert_eq!(
            lower::all_lane_blocks(&irr),
            Some(vec![true, false, false, true]),
            "irreducible 2-entry loop ({taken}, {not_taken}) must keep entry B0 true"
        );
        assert_eq!(lower::branches_around(&irr, &[0]), Some(vec![]));
    }

    let mut tramp = cont_st.clone();
    tramp.wide.clear();
    tramp.host_wide.clear();
    tramp.exits = vec![
        LaneExit::Jump(1),
        LaneExit::Jump(2),
        LaneExit::Branch {
            when: lane_when,
            taken: 6,
            not_taken: 3,
        },
        LaneExit::Jump(4),
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 1,
            not_taken: 5,
        },
        LaneExit::End,
        LaneExit::Jump(1),
    ];
    assert_eq!(
        lower::all_lane_blocks(&tramp),
        Some(vec![true, false, false, false, false, true, false]),
        "trampolined per-lane continue (B2 -> B6 -> B1) must mark full loop body B1..B4 and B6"
    );

    // 4) Shared-latch per-lane `continue` (`0 -> 1(H) -> 2(lane -> 4 | 3), 3(uniform -> 4 | 5),
    //    4(Jump 1), 5(End)`): single retreating edge `(4 -> 1)` where `2 -> 4` skips `3`.
    let mut shared_latch = cont_st.clone();
    shared_latch.wide.clear();
    shared_latch.host_wide.clear();
    shared_latch.wave_any = vec![None, None, Some(false), None, None, None];
    shared_latch.exits = vec![
        LaneExit::Jump(1),
        LaneExit::Jump(2),
        LaneExit::Branch {
            when: lane_when,
            taken: 4,
            not_taken: 3,
        },
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 4,
            not_taken: 5,
        },
        LaneExit::Jump(1),
        LaneExit::End,
    ];
    assert_eq!(
        lower::all_lane_blocks(&shared_latch),
        Some(vec![true, false, false, false, false, true]),
        "shared-latch per-lane continue must mark post-dominating B2 and B3 false"
    );
    assert_eq!(
        lower::branches_around(&shared_latch, &[3]),
        Some(vec![2]),
        "branches_around must identify shared-latch continue branch B2"
    );

    // 5) Guarded `break` inside a per-lane branch (`0 -> 1(H) -> 2(lane -> 3 | 4),
    //    3(uniform -> 6 | 4), 4 -> 5(uniform -> 1 | 6), 6(End)`): `2` must be marked false too.
    let mut guarded_break = cont_st.clone();
    guarded_break.wide.clear();
    guarded_break.host_wide.clear();
    guarded_break.wave_any = vec![None, None, Some(false), None, None, None, None];
    guarded_break.exits = vec![
        LaneExit::Jump(1),
        LaneExit::Jump(2),
        LaneExit::Branch {
            when: lane_when,
            taken: 3,
            not_taken: 4,
        },
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 6,
            not_taken: 4,
        },
        LaneExit::Jump(5),
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 1,
            not_taken: 6,
        },
        LaneExit::End,
    ];
    assert_eq!(
        lower::all_lane_blocks(&guarded_break),
        Some(vec![true, false, false, false, false, false, true]),
        "guarded break inside per-lane branch must mark B2 false alongside B1, B3..B5"
    );
    assert_eq!(
        lower::branches_around(&guarded_break, &[2]),
        Some(vec![2]),
        "branches_around must identify B2 when B2 itself needs all lanes"
    );

    // 6) Non-expansion checks:
    //    a) Diamond `if/else` inside a uniform loop (`2 -> 3 | 4`, both joining at `5` before
    //       uniform latch `5 -> 1 | 6`) keeps `1`, `2`, `5`, and `6` all `true`.
    let mut diamond_in_loop = cont_st.clone();
    diamond_in_loop.wide.clear();
    diamond_in_loop.host_wide.clear();
    diamond_in_loop.exits = vec![
        LaneExit::Jump(1),
        LaneExit::Jump(2),
        LaneExit::Branch {
            when: lane_when,
            taken: 3,
            not_taken: 4,
        },
        LaneExit::Jump(5),
        LaneExit::Jump(5),
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 1,
            not_taken: 6,
        },
        LaneExit::End,
    ];
    assert_eq!(
        lower::all_lane_blocks(&diamond_in_loop),
        Some(vec![true, true, true, false, false, true, true]),
        "diamond if/else reconverging inside a uniform loop must not expand the loop"
    );

    //    b) Inner per-lane loop (`2 -> 3(lane -> 2 | 4)`) inside an outer uniform loop
    //       (`1 -> 2 .. 4 -> 5(uniform -> 1 | 6)`) marks only `{2, 3}`, leaving `{1, 4, 5}` true.
    let mut nested_loop = cont_st.clone();
    nested_loop.wide.clear();
    nested_loop.host_wide.clear();
    nested_loop.exits = vec![
        LaneExit::Jump(1),
        LaneExit::Jump(2),
        LaneExit::Jump(3),
        LaneExit::Branch {
            when: lane_when,
            taken: 2,
            not_taken: 4,
        },
        LaneExit::Jump(5),
        LaneExit::Branch {
            when: Bool::TRUE,
            taken: 1,
            not_taken: 6,
        },
        LaneExit::End,
    ];
    assert_eq!(
        lower::all_lane_blocks(&nested_loop),
        Some(vec![true, true, false, false, true, true, true]),
        "inner per-lane loop reconverging inside outer uniform loop must not mark outer loop"
    );
}

