//! Heap buffer pass refreshes delivered in submission order with thin lists
//! (`VICTORY_THIN_HEAP_ORDER`, on unless `0`, with `VICTORY_THIN=1`; ported
//! from Darner PR #302).
//!
//! `draw::State::heap_buffers` runs once per frame on the first recording thread
//! that swaps `host.buffer_frame`. With thin lists (`VICTORY_THIN=1`), another
//! thread can skip the pass and submit its command list BEFORE the pass's
//! `aside` thread has even registered or finished scanning the heap's buffer
//! views, leaving shaders sampling last frame's stale material palettes or
//! character skinning buffers.
//!
//! Opening a detached guard BEFORE `buffer_frame.swap` and holding it until
//! the pass's refreshes are queued here lets `Host::submit` wait (at most
//! `VICTORY_THIN_UPLOAD_WAIT_US`) and splice those refreshes right at the front
//! of the first submitted list's steps.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::texture::hoist::{Hoist, Open};

pub(crate) struct Pass {
    refreshes: Vec<aside::Refresh>,
}

static QUEUED: Hoist<Pass> = Hoist::new();

fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_HEAP_ORDER").is_none_or(|v| v != "0"))
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && crate::list::thin::on();
        if on {
            tracing::info!(
                limit_us = crate::texture::hoist::wait_limit().as_micros() as u64,
                "thin lists: heap buffer pass refreshes execute in submission order (VICTORY_THIN_HEAP_ORDER)"
            );
        }
        on
    })
}

/// Opened before `buffer_frame.swap(frame)` and held until `push` completes.
pub(crate) fn open() -> Open<'static, Pass> {
    QUEUED.open_detached()
}

/// Stats: passes queued, ranges queued, passes claimed, ranges claimed, bytes, waits, wait_us, longest_us, timeouts.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub(crate) fn push(open: Open<'static, Pass>, refreshes: &[aside::Refresh]) {
    if !refreshes.is_empty() {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(refreshes.len() as u64, Ordering::Relaxed);
        QUEUED.push(Pass { refreshes: refreshes.to_vec() });
    }
    drop(open);
}

fn steps(passes: &[Pass]) -> (Vec<Step>, u64) {
    let mut bytes = 0;
    let steps = passes
        .iter()
        .flat_map(|p| &p.refreshes)
        .filter(|(_, from, to)| to > from)
        .map(|(shadow, from, to)| {
            bytes += to - from;
            Step::Refresh(shadow.clone(), *from as usize, (to - from) as usize)
        })
        .collect();
    (steps, bytes)
}

/// At submission, before planning or running steps: waits for open heap passes
/// and splices their refreshes at the front of `first`'s deferred copies.
pub(crate) fn take_into(first: &HostList) {
    let taken = QUEUED.take(crate::texture::hoist::wait_limit());
    let us = taken.waited.as_micros() as u64;
    if us > 0 {
        STATS[5].fetch_add(1, Ordering::Relaxed);
        STATS[6].fetch_add(us, Ordering::Relaxed);
        STATS[7].fetch_max(us, Ordering::Relaxed);
    }
    STATS[8].fetch_add(u64::from(taken.timed_out), Ordering::Relaxed);
    if taken.items.is_empty() {
        return;
    }
    let (steps, bytes) = steps(&taken.items);
    STATS[2].fetch_add(taken.items.len() as u64, Ordering::Relaxed);
    STATS[3].fetch_add(steps.len() as u64, Ordering::Relaxed);
    STATS[4].fetch_add(bytes, Ordering::Relaxed);
    first.deferred().copies.splice(0..0, steps);
}

pub(crate) fn line() {
    if !on() {
        return;
    }
    let [passes, ranges, claimed, moved, bytes, waits, wait_us, longest, timeouts] =
        STATS.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    if passes > 0 || claimed > 0 || timeouts > 0 {
        tracing::info!(
            "thin heap order (VICTORY_THIN_HEAP_ORDER): {passes} passes queued ({ranges} ranges), {claimed} claimed ahead \
             ({moved} ranges, {:.1} MB); waited {waits} times ({wait_us} us, max {longest} us, {timeouts} timeouts)",
            bytes as f64 / 1e6
        );
    }
}
