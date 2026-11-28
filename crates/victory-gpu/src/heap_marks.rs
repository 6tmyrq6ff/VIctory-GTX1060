//! The heaps' records asked for at the title's submit
//! (`VICTORY_HEAP_SYNC_AT_SUBMIT=1`, off by default).
//!
//! Ported from `trustno1-coder/VIctory-NVIDIA` (`d2e24b3b`) /
//! `Belobug/VIctory-Belobug-AMD` (`673be0e`, `a609a2f`): asks for a
//! descriptor-heap sync round at the title's submit call so syncing overlaps
//! with queue waiting instead of stalling the submitting thread.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether `VICTORY_HEAP_SYNC_AT_SUBMIT=1` is enabled.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_AT_SUBMIT").is_some_and(|v| v == "1"))
}

/// With rounds `asked` asked for and `done` done: the number of a round that
/// begins after now, and whether it must be asked for (`asked + 1`).
pub(crate) fn round_after(asked: u64, done: u64) -> (u64, bool) {
    if asked >= done + 2 { (asked, false) } else { (asked + 1, true) }
}

thread_local! {
    static MARK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(crate) fn set_mark(mark: u64) {
    MARK.set(mark);
}

static PREP_FLOOR: AtomicU64 = AtomicU64::new(0);

pub(crate) fn prep_wrote() {
    PREP_FLOOR.fetch_max(crate::descriptor::round_mark(), Relaxed);
    STATS[PREP_WRITES].fetch_add(1, Relaxed);
}

pub(crate) fn needed() -> u64 {
    if !on() {
        return 0;
    }
    match MARK.get() {
        0 => {
            STATS[NO_MARK].fetch_add(1, Relaxed);
            0
        }
        m => m.max(PREP_FLOOR.load(Relaxed)),
    }
}

pub(crate) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const ROUNDS_ASKED: usize = 0;
pub(crate) const EARLY_ROUNDS: usize = 1;
const PREP_WRITES: usize = 2;
const HEAPS_NS: usize = 3;
const HEAPS: usize = 4;
const NO_MARK: usize = 5;
pub(crate) const LATE_ROUNDS: usize = 6;

pub(crate) fn heaps_waited(ns: u64) {
    STATS[HEAPS_NS].fetch_add(ns, Relaxed);
    STATS[HEAPS].fetch_add(1, Relaxed);
}

/// The frame line's stats, per frame.
pub(crate) fn line(frames: f64) {
    let s: [f64; 7] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed) as f64);
    if !on() {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "the heaps' records asked for at the title's submit, per frame (VICTORY_HEAP_SYNC_AT_SUBMIT=1): the submitting thread \
         waited {:.2} ms in {:.1} preparings; {:.1} rounds asked for at a submit, {:.1} preparings found theirs asked earlier, \
         {:.1} asked it at the preparing, {:.1} had no mark; {:.1} preparings wrote a heap's memory",
        s[HEAPS_NS] / 1e6 / f,
        s[HEAPS] / f,
        s[ROUNDS_ASKED] / f,
        s[EARLY_ROUNDS] / f,
        s[LATE_ROUNDS] / f,
        s[NO_MARK] / f,
        s[PREP_WRITES] / f,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_is_one_that_begins_after_now() {
        assert_eq!(round_after(0, 0), (1, true));
        assert_eq!(round_after(3, 2), (4, true));
        assert_eq!(round_after(5, 2), (5, false));
        assert_eq!(round_after(4, 2), (4, false));
        assert_eq!(round_after(7, 7), (8, true));
    }

    #[test]
    fn the_round_given_begins_after_the_call() {
        let (mut asked, mut done) = (0u64, 0u64);
        let mut began: std::collections::HashMap<u64, u64> = Default::default();
        let mut given: Vec<(u64, u64)> = Vec::new();
        let mut running: Option<u64> = None;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for call in 1..5000u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match seed % 3 {
                0 => {
                    let (round, ask) = round_after(asked, done);
                    if ask {
                        asked += 1;
                    }
                    given.push((call, round));
                }
                1 => {
                    if let Some(r) = running.take() {
                        done = r;
                    }
                }
                _ => {
                    if running.is_none() && asked > done {
                        running = Some(done + 1);
                        began.insert(done + 1, call);
                    }
                }
            }
        }
        for (call, round) in given {
            if let Some(&at) = began.get(&round) {
                assert!(at > call, "round {round} began at {at}, before the call at {call}");
            }
        }
    }
}
