//! Uploads of textures picked by index put in the order lists are submitted,
//! not the order they were translated (`VICTORY_THIN_UPLOAD_ORDER`, on unless
//! `0`, with thin lists `crate::list::thin`; ported from Darner PR #302).
//!
//! With thin lists (`VICTORY_THIN=1`), recording threads translate command lists
//! out of the order they are submitted. A list's texture pass pops a slot out of
//! the due queue and mirrors/updates its texture while recording the upload on
//! its own list. Another list translated later but submitted earlier then reads
//! the slot by index and samples a host copy whose upload has not run yet:
//! flashing black/cyan character skin and clothing patches.
//!
//! Putting texture-pass uploads into this epoch-guarded queue lets each
//! submission wait (at most `VICTORY_THIN_UPLOAD_WAIT_US`, default 50 ms) for
//! open texture passes and claim their uploads directly on the submission's
//! first prelude, strictly before any list in that submission draws.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::atomic::Ordering::{AcqRel, Relaxed, SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Staging;

/// A texture upload recorded during a bindless texture pass (`heap_textures`),
/// claimable by the next submission's prelude in submission order.
#[derive(Clone)]
pub(crate) struct HoistedUpload {
    pub(crate) staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    pub(crate) resource: usize,
    pub(crate) on_demand: Option<Arc<crate::resource::OnDemand>>,
    pub(crate) grown: bool,
    claimed: Arc<AtomicBool>,
}

impl HoistedUpload {
    pub(crate) fn new(
        staging: Arc<Staging>,
        copy: Arc<crate::resource::HostTexture>,
        resource: usize,
        on_demand: Option<Arc<crate::resource::OnDemand>>,
        grown: bool,
    ) -> Self {
        Self {
            staging,
            copy,
            resource,
            on_demand,
            grown,
            claimed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Atomically claims this upload so exactly one submission's prelude executes it.
    pub(crate) fn claim(&self) -> bool {
        !self.claimed.swap(true, AcqRel)
    }

    /// CPU bookkeeping after staging has been checked/detiled for this submission.
    pub(crate) fn finish_cpu(&self) {
        if self.grown {
            crate::descriptor::host::levels_changed_after(self.staging.memory as u64);
        }
        if let Some(on_demand) = &self.on_demand {
            let waiting = on_demand.uploaded(
                self.staging.detiled.load(Relaxed),
                self.staging.memory as u64,
            );
            self.staging.waiting.store(
                if waiting { crate::host::moment().max(1) } else { 0 },
                Relaxed,
            );
            if waiting {
                crate::descriptor::host::levels_waiting(self.staging.memory as u64);
            }
        } else {
            self.staging.note_held();
        }
    }
}

/// Whether `VICTORY_THIN_UPLOAD_ORDER` is on (unless `0`).
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_UPLOAD_ORDER").is_none_or(|v| v != "0"))
}

/// Whether texture-pass uploads are hoisted to submission order: asked, and thin lists on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && crate::list::thin::on();
        if on {
            tracing::info!(
                limit_us = wait_limit().as_micros() as u64,
                "thin lists: texture-pass uploads execute in submission order (VICTORY_THIN_UPLOAD_ORDER)"
            );
        }
        on
    })
}

/// Maximum time a submission waits for open texture/heap passes (`VICTORY_THIN_UPLOAD_WAIT_US`, default 50 ms).
pub(crate) fn wait_limit() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_THIN_UPLOAD_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(50_000)
    }))
}

thread_local! {
    /// Guards held by this thread so `Hoist::take` on it never waits for itself.
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// True while inside `draw::State::heap_textures` (non-bake bindless texture pass).
    static IN_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn in_texture_pass() -> bool {
    IN_PASS.get()
}

pub(crate) struct PassFlag(bool);

impl Drop for PassFlag {
    fn drop(&mut self) {
        IN_PASS.set(self.0);
    }
}

pub(crate) fn enter_texture_pass() -> PassFlag {
    PassFlag(IN_PASS.replace(true))
}

/// An epoch-guarded queue of items pushed by open passes and drained on submission.
pub(crate) struct Hoist<T> {
    queue: Mutex<Vec<T>>,
    epoch: AtomicU64,
    open: [AtomicU64; 2],
    waiting: AtomicU64,
    lock: Mutex<()>,
    closed: Condvar,
}

pub(crate) struct Taken<T> {
    pub(crate) items: Vec<T>,
    pub(crate) waited: Duration,
    pub(crate) timed_out: bool,
}

pub(crate) struct Open<'a, T> {
    hoist: &'a Hoist<T>,
    side: usize,
    held: bool,
}

impl<T> Hoist<T> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: Mutex::new(Vec::new()),
            epoch: AtomicU64::new(0),
            open: [AtomicU64::new(0), AtomicU64::new(0)],
            waiting: AtomicU64::new(0),
            lock: Mutex::new(()),
            closed: Condvar::new(),
        }
    }

    pub(crate) fn open(&self) -> Open<'_, T> {
        self.open_on(true)
    }

    pub(crate) fn open_detached(&self) -> Open<'_, T> {
        self.open_on(false)
    }

    fn open_on(&self, held: bool) -> Open<'_, T> {
        loop {
            let epoch = self.epoch.load(SeqCst);
            let side = (epoch & 1) as usize;
            self.open[side].fetch_add(1, SeqCst);
            if self.epoch.load(SeqCst) == epoch {
                if held {
                    HELD.set(HELD.get() + 1);
                }
                return Open { hoist: self, side, held };
            }
            self.close(side);
        }
    }

    fn close(&self, side: usize) {
        if self.open[side].fetch_sub(1, SeqCst) == 1 && self.waiting.load(SeqCst) > 0 {
            let _lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.closed.notify_all();
        }
    }

    pub(crate) fn push(&self, item: T) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    }

    pub(crate) fn take(&self, limit: Duration) -> Taken<T> {
        let started = Instant::now();
        let mut timed_out = false;
        {
            let mut lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let side = (self.epoch.fetch_add(1, SeqCst) & 1) as usize;
            if HELD.get() == 0 {
                self.waiting.fetch_add(1, SeqCst);
                while self.open[side].load(SeqCst) > 0 {
                    let left = limit.saturating_sub(started.elapsed());
                    if left.is_zero() {
                        timed_out = true;
                        break;
                    }
                    lock = self
                        .closed
                        .wait_timeout(lock, left)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                self.waiting.fetch_sub(1, SeqCst);
            }
        }
        let waited = started.elapsed();
        let items = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|e| e.into_inner()));
        Taken { items, waited, timed_out }
    }
}

impl<T> Drop for Open<'_, T> {
    fn drop(&mut self) {
        if self.held {
            HELD.set(HELD.get().saturating_sub(1));
        }
        self.hoist.close(self.side);
    }
}

static HOISTED: Hoist<HoistedUpload> = Hoist::new();

/// Stats: pushed, claimed ahead, skipped already-claimed, waits, wait_us, longest_us, timeouts.
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn open() -> Open<'static, HoistedUpload> {
    HOISTED.open()
}

pub(crate) fn push(upload: HoistedUpload) {
    STATS[0].fetch_add(1, Relaxed);
    HOISTED.push(upload);
}

pub(crate) fn take() -> Vec<HoistedUpload> {
    let taken = HOISTED.take(wait_limit());
    let us = taken.waited.as_micros() as u64;
    if us > 0 {
        STATS[3].fetch_add(1, Relaxed);
        STATS[4].fetch_add(us, Relaxed);
        STATS[5].fetch_max(us, Relaxed);
    }
    STATS[6].fetch_add(u64::from(taken.timed_out), Relaxed);
    taken.items
}

pub(crate) fn note_claimed(ahead: usize, skipped: usize) {
    STATS[1].fetch_add(ahead as u64, Relaxed);
    STATS[2].fetch_add(skipped as u64, Relaxed);
}

pub(crate) fn line() {
    if !on() {
        return;
    }
    let [pushed, ahead, skipped, waits, wait_us, longest, timeouts] =
        STATS.each_ref().map(|s| s.swap(0, Ordering::Relaxed));
    if pushed > 0 || ahead > 0 || timeouts > 0 {
        tracing::info!(
            "thin upload order (VICTORY_THIN_UPLOAD_ORDER): {pushed} queued, {ahead} claimed ahead on submission prelude, \
             {skipped} skipped on origin list; waited {waits} times ({wait_us} us, max {longest} us, {timeouts} timeouts)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_drains_without_waiting() {
        let hoist = Hoist::<u32>::new();
        hoist.push(1);
        hoist.push(2);
        let taken = hoist.take(Duration::from_secs(5));
        assert_eq!(taken.items, vec![1, 2]);
        assert!(!taken.timed_out);
        assert!(hoist.take(Duration::ZERO).items.is_empty());
    }

    #[test]
    fn take_waits_for_open_pass() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let (tx, rx) = std::sync::mpsc::channel();
        let h2 = hoist.clone();
        let pass = std::thread::spawn(move || {
            let open = h2.open();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
            h2.push(7);
            drop(open);
        });
        rx.recv().unwrap();
        let taken = hoist.take(Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![7]);
        pass.join().unwrap();
    }

    #[test]
    fn take_times_out_cleanly() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let release = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let (h2, r2) = (hoist.clone(), release.clone());
        let pass = std::thread::spawn(move || {
            let open = h2.open();
            tx.send(()).unwrap();
            while !r2.load(SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
            h2.push(9);
            drop(open);
        });
        rx.recv().unwrap();
        let taken = hoist.take(Duration::from_millis(15));
        assert!(taken.timed_out);
        assert!(taken.items.is_empty());
        release.store(true, SeqCst);
        pass.join().unwrap();
        assert_eq!(hoist.take(Duration::from_secs(5)).items, vec![9]);
    }

    #[test]
    fn take_inside_pass_does_not_deadlock_itself() {
        let hoist = Hoist::<u32>::new();
        let _open = hoist.open();
        let taken = hoist.take(Duration::from_secs(5));
        assert!(!taken.timed_out);
    }

    #[test]
    fn detached_pass_is_waited_for_across_threads() {
        let hoist: &'static Hoist<u32> = Box::leak(Box::new(Hoist::new()));
        let open = hoist.open_detached();
        assert_eq!(HELD.get(), 0);
        assert!(hoist.take(Duration::from_millis(10)).timed_out);
        drop(open);
        let open = hoist.open_detached();
        let pass = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            hoist.push(3);
            drop(open);
        });
        let taken = hoist.take(Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![3]);
        pass.join().unwrap();
    }
}
