//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    /// How long draws have waited for this pipeline so far, counted once over
    /// threads that wait for it together (`VICTORY_PIPELINE_WAIT_ONCE`).
    waits: Mutex<Waited>,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

fn leave_out() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| {
        let mut out = Vec::new();
        for var in ["VICTORY_LEAVE_OUT", "VICTORY_SKIP_PIPELINES"] {
            if let Ok(raw) = std::env::var(var) {
                for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if !out.iter().any(|existing| existing == item) {
                        out.push(item.to_owned());
                    }
                }
            }
        }
        if !out.is_empty() {
            tracing::info!(hashes = ?out, "leaving out named shader pipelines (VICTORY_LEAVE_OUT)");
        }
        out
    })
}

/// The light in the water's volume, in tiles (`water_shading:CS_TransmissionVolumetrics_Tiled`
/// and `_Tiled_LocalLights`): fixed for 32-lane waves by `VICTORY_LOOPS_WAVE` +
/// `VICTORY_LDS_FIRST_INIT` (ported from VIctory-NVIDIA `64d4931b`), so they
/// now run by default unless `VICTORY_WATER_LIGHT=0`.
const WATER_LIGHT: [&str; 2] = ["5dc3b25986622949", "6f225b641c5b0708"];

fn water_light_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_WATER_LIGHT").is_some_and(|v| v == "0"))
        && victory_shader::emit::host_settings()[0] == 32
        && shaders.iter().any(|s| WATER_LIGHT.contains(&s.hash.as_str()))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if water_light_left_out(shaders) {
        return Some("the water's tiled light on a host of 32-lane waves, left out (VICTORY_WATER_LIGHT=0)");
    }
    if shaders.iter().any(|s| s.stage == "mesh")
        && std::env::var_os("VICTORY_SKIP_MESH").is_some_and(|v| v == "1")
    {
        return Some("mesh pipelines skipped by VICTORY_SKIP_MESH=1");
    }
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    let skip_rt = *SKIP_RT_RESOLVE.get_or_init(|| {
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
        if builder {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless VICTORY_RT_RESOLVE=1.
        std::env::var_os("VICTORY_RT_RESOLVE").is_none_or(|v| v == "0")
    });
    if skip_rt && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    // Screen probe ray activation runs even without the BVH builder (VIctory-NVIDIA
    // 64d4931b): leaving it out leaves probe memory stale (magenta/violet cast on
    // lit paper & eyes) with zero frame-rate gain. `VICTORY_ACTIVATE_RAYS=0` disables.
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate = *SKIP_ACTIVATE_RAYS
        .get_or_init(|| std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"));
    if skip_activate && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some("ray activation shader without BVH, left out");
    }
    // Opt-in only (`VICTORY_DEAD_RT=0` skips); matches VIctory-NVIDIA main where
    // fallback/trace passes run so probe & shadow state stay coherent.
    static SKIP_DEAD_RT: OnceLock<bool> = OnceLock::new();
    let skip_dead_rt = *SKIP_DEAD_RT.get_or_init(|| {
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
        !builder && std::env::var_os("VICTORY_DEAD_RT").is_some_and(|v| v == "0")
    });
    if skip_dead_rt
        && (named(shaders, b"CS_ScreenProbes_TraceRays_BVH_")
            || named(shaders, b"CS_ScreenProbes_TraceRays_RayBinning_BVH_")
            || named(shaders, b"CS_RaytraceShadows_")
            || named(shaders, b"CS_CollisionRaytraced"))
    {
        return Some("dead BVH ray-tracing pass skipped by VICTORY_DEAD_RT=0");
    }
    static SKIP_RT_TRACE: OnceLock<bool> = OnceLock::new();
    let skip_rt_trace = *SKIP_RT_TRACE.get_or_init(|| {
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
        !builder && std::env::var_os("VICTORY_SKIP_RT_TRACE").is_some_and(|v| v == "1")
    });
    if skip_rt_trace
        && (named(shaders, b"CS_RaytraceVBuffer_ShaderBinning")
            || named(shaders, b"CS_RaytraceVBuffer_RayBinning_ShaderBinning"))
    {
        return Some("VBuffer BVH trace pass skipped by VICTORY_SKIP_RT_TRACE=1");
    }
    None
}

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e"
                | "068c90badc86f1fd"
                | "e4a7e088c7780ce8"
                | "ebe4e53f031f5249"
                | "2cc4c197ee29e291"
                | "369cbe906ea72764"
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    })
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let scene_input = scene_input(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let left_out = left_out(&shaders);
        Pending {
            screen,
            scene_input,
            left_out,
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            waits: Mutex::new(Waited::new()),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let began = Instant::now();
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    }
}

/// Whether the frame's budget is shared across recording threads (`VICTORY_PIPELINE_WAIT_SHARED=0`
/// counts per thread). How they share it is controlled by [`deadline_on`].
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Whether the shared frame budget counts overlapping waits once in wall-clock time ([`Waited`])
/// instead of letting the first thread reserve the entire remainder and starve sibling threads
/// (fixing cold-start missing character heads/bodies). On by default; `VICTORY_PIPELINE_WAIT_DEADLINE=0`
/// restores reservation mode.
fn deadline_on() -> bool {
    crate::toggled!("VICTORY_PIPELINE_WAIT_DEADLINE")
}

/// Whether each pipeline has its own wall-clock wait budget across the run
/// (`VICTORY_PIPELINE_WAIT_ONCE=0`: wait every frame).
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sharing {
    Deadline,
    Reserved,
    PerThread,
}

fn sharing_from(shared: bool, deadline: bool) -> Sharing {
    match (shared, deadline) {
        (false, _) => Sharing::PerThread,
        (true, true) => Sharing::Deadline,
        (true, false) => Sharing::Reserved,
    }
}

/// Wall-clock union of overlapping waits, guarded against out-of-order timestamps.
struct Waited {
    spent: Duration,
    waiting: u32,
    since: Option<Instant>,
    last: Option<Instant>,
}

impl Waited {
    const fn new() -> Self {
        Self {
            spent: Duration::ZERO,
            waiting: 0,
            since: None,
            last: None,
        }
    }

    fn at(&self, now: Instant) -> Duration {
        self.spent
            + self
                .since
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
    }

    fn seen(&mut self, now: Instant) -> Instant {
        let now = self.last.map_or(now, |last| last.max(now));
        self.last = Some(now);
        now
    }

    fn begin(&mut self, now: Instant) {
        let now = self.seen(now);
        if self.waiting == 0 {
            self.since = Some(now);
        }
        self.waiting += 1;
    }

    fn end(&mut self, now: Instant) {
        debug_assert!(self.waiting > 0, "a wait ended that had not begun");
        let now = self.seen(now);
        self.waiting = self.waiting.saturating_sub(1);
        if self.waiting == 0
            && let Some(since) = self.since.take()
        {
            self.spent += now.saturating_duration_since(since);
        }
    }
}

struct FrameWait {
    frame: u64,
    spent: Duration,
    waited: Waited,
}

impl FrameWait {
    const fn new(frame: u64) -> Self {
        Self {
            frame,
            spent: Duration::ZERO,
            waited: Waited::new(),
        }
    }

    fn take(
        &mut self,
        frame: u64,
        now: Instant,
        budget: Duration,
        own: Duration,
        sharing: Sharing,
    ) -> (Duration, u64) {
        if frame > self.frame {
            *self = Self::new(frame);
        }
        let left = match sharing {
            Sharing::Deadline => budget.saturating_sub(self.waited.at(now)),
            _ if frame < self.frame => return (Duration::ZERO, frame),
            _ => budget.saturating_sub(self.spent),
        }
        .min(own);
        match sharing {
            Sharing::Deadline if !left.is_zero() => self.waited.begin(now),
            Sharing::Reserved => self.spent += left,
            _ => {}
        }
        (left, self.frame)
    }

    fn give_back(
        &mut self,
        joined: u64,
        now: Instant,
        left: Duration,
        waited: Duration,
        sharing: Sharing,
    ) {
        if self.frame != joined {
            return;
        }
        match sharing {
            Sharing::Deadline => self.waited.end(now),
            Sharing::Reserved => {
                self.spent = self.spent.saturating_sub(left.saturating_sub(waited));
            }
            Sharing::PerThread => self.spent += waited,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    World = 0,
    Screen = 1,
}

fn class_of(p: &Pending, screens_first: bool) -> Class {
    if p.screen && screens_first {
        Class::Screen
    } else {
        Class::World
    }
}

trait Waiting {
    fn now(&self) -> Instant;
    fn until_made(&self, left: Duration) -> Duration;
}

struct Real<'a> {
    p: &'a Pending,
}

impl Waiting for Real<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn until_made(&self, left: Duration) -> Duration {
        let started = Instant::now();
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.p.made.get().is_none() {
            let rest = left.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
        }
        drop(held);
        started.elapsed()
    }
}

fn billed(p: &Pending, now: Instant) -> Duration {
    p.waits.lock().unwrap_or_else(|e| e.into_inner()).at(now)
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    static WAITS: [Mutex<FrameWait>; 2] = [const { Mutex::new(FrameWait::new(0)) }; 2];
    static TOLD: AtomicBool = AtomicBool::new(false);
    let class = class_of(p, screens_first());
    let budget = match class {
        Class::Screen => screen_budget(),
        Class::World => wait_budget(),
    };
    let sharing = sharing_from(shared_budget(), deadline_on());
    if !TOLD.load(Ordering::Relaxed) && !TOLD.swap(true, Ordering::Relaxed) {
        tracing::info!(
            ?sharing,
            ms = wait_budget().as_millis() as u64,
            screen_ms = screen_budget().as_millis() as u64,
            once = wait_once(),
            "host pipeline wait sharing policy (VICTORY_PIPELINE_WAIT_DEADLINE)"
        );
    }
    wait_with(
        p,
        frame,
        &WAITS[class as usize],
        budget,
        sharing,
        class == Class::Screen,
        &Real { p },
    );
}

fn wait_with(
    p: &Pending,
    frame: u64,
    waits: &Mutex<FrameWait>,
    budget: Duration,
    sharing: Sharing,
    screen: bool,
    how: &impl Waiting,
) {
    if budget.is_zero() {
        return;
    }
    let once = !screen && wait_once();
    let own = if once {
        budget.saturating_sub(billed(p, how.now()))
    } else {
        Duration::MAX
    };
    if own.is_zero() {
        return;
    }
    // Time each begin/end under its counter lock so timestamps are monotonic.
    let (left, joined) = {
        let mut frame_waits = waits.lock().unwrap_or_else(|e| e.into_inner());
        frame_waits.take(frame, how.now(), budget, own, sharing)
    };
    if left.is_zero() {
        return;
    }
    if once {
        let mut charged = p.waits.lock().unwrap_or_else(|e| e.into_inner());
        charged.begin(how.now());
    }
    let took = how.until_made(left);
    let waited = took.min(left);
    let past = once && {
        let mut charged = p.waits.lock().unwrap_or_else(|e| e.into_inner());
        let before = charged.spent;
        charged.end(how.now());
        before < budget && charged.spent >= budget
    };
    {
        let mut frame_waits = waits.lock().unwrap_or_else(|e| e.into_inner());
        frame_waits.give_back(joined, how.now(), left, waited, sharing);
    }
    if past && p.made.get().is_none() {
        tracing::info!(
            shaders = ?p.shaders,
            ms = budget.as_millis() as u64,
            "a pipeline not made within its wait: its draws are dropped until it is (VICTORY_PIPELINE_WAIT_ONCE=0: waited for every frame)"
        );
    }
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, took.as_micros() as u64);
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get())) / 4).max(1)
        }
    })
}

/// `VICTORY_SCREEN_EARLY=0` disables (ported from Darner PR #193): screen passes
/// enter the screen queue at creation rather than waiting behind slow-list builds.
fn screen_early() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCREEN_EARLY").is_none_or(|v| v != "0"))
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        // Ported from Darner PR #193 (`VICTORY_SCREEN_EARLY`, on by default):
        // screen passes queue directly onto the screen list at creation instead
        // of waiting behind thousands of early/slow background shader compiles.
        if (priority == REQUESTED || screen_early()) && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = std::iter::from_fn(|| self.screen.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) < MAKING);
        if p.is_none() && !screens_only {
            p = self.requested.pop_front().or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(screens_only, slow_limit()) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false)
}

fn worker_count_for(asked: Option<usize>, processors: usize, limited_ram: bool) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count_for(
            std::env::var("VICTORY_PIPELINE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
            crate::residency::limited_host_ram(),
        );
        tracing::info!(workers, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        for i in 0..workers + screens {
            let screens_only = i >= workers;
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .stack_size(victory_shader::emit::PIPELINE_STACK)
                .spawn(move || {
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
                    let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                        let _ = SetThreadPriority(GetCurrentThread(), priority);
                    }
                    loop {
                        let p = next(screens_only);
                        p.make();
                        if p.was_slow.load(Ordering::Relaxed) {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            queue.slow_now -= 1;
                            AVAILABLE.notify_all();
                        }
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save(false);
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
        assert_eq!(worker_count_for(None, 8, true), 6);
        assert_eq!(worker_count_for(None, 16, true), 8);
        assert_eq!(worker_count_for(None, 24, true), 8);
        assert_eq!(worker_count_for(Some(12), 8, true), 12);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    #[test]
    fn dead_bvh_passes_run_by_default_and_sky_passes_stay_active() {
        let cs = |name: &[u8]| vec![super::super::shader("compute", name)];
        // RaytracingResolve is still skipped without BVH, while probe activation
        // and fallback/sky passes remain active (matching VIctory-NVIDIA 64d4931b).
        assert!(left_out(&cs(b"..CS_RaytracingResolve_1234abcd..")).is_some());
        assert!(left_out(&cs(b"..CS_ScreenProbes_ActivateRays_1234abcd..")).is_none());
        assert!(left_out(&cs(b"..CS_SkyMain_1d0e398e..")).is_none());
        assert!(left_out(&cs(b"..CS_SkyAtmosphereLUT_a9bc6254..")).is_none());
        assert!(left_out(&cs(b"..CS_ScreenProbe_RayMiss_80a88544..")).is_none());
        assert!(left_out(&cs(b"..CS_ScreenProbes_TraceRays_Fallback_edd71083..")).is_none());
        assert!(left_out(&cs(b"..CS_ScreenProbes_TraceRays_Voxels_edd71083..")).is_none());
        assert!(left_out(&cs(b"..CS_DeferredFallbacksAlpha_SkyProbe_99ec4412..")).is_none());
        assert!(left_out(&cs(b"..CS_TraceShadowRays_ScreenSpaceOnlyFullRes..")).is_none());
    }

    #[test]
    fn slow_non_screen_pipeline_does_not_repeat_frame_waits() {
        let p = Pending::new(Vec::new(), None);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);
        let waits = Mutex::new(FrameWait::new(0));
        wait_with(
            &p,
            1000,
            &waits,
            Duration::from_millis(10),
            Sharing::Deadline,
            false,
            &Real { p: &p },
        );
        assert!(billed(&p, Instant::now()) >= Duration::from_millis(10));
        let started = Instant::now();
        wait_with(
            &p,
            1001,
            &waits,
            Duration::from_millis(10),
            Sharing::Deadline,
            false,
            &Real { p: &p },
        );
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "repeated wait stalled for {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn threads_of_a_frame_share_deadline_and_monotonic_timestamps() {
        let ms = Duration::from_millis;
        let (budget, t0) = (ms(500), Instant::now());
        let at = |n| t0 + ms(n);
        let mut fw = FrameWait::new(0);
        assert_eq!(fw.take(42, at(0), budget, budget, Sharing::Deadline), (budget, 42));
        assert_eq!(fw.take(42, at(100), budget, budget, Sharing::Deadline), (ms(400), 42));
        assert_eq!(fw.take(41, at(150), budget, budget, Sharing::Deadline), (ms(350), 42));
        // Out-of-order end timestamps never roll back counted wall-clock time.
        let mut w = Waited::new();
        w.begin(at(0));
        w.begin(at(10));
        w.end(at(85));
        w.end(at(20));
        assert_eq!((w.at(at(86)), w.waiting), (ms(85), 0));
    }
}
