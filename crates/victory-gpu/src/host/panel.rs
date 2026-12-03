//! Darner-style on-screen Stats Panel in every build including Release
//! (`VICTORY_PANEL=1`; toggled anytime with `F3` via a dedicated 10 ms key
//! watcher thread).
//!
//! Ported from `tyr0nsur/Darner` (`host/panel.rs`):
//! - Anti-aliased GDI Consolas text (`font.rs`) with drop shadows, pink-to-cyan
//!   top gradient bar, dark translucent background (`VICTORY_PANEL_SEE=50`) with
//!   solid crisp text (`overlay.rs`, including PR #304 clamped pixel reads), and
//!   configurable top-right / top-left placement (`VICTORY_PANEL_RIGHT=1`).
//! - Live rendered & shown FPS (2x / 3x Frame Generation), scene vs output
//!   resolution, active upscaler (`HLX FSR 4`), GPU busy/wait/draws/dropped,
//!   Game RAM (commit + working set), VRAM & Shared GPU memory, CPU Game/PC %,
//!   Free RAM & Commit Left, Shader compiler status, live PC specs (`specs.rs`),
//!   4 two-minute scrolling graphs (`FPS/60`, `CPU`, `RAM/PC`, `VRAM`), and
//!   `SUBMIT` / `VRAM` stacked breakdown bars.
//! - Exposes [`PanelStamp`] so our 3x Multi-Frame Generation async pacer can
//!   composite the crisp Stats Panel over every generated and real frame.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{
    Canvas, Face, Rgb, border, bpp, layout_scale, s, shadow, text_px, theme, ui_scale,
};
use super::{Host, HostList, transition};

const EVERY: Duration = Duration::from_millis(500);
const COLUMNS: u32 = 40;
const STATS_WIDTH: u32 = 304;
const GRAPHS: usize = 4;
const HISTORY: usize = 240;
const GRAPH_NAMES: [&str; GRAPHS] = ["FPS/60", "CPU", "RAM/PC", "VRAM"];
const GRAPH_COLOURS: [Rgb; GRAPHS] = [theme::CYAN, theme::PINK, theme::AMBER, theme::MINT];
const UPLOADS: usize = 4;
const TARGET_US: u64 = 33_333;
const OVER_BG: Rgb = (64, 22, 40);
const DRIVER_COLOUR: Rgb = (125, 118, 145);

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PANEL").is_ok_and(|v| v.trim() == "1")
    })
}

fn panel_right() -> bool {
    static RIGHT: OnceLock<bool> = OnceLock::new();
    *RIGHT.get_or_init(|| {
        std::env::var("VICTORY_PANEL_RIGHT").map_or(true, |v| v.trim() != "0")
    })
}

pub(super) fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

fn f3_pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: plain Win32 async key query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0u32;
    // SAFETY: plain foreground window query.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// Polls F3 every 10 ms on a tiny background thread so short keypresses never
/// fall between frames when frame time is 30–80 ms.
fn watch_f3() {
    static WATCH: Once = Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-panel-keys".into())
            .spawn(|| loop {
                std::thread::sleep(Duration::from_millis(10));
                if f3_pressed() {
                    shown().fetch_xor(true, Ordering::Relaxed);
                }
            });
    });
}

#[derive(Clone, Debug, PartialEq)]
struct Piece {
    name: &'static str,
    amount: u64,
    color: Rgb,
}

#[derive(Clone, Debug, PartialEq)]
enum StatRow {
    Metric {
        label: String,
        value: String,
        color: Rgb,
        bold: bool,
        small: bool,
    },
    Line(String),
    Divider,
    Bar {
        name: &'static str,
        pieces: Vec<Piece>,
        whole: u64,
        mark: u64,
        over: bool,
    },
}

#[derive(Clone, Copy, Default)]
struct Counters {
    card_idle_us: u64,
    card_wait_us: u64,
    prep_us: u64,
    copy_us: u64,
    tex_us: u64,
    copy_back_us: u64,
    draws: u64,
    dropped: u64,
    card_us: u64,
    heaps_us: u64,
    watch_us: u64,
    hoist_us: u64,
}

impl Counters {
    fn now() -> Self {
        Counters {
            card_idle_us: super::CARD_CLOCK_US[0].load(Ordering::Relaxed),
            card_wait_us: super::CARD_CLOCK_US[2].load(Ordering::Relaxed),
            prep_us: super::SUBMISSION_US[0].load(Ordering::Relaxed),
            copy_us: super::PREPARING[0].load(Ordering::Relaxed),
            tex_us: super::PREPARING[2].load(Ordering::Relaxed),
            copy_back_us: super::COPY_BACK[0].load(Ordering::Relaxed),
            draws: crate::draw::drawn(),
            dropped: crate::draw::dropped_now(),
            card_us: super::PREP_BREAKDOWN[0].load(Ordering::Relaxed),
            heaps_us: super::PREP_BREAKDOWN[1].load(Ordering::Relaxed),
            watch_us: super::PREP_BREAKDOWN[2].load(Ordering::Relaxed),
            hoist_us: super::PREP_BREAKDOWN[3].load(Ordering::Relaxed),
        }
    }

    fn delta(self, before: Self, frames: f64) -> [f64; 12] {
        let diff = |a: u64, b: u64| if a >= b { a - b } else { a } as f64 / frames;
        [
            diff(self.card_idle_us, before.card_idle_us),
            diff(self.card_wait_us, before.card_wait_us),
            diff(self.prep_us, before.prep_us),
            diff(self.copy_us, before.copy_us),
            diff(self.tex_us, before.tex_us),
            diff(self.copy_back_us, before.copy_back_us),
            diff(self.draws, before.draws),
            diff(self.dropped, before.dropped),
            diff(self.card_us, before.card_us),
            diff(self.heaps_us, before.heaps_us),
            diff(self.watch_us, before.watch_us),
            diff(self.hoist_us, before.hoist_us),
        ]
    }
}

/// System physical RAM free, total, and remaining system commit charge (bytes).
pub(super) fn pc_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: zero-initialized structure with cbSize filled.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: valid sized MEMORYSTATUSEX pointer.
    if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
        (m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile)
    } else {
        (0, 0, 0)
    }
}

/// Current process working set and private commit (bytes).
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: zero-initialized struct passed to K32GetProcessMemoryInfo.
    let mut info: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    info.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: current process pseudo-handle and sized output struct.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut info).cast(), info.cb) } != 0
    {
        (info.WorkingSetSize as u64, info.PrivateUsage as u64)
    } else {
        (0, 0)
    }
}

/// `(process_cpu_100ns, system_idle_100ns, system_total_100ns)`.
fn cpu_times() -> (u64, u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessTimes, GetSystemTimes,
    };
    let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    let (mut c, mut e, mut pk, mut pu) =
        (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    let (mut si, mut sk, mut su) = (FILETIME::default(), FILETIME::default(), FILETIME::default());
    // SAFETY: valid out pointers to FILETIME structs.
    unsafe {
        let _ = GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut pk, &mut pu);
        let _ = GetSystemTimes(&mut si, &mut sk, &mut su);
    }
    (ft(pk) + ft(pu), ft(si), ft(sk) + ft(su))
}

fn cpu_percent(before: (u64, u64, u64), after: (u64, u64, u64), secs: f64, cores: f64) -> (f64, f64) {
    if secs <= 0.0 || cores <= 0.0 {
        return (0.0, 0.0);
    }
    let proc_d = after.0.saturating_sub(before.0) as f64;
    let game = (proc_d / (secs * 1e7 * cores) * 100.0).clamp(0.0, 100.0);
    let sys_total = after.2.saturating_sub(before.2) as f64;
    let sys_idle = after.1.saturating_sub(before.1) as f64;
    let pc = if sys_total > 0.0 {
        ((sys_total - sys_idle).max(0.0) / sys_total * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    (game, pc)
}

#[derive(Clone, Copy)]
struct Pc {
    cpu_game: f64,
    cpu_pc: f64,
    free: u64,
    total: u64,
    commit_left: u64,
}

struct Numbers {
    ms: f64,
    worst: f64,
    delta: [f64; 12],
    pc: Pc,
    ws: u64,
    private: u64,
    budget: u64,
    used: u64,
    shared_budget: u64,
    shared: u64,
    console: &'static str,
    scene: Option<[u32; 2]>,
    output: [u32; 2],
    upscaler: Option<String>,
    fg_mult: Option<u32>,
    fg_name: &'static str,
    rays: (&'static str, bool),
    making: u64,
    specs: Vec<String>,
    submit_pieces: Vec<Piece>,
    vram_pieces: Vec<Piece>,
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn build_rows(n: &Numbers) -> Vec<StatRow> {
    let mut out = Vec::with_capacity(28);
    let fps = 1e3 / n.ms.max(0.001);
    let metric = |label: &str, value: String, color: Rgb, bold: bool, small: bool| StatRow::Metric {
        label: label.to_owned(),
        value,
        color,
        bold,
        small,
    };

    // FPS block
    let fps_col = if fps >= 30.0 {
        theme::MINT
    } else if fps >= 18.0 {
        theme::CYAN
    } else {
        theme::AMBER
    };
    out.push(metric("FPS", format!("{fps:.1}"), fps_col, true, false));
    out.push(metric("FRAME", format!("{:.1} MS", n.ms), theme::TEXT, false, false));
    out.push(metric(
        "LONGEST",
        format!("{:.1} MS", n.worst),
        if n.worst >= 100.0 { theme::CORAL } else if n.worst >= 50.0 { theme::AMBER } else { theme::TEXT },
        false,
        false,
    ));
    out.push(StatRow::Divider);

    // Picture / Upscaler / FrameGen block
    out.push(metric("CONSOLE", n.console.to_owned(), theme::TEXT, false, false));
    if let Some([sw, sh]) = n.scene {
        out.push(metric("SCENE", format!("{sw}X{sh}"), theme::CYAN, false, false));
    }
    out.push(metric(
        "OUTPUT",
        format!("{}X{}", n.output[0], n.output[1]),
        theme::TEXT,
        false,
        false,
    ));
    let up_text = n
        .upscaler
        .as_deref()
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_else(|| "CONSOLE FSR".to_owned());
    out.push(metric(
        "UPSCALER",
        up_text,
        if n.upscaler.is_some() { theme::CYAN } else { theme::MUTED },
        false,
        false,
    ));
    match n.fg_mult {
        Some(m) if m >= 2 => {
            let shown_fps = fps * f64::from(m);
            out.push(metric(
                &format!("{} {m}X", n.fg_name),
                format!("SHOWN {shown_fps:.1} FPS"),
                theme::MINT,
                true,
                false,
            ));
        }
        _ => {
            out.push(metric("FRAME GEN", "OFF".to_owned(), theme::MUTED, false, false));
        }
    }
    out.push(metric(
        "RAY TRACING",
        n.rays.0.to_owned(),
        if n.rays.1 { theme::CYAN } else { theme::MUTED },
        false,
        false,
    ));
    out.push(StatRow::Divider);

    // GPU / Draws block
    let gpu_idle_ms = (n.delta[0] / 1e3).min(n.ms);
    let gpu_busy_ms = (n.ms - gpu_idle_ms).max(0.0);
    let gpu_pct = (gpu_busy_ms / n.ms.max(0.001) * 100.0).clamp(0.0, 100.0);
    out.push(metric(
        "GPU BUSY",
        format!("{gpu_busy_ms:.1} MS ({gpu_pct:.0}%)"),
        if gpu_pct >= 92.0 { theme::CYAN } else { theme::TEXT },
        false,
        false,
    ));
    out.push(metric(
        "WAITS FOR GPU",
        format!("{:.1} MS", n.delta[1] / 1e3),
        theme::TEXT,
        false,
        false,
    ));
    out.push(metric("DRAWS", format!("{:.0}", n.delta[6]), theme::TEXT, false, false));
    out.push(metric(
        "DROPPED",
        format!("{:.0}", n.delta[7]),
        if n.delta[7] >= 1.0 { theme::CORAL } else { theme::MINT },
        false,
        false,
    ));
    out.push(StatRow::Divider);

    // Memory block
    let ram_col = if n.pc.free < (1u64 << 30) {
        theme::CORAL
    } else if n.pc.free < (2u64 << 30) {
        theme::AMBER
    } else {
        theme::TEXT
    };
    out.push(metric(
        "GAME RAM",
        format!("{:.1} GB (WS {:.1})", gb(n.private), gb(n.ws)),
        ram_col,
        false,
        false,
    ));
    let vram_col = if n.budget > 0 && n.used as f64 >= n.budget as f64 * 0.95 {
        theme::CORAL
    } else if n.budget > 0 && n.used as f64 >= n.budget as f64 * 0.85 {
        theme::AMBER
    } else {
        theme::TEXT
    };
    out.push(metric(
        "VRAM",
        format!("{:.1}/{:.1} GB", gb(n.used), gb(n.budget)),
        vram_col,
        false,
        false,
    ));
    let shared_col = if n.shared_budget > 0 && n.shared as f64 >= n.shared_budget as f64 * 0.65 {
        theme::CORAL
    } else if n.shared > (1536u64 << 20) {
        theme::AMBER
    } else {
        theme::TEXT
    };
    out.push(metric(
        "SHARED",
        format!("{:.1}/{:.1} GB", gb(n.shared), gb(n.shared_budget)),
        shared_col,
        false,
        false,
    ));
    out.push(StatRow::Divider);

    // CPU & Shaders block
    out.push(metric("CPU GAME", format!("{:.0}%", n.pc.cpu_game), theme::TEXT, false, false));
    out.push(metric("CPU PC", format!("{:.0}%", n.pc.cpu_pc), theme::TEXT, false, false));
    out.push(metric(
        "FREE RAM",
        format!("{:.1} GB", gb(n.pc.free)),
        ram_col,
        false,
        false,
    ));
    out.push(metric(
        "COMMIT LEFT",
        format!("{:.1} GB", gb(n.pc.commit_left)),
        if n.pc.commit_left < (2u64 << 30) { theme::CORAL } else { theme::TEXT },
        false,
        false,
    ));
    out.push(metric(
        "SHADERS",
        if n.making > 0 {
            format!("{} COMPILING", n.making)
        } else {
            "READY".to_owned()
        },
        if n.making > 0 { theme::AMBER } else { theme::MINT },
        false,
        false,
    ));

    if !n.specs.is_empty() {
        out.push(StatRow::Divider);
        for line in &n.specs {
            out.push(StatRow::Line(line.clone()));
        }
    }
    out
}

fn build_below(n: &Numbers) -> Vec<StatRow> {
    let mut out = Vec::with_capacity(2);
    if !n.submit_pieces.is_empty() {
        out.push(StatRow::Bar {
            name: "SUBMIT",
            pieces: n.submit_pieces.clone(),
            whole: TARGET_US * 3 / 2,
            mark: TARGET_US,
            over: true,
        });
    }
    if !n.vram_pieces.is_empty() && n.budget > 0 {
        let sum: u64 = n.vram_pieces.iter().map(|p| p.amount).sum();
        let whole = sum.max(n.budget).max(n.used);
        out.push(StatRow::Bar {
            name: "VRAM",
            pieces: n.vram_pieces.clone(),
            whole,
            mark: n.budget,
            over: false,
        });
    }
    out
}

fn submit_breakdown(delta: &[f64; 12], ms: f64) -> Vec<Piece> {
    let copy_us = delta[3].max(0.0).round() as u64;
    let tex_us = delta[4].max(0.0).round() as u64;
    let back_us = delta[5].max(0.0).round() as u64;
    let card_us = delta[8].max(0.0).round() as u64;
    let heaps_us = delta[9].max(0.0).round() as u64;
    let watch_us = delta[10].max(0.0).round() as u64;
    let hoist_us = delta[11].max(0.0).round() as u64;
    let prep_total = delta[2].max(0.0).round() as u64;
    let prep_other = prep_total.saturating_sub(copy_us + tex_us + card_us + heaps_us + watch_us + hoist_us);
    let gpu_wait_us = delta[1].max(0.0).round() as u64;
    let total_us = (ms * 1e3).max(0.0).round() as u64;
    let inside = copy_us + tex_us + card_us + heaps_us + watch_us + hoist_us + prep_other + back_us + gpu_wait_us;
    let outside = total_us.saturating_sub(inside);

    let mut all = vec![
        Piece { name: "CPY", amount: copy_us, color: theme::PINK },
        Piece { name: "TEX", amount: tex_us, color: theme::CYAN },
        Piece { name: "CRD", amount: card_us, color: theme::CORAL },
        Piece { name: "HPS", amount: heaps_us, color: (110, 190, 255) },
        Piece { name: "WCH", amount: watch_us, color: (245, 220, 100) },
        Piece { name: "HST", amount: hoist_us, color: (255, 165, 90) },
        Piece { name: "PRP", amount: prep_other, color: theme::AMBER },
        Piece { name: "BCK", amount: back_us, color: theme::MINT },
        Piece { name: "GPU", amount: gpu_wait_us, color: (170, 155, 255) },
        Piece { name: "OUT", amount: outside, color: DRIVER_COLOUR },
    ];
    all.retain(|p| p.amount >= 300);
    all.sort_by(|a, b| b.amount.cmp(&a.amount));
    all
}

fn vram_breakdown(used: u64) -> Vec<Piece> {
    if used == 0 {
        return Vec::new();
    }
    let card_bufs = crate::shadow::card_stats()[8];
    let tex_free = crate::pool::texture_room();
    let tex_est = crate::draw::HEAP_TEXTURE_BYTES
        .load(Ordering::Relaxed)
        .min(used.saturating_sub(card_bufs));
    let other = used.saturating_sub(card_bufs + tex_est + tex_free);
    let mut all = vec![
        Piece { name: "TEX", amount: tex_est, color: theme::CYAN },
        Piece { name: "BUF", amount: card_bufs, color: theme::AMBER },
        Piece { name: "RT/DRV", amount: other, color: theme::PINK },
        Piece { name: "FREE", amount: tex_free, color: DRIVER_COLOUR },
    ];
    all.retain(|p| p.amount >= (64 << 20));
    all.sort_by(|a, b| b.amount.cmp(&a.amount));
    all
}

fn spans(pieces: &[Piece], whole: u64, x0: u32, x1: u32) -> Vec<(u32, u32)> {
    let across = u64::from(x1.saturating_sub(x0));
    let whole = whole.max(1);
    let mut at = x0;
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let wide = ((piece.amount * across + whole / 2) / whole).max(1) as u32;
        let end = (at + wide).min(x1);
        if at >= end {
            break;
        }
        out.push((at, end));
        at = end;
    }
    out
}

#[derive(Clone, Copy)]
struct StatsMeasures {
    width: u32,
    pad: u32,
    top: u32,
    bottom: u32,
    face: u32,
    step: u32,
    small_face: u32,
    small_step: u32,
    divider: u32,
    divider_at: u32,
    graph: u32,
    graph_gap: u32,
}

fn bar_h(pct: u32) -> u32 {
    s(3, layout_scale(pct))
}

fn stats_measures(pct: u32) -> StatsMeasures {
    let lp = layout_scale(pct);
    StatsMeasures {
        width: s(STATS_WIDTH, lp),
        pad: s(10, lp),
        top: bar_h(pct) + s(7, lp),
        bottom: s(7, lp),
        face: text_px(12, pct),
        step: s(15, lp),
        small_face: text_px(10, pct),
        small_step: s(13, lp),
        divider: s(7, lp),
        divider_at: s(2, lp),
        graph: s(14, lp),
        graph_gap: s(4, lp),
    }
}

fn box_size(pct: u32) -> (u32, u32) {
    let m = stats_measures(pct);
    // Max possible height: 24 metric/spec rows + 6 dividers + 4 graphs + 2 bars.
    let h = m.top
        + 21 * m.step
        + 4 * m.small_step
        + 6 * m.divider
        + (GRAPHS as u32 + 2) * (m.graph + m.graph_gap)
        + m.bottom
        + s(16, layout_scale(pct));
    (m.width, h)
}

struct StatsPlaces {
    rows: Vec<u32>,
    graphs: Vec<u32>,
    below: Vec<u32>,
    height: u32,
}

fn row_step(m: &StatsMeasures, row: &StatRow) -> u32 {
    match row {
        StatRow::Metric { small: false, .. } => m.step,
        StatRow::Metric { small: true, .. } | StatRow::Line(_) => m.small_step,
        StatRow::Divider => m.divider,
        StatRow::Bar { .. } => m.graph + m.graph_gap,
    }
}

fn stats_places(rows: &[StatRow], graphs: bool, below: &[StatRow], pct: u32) -> StatsPlaces {
    let m = stats_measures(pct);
    let mut y = m.top;
    let mut tops = Vec::with_capacity(rows.len());
    for row in rows {
        tops.push(y);
        y += row_step(&m, row);
    }
    if (graphs || !below.is_empty()) && !rows.is_empty() {
        y += m.divider;
    }
    let mut graph_tops = Vec::new();
    if graphs {
        for _ in 0..GRAPHS {
            graph_tops.push(y);
            y += m.graph + m.graph_gap;
        }
        y -= m.graph_gap;
        if !below.is_empty() {
            y += m.graph_gap;
        }
    }
    let mut below_tops = Vec::with_capacity(below.len());
    for row in below {
        below_tops.push(y);
        y += row_step(&m, row);
    }
    StatsPlaces {
        rows: tops,
        graphs: graph_tops,
        below: below_tops,
        height: y + m.bottom,
    }
}

fn draw_row(c: &mut Canvas, row: &StatRow, y: u32, w: u32, pct: u32) {
    let m = stats_measures(pct);
    let line = border(pct);
    let shade = shadow(pct);
    let (left, right) = (m.pad as i32, (w - m.pad) as i32);
    match row {
        StatRow::Metric { label, value, color, bold, small } => {
            let px = if *small { m.small_face } else { m.face };
            let name = if *small { theme::MUTED } else { theme::LABEL };
            c.text(left, y as i32, label, Face::mono(px, false), name, shade);
            let room = right
                - left
                - c.text_width(label, Face::mono(px, false))
                - c.text_width(" ", Face::mono(px, false));
            let value = c.fitted(value, Face::mono(px, *bold), room.max(0));
            c.text_right(right, y as i32, value, Face::mono(px, *bold), *color, shade);
        }
        StatRow::Line(text) => {
            let face = Face::mono(m.small_face, false);
            let text = c.fitted(text, face, right - left);
            c.text(left, y as i32, text, face, theme::MUTED, shade);
        }
        StatRow::Divider => {
            c.fill_rect(m.pad, y + m.divider_at, w - m.pad, y + m.divider_at + line, theme::DIVIDER);
        }
        StatRow::Bar { name, pieces, whole, mark, over } => {
            let (x0, x1) = (m.pad, w - m.pad);
            let whole = (*whole).max(1);
            let at_mark = x0 + (mark.min(&whole) * u64::from(x1 - x0) / whole) as u32;
            c.fill_rect(x0, y, x1, y + m.graph, theme::GRAPH_BG);
            if *over {
                c.fill_rect(at_mark, y, x1, y + m.graph, OVER_BG);
            }
            let face = Face::mono(text_px(9, pct), true);
            for (piece, &(at, end)) in pieces.iter().zip(&spans(pieces, whole, x0, x1)) {
                let r = if end - at > 2 { end - line.max(1) } else { end };
                c.fill_rect(at, y, r, y + m.graph, piece.color);
                if c.text_width(piece.name, face) + 2 <= (r - at) as i32 {
                    c.text(at as i32 + 2, y as i32, piece.name, face, theme::BG, 0);
                }
            }
            if *mark > 0 && (*over || *mark < whole) {
                c.fill_rect(at_mark, y, (at_mark + line).min(x1), y + m.graph, theme::TEXT);
            }
            let cut = pieces.iter().map(|p| p.amount).sum::<u64>() > whole;
            let patch = c.text_width(name, face).max(0) as u32 + 2 * line + 2;
            c.fill_rect(
                x1.saturating_sub(patch).max(x0),
                y,
                x1,
                y + (face.px + 2 * line).min(m.graph),
                theme::GRAPH_BG,
            );
            c.text_right(
                x1 as i32 - 2,
                y as i32,
                name,
                face,
                if cut { theme::CORAL } else { theme::TEXT },
                0,
            );
        }
    }
}

fn render_stats(
    rows: &[StatRow],
    graphs: Option<&[Vec<f32>]>,
    below: &[StatRow],
    pct: u32,
) -> Option<(Canvas, u32)> {
    let (w, most) = box_size(pct);
    let mut c = Canvas::new(w, most)?;
    let m = stats_measures(pct);
    let places = stats_places(rows, graphs.is_some(), below, pct);
    let height = places.height.min(most);
    let line = border(pct);

    c.clear(theme::BG);
    c.stroke_border(line, height, theme::BORDER);
    c.top_gradient_bar(w, bar_h(pct), theme::PINK, theme::CYAN);

    for (row, &y) in rows.iter().zip(&places.rows) {
        draw_row(&mut c, row, y, w, pct);
    }
    if let (Some(&first), false) = (places.graphs.first().or(places.below.first()), rows.is_empty()) {
        let at = first - m.divider + m.divider_at;
        c.fill_rect(m.pad, at, w - m.pad, at + line, theme::DIVIDER);
    }
    if let Some(history) = graphs {
        let (x0, x1) = (m.pad, w - m.pad);
        let across = x1 - x0;
        for (i, &top) in places.graphs.iter().enumerate() {
            c.fill_rect(x0, top, x1, top + m.graph, theme::GRAPH_BG);
            let samples = history.get(i).map_or(&[][..], Vec::as_slice);
            for dx in 0..across {
                let back = ((across - 1 - dx) as usize * HISTORY) / across as usize;
                let Some(&value) = samples.len().checked_sub(1 + back).and_then(|k| samples.get(k))
                else {
                    continue;
                };
                let high = (value.clamp(0.0, 1.0) * m.graph as f32).round() as u32;
                c.fill_rect(x0 + dx, top + m.graph - high, x0 + dx + 1, top + m.graph, GRAPH_COLOURS[i]);
            }
            let face = Face::mono(text_px(9, pct), true);
            let patch = c.text_width(GRAPH_NAMES[i], face).max(0) as u32 + 2 * line + 2;
            c.fill_rect(
                x0,
                top,
                (x0 + patch).min(x1),
                top + (face.px + 2 * line).min(m.graph),
                theme::GRAPH_BG,
            );
            c.text(x0 as i32 + 2, top as i32, GRAPH_NAMES[i], face, theme::TEXT, 0);
        }
    }
    for (row, &y) in below.iter().zip(&places.below) {
        draw_row(&mut c, row, y, w, pct);
    }
    Some((c, height))
}

fn corner(pct: u32, (w, h): (u32, u32), (width, height): (u32, u32), right: bool) -> (u32, u32) {
    let margin = s(10, layout_scale(pct));
    let x = if right {
        width.saturating_sub(w + margin)
    } else {
        margin.min(width.saturating_sub(w))
    };
    (x, margin.min(height.saturating_sub(h)))
}

struct Buffers {
    blend: bool,
    format: DXGI_FORMAT,
    pct: u32,
    width: u32,
    height: u32,
    drawn: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    /// Exact tracked D3D12 state of `card` so repeated 500 ms refreshes never
    /// emit D3D12 Debug Layer state-mismatch errors.
    card_state: D3D12_RESOURCE_STATES,
    turn: usize,
    fresh: bool,
}

// SAFETY: D3D12 resources are free-threaded; mapped pointers only written under Presenter lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, pct: u32, blend: bool) -> Option<Buffers> {
        let (width, height) = box_size(pct);
        let bytes_each = if blend { 4 } else { bpp(format)? };
        let pitch = (width * bytes_each).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(bytes))
            .collect::<Option<Vec<_>>>()?;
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
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain default-heap buffer creation.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut card,
                )
                .ok()?;
        }
        Some(Buffers {
            blend,
            format,
            pct,
            width,
            height,
            drawn: height,
            pitch,
            uploads,
            card: card?,
            card_state: D3D12_RESOURCE_STATE_COMMON,
            turn: 0,
            fresh: false,
        })
    }

    fn write(&mut self, canvas: &Canvas, drawn: u32) {
        if (canvas.width, canvas.height) != (self.width, self.height) {
            return;
        }
        let picture = if self.blend {
            canvas.pack_see(self.pitch as usize, theme::BG)
        } else {
            canvas.pack(self.format, self.pitch as usize)
        };
        let Some(picture) = picture else { return };
        self.drawn = drawn.min(self.height);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: mapped upload buffer of `pitch * height` bytes, rotated across `UPLOADS` slots.
        unsafe {
            std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len());
        }
        self.fresh = true;
    }

    /// Uploads any pending canvas refresh into `self.card` on `list` and leaves
    /// `self.card` in `read_state` (`PIXEL_SHADER_RESOURCE` for translucent
    /// blend, `COPY_SOURCE` for solid CopyTextureRegion).
    fn sync_upload(&mut self, list: &ID3D12GraphicsCommandList, read_state: D3D12_RESOURCE_STATES) {
        if !std::mem::take(&mut self.fresh) && self.card_state == read_state {
            return;
        }
        // SAFETY: open command list, live upload & default-heap buffers.
        unsafe {
            if self.card_state != D3D12_RESOURCE_STATE_COPY_DEST
                && self.card_state != D3D12_RESOURCE_STATE_COMMON
            {
                list.ResourceBarrier(&[transition(
                    &self.card,
                    self.card_state,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
            list.CopyResource(&self.card, &self.uploads[self.turn].0);
            list.ResourceBarrier(&[transition(
                &self.card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                read_state,
            )]);
        }
        self.card_state = read_state;
    }
}

/// Immutable, read-only GPU draw snapshot of the Stats Panel that can be drawn
/// onto any swapchain back buffer (including every generated sub-frame of 3x
/// Multi-Frame Generation!) without touching `Panel` or GDI.
#[derive(Clone)]
pub(crate) struct PanelStamp {
    card: ID3D12Resource,
    format: DXGI_FORMAT,
    pitch: u32,
    full_width: u32,
    full_height: u32,
    at: (u32, u32),
    size: (u32, u32),
    solid: Option<f32>,
}

// SAFETY: `ID3D12Resource` is free-threaded and only read after `sync_upload` on the same queue.
unsafe impl Send for PanelStamp {}

impl PanelStamp {
    /// Records the Stats Panel onto `back` (entering and leaving in `COPY_DEST`).
    pub(crate) fn draw(
        &self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
    ) {
        if self.at.0 >= width || self.at.1 >= height {
            return;
        }
        list.keep(&self.card);
        if let Some(solid) = self.solid {
            let _ = super::overlay::draw(
                host,
                list,
                back,
                self.format,
                (width, height),
                &self.card,
                self.pitch,
                self.at,
                self.size,
                solid,
            );
            return;
        }
        // Solid fallback: CopyTextureRegion from `self.card` (in `COPY_SOURCE`).
        // SAFETY: open command list and live resources within clipped D3D12_BOX.
        unsafe {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.full_width,
                            Height: self.full_height,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: self.size.0.min(width - self.at.0),
                bottom: self.size.1.min(height - self.at.1),
                back: 1,
            };
            list.list.CopyTextureRegion(&to, self.at.0, self.at.1, 0, &from, Some(&part));
        }
    }
}

pub(crate) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    before: Counters,
    rows: Vec<StatRow>,
    below: Vec<StatRow>,
    made: bool,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    failed_at: Option<(DXGI_FORMAT, u32)>,
    output: (u32, u32),
    history: Vec<Vec<f32>>,
    cpu: Option<((u64, u64, u64), Instant)>,
}

impl Panel {
    pub(crate) fn new() -> Panel {
        watch_f3();
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            before: Counters::default(),
            rows: Vec::new(),
            below: Vec::new(),
            made: false,
            changed: false,
            buffers: None,
            failed: false,
            failed_at: None,
            output: (0, 0),
            history: vec![Vec::new(); GRAPHS],
            cpu: None,
        }
    }

    fn sample(&mut self, fps: f64, host: &Host) -> (Pc, u64, u64, [u64; 4]) {
        let now = (cpu_times(), Instant::now());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let (cpu_game, cpu_pc) = match self.cpu.replace(now) {
            Some((before, at)) => cpu_percent(before, now.0, (now.1 - at).as_secs_f64(), cores),
            None => (0.0, 0.0),
        };
        let (free, total, commit_left) = pc_memory();
        let (ws, private) = process_memory();
        let vm = host.video_memory().unwrap_or_default();
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f32 / b as f32 };
        let samples = [
            (fps / 60.0) as f32,
            (cpu_game / 100.0) as f32,
            ratio(private, total),
            ratio(vm[1], vm[0]),
        ];
        for (graph, sample) in self.history.iter_mut().zip(samples) {
            if graph.len() == HISTORY {
                graph.remove(0);
            }
            graph.push(sample);
        }
        (Pc { cpu_game, cpu_pc, free, total, commit_left }, ws, private, vm)
    }

    /// Updates Stats Panel metrics every 500 ms (or right before `Meter` resets
    /// per-second counters).
    pub(crate) fn frame(&mut self, line: bool) {
        if !shown().load(Ordering::Relaxed) {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 {
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
        }
        self.frames += 1;
        if self.frames > 1 {
            self.worst = self.worst.max((now - self.last).as_secs_f64() * 1e3);
        }
        self.last = now;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames);
        let counters = Counters::now();
        let delta = counters.delta(self.before, frames);
        self.before = counters;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let (pc, ws, private, vm) = self.sample(1e3 / ms.max(0.001), host);
        let console = match crate::console::current() {
            crate::console::Console::SeriesS => "SERIES S",
            crate::console::Console::SeriesX => "SERIES X",
        };
        let rays = if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            ("SOFTWARE", true)
        } else {
            ("OFF", false)
        };
        let scene = crate::fsr_fg::last_scene();
        let out_size = crate::fsr_fg::last_output().unwrap_or([self.output.0, self.output.1]);
        let numbers = Numbers {
            ms,
            worst: self.worst,
            delta,
            pc,
            ws,
            private,
            budget: vm[0],
            used: vm[1],
            shared_budget: vm[2],
            shared: vm[3],
            console,
            scene,
            output: out_size,
            upscaler: crate::fsr_fg::upscaler_name(),
            fg_mult: crate::fsr_fg::shown_per_frame(),
            fg_name: crate::fsr_fg::panel_fg_label(),
            rays,
            making: crate::pipeline::making(),
            specs: super::specs::lines(host, COLUMNS as usize),
            submit_pieces: submit_breakdown(&delta, ms),
            vram_pieces: vram_breakdown(vm[1]),
        };
        self.rows = build_rows(&numbers);
        self.below = build_below(&numbers);
        self.made = true;
        self.changed = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
    }

    /// Syncs any refreshed panel canvas into GPU memory on `list` and returns a
    /// read-only [`PanelStamp`] ready to be drawn onto one or more back buffers.
    pub(crate) fn prepare_stamp(
        &mut self,
        host: &Host,
        list: &HostList,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) -> Option<PanelStamp> {
        let pct = ui_scale(height);
        if self.failed && self.failed_at == Some((format, pct)) {
            return None;
        }
        self.output = (width, height);
        if !shown().load(Ordering::Relaxed) || !self.made || self.rows.is_empty() {
            return None;
        }
        let solid = super::overlay::solid().filter(|_| super::overlay::takes(format));
        let blend = solid.is_some();
        if self
            .buffers
            .as_ref()
            .is_none_or(|b| (b.format, b.pct, b.blend) != (format, pct, blend))
        {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, pct, blend);
            self.failed = self.buffers.is_none();
            self.failed_at = self.failed.then_some((format, pct));
            self.changed = true;
        }
        let buffers = self.buffers.as_mut()?;
        if std::mem::take(&mut self.changed)
            && let Some((canvas, drawn)) =
                render_stats(&self.rows, Some(&self.history[..]), &self.below, pct)
        {
            buffers.write(&canvas, drawn);
        }
        let read_state = if blend {
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COPY_SOURCE
        };
        buffers.sync_upload(&list.list, read_state);
        list.keep(&buffers.card);
        let size = (buffers.width, buffers.drawn);
        let at = corner(pct, size, (width, height), panel_right());
        Some(PanelStamp {
            card: buffers.card.clone(),
            format,
            pitch: buffers.pitch,
            full_width: buffers.width,
            full_height: buffers.height,
            at,
            size,
            solid,
        })
    }

    /// Draws the Stats Panel onto `back` (entering and leaving in `COPY_DEST`).
    pub(crate) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if let Some(stamp) = self.prepare_stamp(host, list, (width, height), format) {
            stamp.draw(host, list, back, (width, height));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_panel_renders_3x_fg_and_720p_to_1080p_cleanly() {
        let numbers = Numbers {
            ms: 33.3,
            worst: 41.2,
            delta: [2_000.0, 1_500.0, 8_000.0, 2_000.0, 3_000.0, 500.0, 3400.0, 0.0, 800.0, 600.0, 400.0, 200.0],
            pc: Pc {
                cpu_game: 58.0,
                cpu_pc: 72.0,
                free: 5 << 30,
                total: 16 << 30,
                commit_left: 20 << 30,
            },
            ws: 4 << 30,
            private: 5 << 30,
            budget: 10 << 30,
            used: 7 << 30,
            shared_budget: 8 << 30,
            shared: 1 << 30,
            console: "SERIES S",
            scene: Some([1280, 720]),
            output: [1920, 1080],
            upscaler: Some("HLX FSR 4 (4.1.2)".to_owned()),
            fg_mult: Some(3),
            fg_name: "HELIXSR FG",
            rays: ("OFF", false),
            making: 0,
            specs: vec![
                "CPU 12TH GEN INTEL CORE I5-12400".to_owned(),
                "CPU 3.98 GHZ  12 THREADS".to_owned(),
                "RAM 16 GB  4800 MT/S  2 STICKS".to_owned(),
                "GPU GEFORCE GTX 1080 TI  11 GB".to_owned(),
            ],
            submit_pieces: submit_breakdown(
                &[2_000.0, 1_500.0, 8_000.0, 2_000.0, 3_000.0, 500.0, 3400.0, 0.0, 800.0, 600.0, 400.0, 200.0],
                33.3,
            ),
            vram_pieces: vec![
                Piece { name: "TEX", amount: 4 << 30, color: theme::CYAN },
                Piece { name: "BUF", amount: 1 << 30, color: theme::AMBER },
                Piece { name: "RT/DRV", amount: 2 << 30, color: theme::PINK },
            ],
        };
        let rows = build_rows(&numbers);
        let below = build_below(&numbers);
        assert!(rows.iter().any(|r| matches!(r, StatRow::Metric { label, value, .. } if label == "SCENE" && value == "1280X720")));
        assert!(rows.iter().any(|r| matches!(r, StatRow::Metric { label, value, .. } if label == "OUTPUT" && value == "1920X1080")));
        assert!(rows.iter().any(|r| matches!(r, StatRow::Metric { label, value, .. } if label == "HELIXSR FG 3X" && value.starts_with("SHOWN 90."))));
        let history = vec![vec![0.5; HISTORY]; GRAPHS];
        for pct in [95, 117, 156] {
            let (canvas, drawn) = render_stats(&rows, Some(&history), &below, pct).expect("canvas");
            assert_eq!(canvas.pixel(0, 0), theme::PINK);
            assert_eq!(canvas.pixel(canvas.width - 1, 0), theme::CYAN);
            assert!(drawn <= canvas.height, "drawn={drawn} > height={}", canvas.height);
        }
    }

    /// Live GTX 1080 Ti D3D12 Debug Layer test: draws the translucent Stats
    /// Panel onto an odd-x top-right back buffer across TWO refresh updates to
    /// verify zero D3D12 Debug Layer barrier errors and zero OOB root-SRV reads.
    #[test]
    fn live_translucent_panel_draws_across_refreshes_on_gpu() {
        let host = super::super::host().expect("live D3D12 host GPU");
        let (w, h) = (1919u32, 1080u32); // odd width exercises PR #304 helper-lane clamp!
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut back: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut back,
                )
                .expect("back buffer texture");
        }
        let back = back.unwrap();
        let was = shown().swap(true, Ordering::Relaxed);
        let mut panel = Panel::new();
        panel.output = (w, h);
        let list = host.new_list().expect("list");
        list.close();

        for pass_idx in 0..2 {
            // Force a fresh panel redraw on each pass to test `card` barrier state transitions!
            panel.since = Instant::now() - Duration::from_secs(1);
            panel.frames = 30;
            panel.frame(false);
            assert!(panel.made, "pass {pass_idx} should build rows");
            list.reset();
            let stamp = panel
                .prepare_stamp(host, &list, (w, h), DXGI_FORMAT_R8G8B8A8_UNORM)
                .expect("stamp");
            // Draw twice from the same stamp (just like 3x MFG sub-frames!).
            stamp.draw(host, &list, &back, (w, h));
            stamp.draw(host, &list, &back, (w, h));
            list.close();
            host.execute(&[&list]);
        }
        shown().store(was, Ordering::Relaxed);
    }
}
