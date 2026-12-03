//! A stand-in for the indirect light, atmospheric sky fill, volumetric air
//! clamping, and specular reflection capping while ray tracing is off.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held (often magenta or bright garbage blocks). Its final reflection
//! pass (`CS_UpdateHistory`) likewise reflects the unoccluded open sky indoors,
//! leaving floors, counters and glass with a whitewashed glaze.
//!
//! Building on beloooo's `VIctory-Belobug-AMD` (both its `main` sky-dome
//! following + reflection holding commits `44dcd437`/`c3bd5612`/`705a2d09`/
//! `e48eb83e`/`4f62c2a5`, and its `a-publier` clock-settled `VICTORY_AMBIENT_SETTLE`
//! + magenta probe filter commits, GPL-3.0-or-later):
//! - Screen-space radiance (`CS_CacheScreenSpaceRadiance`) is reduced to 64x36
//!   cells and gathered through groupshared memory into 160x90 directional SH
//!   points (`points`), with clock-based exponential settling and fast snap on
//!   scene/room transitions (`VICTORY_AMBIENT_SETTLE`, default `250,3,0.5`).
//! - The title's real 360-degree sky reflection dome drawn by
//!   `ps_sky_paraboloid_reflection` (`128x128`, `R16G16B16A16_FLOAT`) is
//!   sampled once per frame in a single 8x8 compute group (`sample_sky`) to
//!   derive real-time sky hue and atmospheric level (`VICTORY_AMBIENT_SKY`,
//!   default `0.36,0.05,0.4`; `off` disables).
//! - Outdoors, the directional SH estimate blends gently with the real sky
//!   dome's atmospheric tint/fill while leaving indoor rooms governed by local
//!   SH bounce and lamps; skybox pixels (`depth <= 1e-6`) are untouched.
//! - Volumetric fog (`CS_AccumulateLocalLightInscatteringVolume`,
//!   `VICTORY_AMBIENT_AIR`) suppresses indoor brown sunset haze while
//!   preserving far outdoor sky/horizon scattering.
//! - Reflections (`CS_UpdateHistory`, `VICTORY_AMBIENT_REFLECT`, default
//!   `0.75,0.0` in estimate mode or `0.5,0.0` in sky/constant mode) filter
//!   magenta/NaN probe garbage, cap unoccluded indoor sky glaze against local
//!   room light, and support an optional sky-tinted floor for dark water.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number (e.g. `0.75`): hybrid directional SH + sky-dome atmosphere.
//! - `sky` or `sky:<scale>`: pure sky-dome-following mode (Belobug `main`).
//! - `constant:<level>`: constant ambient level (Belobug classic).
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{HostList, host};
use crate::object::This;

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Writes the title's reflections for the last time in a frame
    /// (`CS_UpdateHistory`, UAV `(1, 40)`).
    Reflect,
    /// Writes transparent surfaces & indoor air dust light
    /// (`CS_SpatialFilterAlpha`, UAV `(1, 24)`, ported from ProjectLeonida/mandy).
    Alpha,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss_<8hex>_`, before `CS_ResolveScreenSpace`).
    Miss,
}

/// The pixel shader that draws the sky dome as the title reflects it.
pub(crate) const SKY: &[u8] = b"ps_sky_paraboloid_reflection";

/// Whether `container` is the title's sky paraboloid reflection shader.
pub(crate) fn is_sky_shader(container: &[u8]) -> bool {
    container.windows(SKY.len()).any(|w| w == SKY)
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME)
            && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit)
            && w[NAME.len() + 8] == b'_'
    })
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if has(b"CS_UpdateHistory") {
        Some(Role::Reflect)
    } else if has(b"CS_SpatialFilterAlpha") {
        Some(Role::Alpha)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, where radiance writes visible surface light,
/// where volumetric air scattering lives, where `CS_UpdateHistory` writes
/// the final reflections (R9G9B9E5 as 32-bit integers), and where `CS_RayMiss`
/// writes half-res reflected light (`R11G11B10_FLOAT`) and reads full-res depth:
/// root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
/// Alternate depth slot used by some `CS_ScreenProbes_TemporalResolve_*`
/// variants when [`DEPTH`] binds the stencil plane (`VICTORY_AMBIENT_TRUE_DEPTH=1`,
/// ported from `ProjectLeonida/mandy` `32602874`).
pub(crate) const TRUE_DEPTH: (u8, u32) = (0, 688);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
pub(crate) const AIR: (u8, u32) = (1, 32);
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);
/// Where `CS_SpatialFilterAlpha` writes transparent/dust volumetric light
/// (`R11G11B10_FLOAT` 3D volume, ported from ProjectLeonida/mandy).
pub(crate) const ALPHA: (u8, u32) = (1, 24);
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;
pub(crate) const MISS_WATER: u32 = 2;

/// Whether `Role::Resolve` checks [`TRUE_DEPTH`] `(0, 688)` before [`DEPTH`]
/// `(0, 464)` (`VICTORY_AMBIENT_TRUE_DEPTH=1`; off by default since `draw.rs`
/// also automatically resolves the companion depth plane when [`DEPTH`] is a
/// stencil view).
pub(crate) fn true_depth() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_TRUE_DEPTH").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
    Sky(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    if set.eq_ignore_ascii_case("sky") {
        return Set::Sky(1.0);
    }
    if let Some(scale) = set.strip_prefix("sky:") {
        return number(scale).map_or(Set::Off, Set::Sky);
    }
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

/// `VICTORY_AMBIENT_LEAST=<level>`: minimum indirect light floor (ported from
/// `trustno1-coder/VIctory-NVIDIA` PR #475) applied after the probe clamp so
/// dark interiors and night shadows never crush to pure black without letting
/// probe memory garbage through.
fn least() -> f32 {
    static LEAST: OnceLock<f32> = OnceLock::new();
    *LEAST.get_or_init(|| parse_least(&std::env::var("VICTORY_AMBIENT_LEAST").unwrap_or_default()))
}

fn parse_least(set: &str) -> f32 {
    set.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(4.0))
}

/// `VICTORY_AMBIENT_FLOOR=<level>`: warm crease-shaded diffuse fill floor
/// applied to `found` before the title-probe clamp (ported from
/// `ProjectLeonida/mandy` `c69d4284`, after `DoubleGhosty/cool_fox` `98c3333`).
/// Keeps bounced-light areas under bridges, overhangs, and interiors legible
/// while preserving depth crease shading (`open`).
fn floor() -> f32 {
    static FLOOR: OnceLock<f32> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let v = parse_floor(&std::env::var("VICTORY_AMBIENT_FLOOR").unwrap_or_default());
        if v > 0.0 {
            tracing::info!(floor = v, "ambient estimate held at least at warm crease-shaded fill (VICTORY_AMBIENT_FLOOR)");
        }
        v
    })
}

fn parse_floor(set: &str) -> f32 {
    set.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(4.0))
}

/// How many times the estimate the title's own resolve result may keep
/// (`VICTORY_AMBIENT_MOST=<multiple>`, default `4.0`; `mandy` uses `2.0` on
/// NVIDIA so bright outdoor probes do not blow out near windows/overhangs).
fn most() -> f32 {
    static MOST: OnceLock<f32> = OnceLock::new();
    *MOST.get_or_init(|| parse_most(&std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default()))
}

fn parse_most(set: &str) -> f32 {
    set.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(4.0)
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    if let Some(live) = live() {
        return live;
    }
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// `VICTORY_AMBIENT_FILE=<file>`: the file's first line is read again twice
/// a second and taken as `VICTORY_AMBIENT` would be (`constant:1.5`, `sky`,
/// `0.85`, `off`), to tune the stand-in by eye in a running game. A file
/// that cannot be read or holds nothing leaves `VICTORY_AMBIENT`.
fn live() -> Option<Set> {
    static FILE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let file = FILE
        .get_or_init(|| {
            std::env::var_os("VICTORY_AMBIENT_FILE")
                .filter(|v| !v.is_empty())
                .map(Into::into)
        })
        .as_ref()?;
    static LAST: Mutex<Option<(std::time::Instant, Option<Set>)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((read, set)) = *last
        && read.elapsed().as_millis() < 500
    {
        return set;
    }
    let was = last.and_then(|l| l.1);
    let now = std::fs::read_to_string(file).ok().and_then(|text| {
        let line = text.lines().next().unwrap_or_default().trim();
        (!line.is_empty()).then(|| parse(line))
    });
    if now != was {
        tracing::info!(?now, "the indirect light's stand-in set from VICTORY_AMBIENT_FILE");
    }
    *last = Some((std::time::Instant::now(), now));
    now
}

/// Whether a stand-in is on (for the diffuse light or for reflections):
/// set, and the title's rays find nothing.
pub(crate) fn on() -> bool {
    (set() != Set::Off || specular().is_some()) && !crate::pipeline::builder_runs()
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset or 0: the
/// title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_default()))
}

/// `VICTORY_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too (stops runaway
/// multi-bounce white-out near bright doorways, streets, and garages).
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// Gain, least level and power for the sky-dome atmosphere curve
/// (`VICTORY_AMBIENT_SKY=<gain>[,<least>[,<power>]]`; default `0.36,0.05,0.4`
/// from Belobug `main` `4f62c2a5`; `off` or `0` disables sky-dome sampling).
fn parse_sky_curve(set: &str) -> Option<[f32; 3]> {
    let trimmed = set.trim();
    if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return None;
    }
    let mut curve = [0.36f32, 0.05, 0.4];
    for (to, v) in curve.iter_mut().zip(trimmed.split(',')) {
        if let Ok(v) = v.trim().parse::<f32>()
            && v.is_finite()
            && v >= 0.0
        {
            *to = v;
        }
    }
    if curve[0] == 0.0 && curve[1] == 0.0 {
        None
    } else {
        Some(curve)
    }
}

fn sky_curve() -> Option<[f32; 3]> {
    static SET: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_SKY").unwrap_or_default();
        parse_sky_curve(&set)
    })
}

/// Clock-based settling of the slow ambient mean
/// (`VICTORY_AMBIENT_SETTLE=<ms>[,<jump>[,<fresh s>]]`; default `250,3,0.5`;
/// `0` or `off` reverts to fixed per-frame `0.04`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn parse_settle(set: &str) -> Option<Settle> {
    let trimmed = set.trim();
    if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return None;
    }
    let mut parts = trimmed.split(',').map(|p| p.trim().parse::<f32>().ok());
    let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
    let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
    let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.5);
    Some(Settle { ms, jump, fresh })
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3,0.5".to_owned());
        let parsed = parse_settle(&raw);
        if let Some(s) = parsed {
            tracing::info!(
                ms = s.ms,
                jump = s.jump,
                fresh = s.fresh,
                "ambient mean settles by the clock (VICTORY_AMBIENT_SETTLE)"
            );
        }
        parsed
    })
}

/// Milliseconds since the last `Role::Radiance` keeping; returns the last
/// measured frame time for other roles.
fn frame_ms(role: Role) -> f32 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0 ms
    static ASKED: AtomicU64 = AtomicU64::new(0);
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Ordering::Relaxed));
    }
    let now = crate::host::now_ms();
    if ASKED.swap(now, Ordering::Relaxed) == now {
        return f32::from_bits(DT.load(Ordering::Relaxed));
    }
    let last = LAST.swap(now, Ordering::Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Ordering::Relaxed);
    dt
}

fn follow_alpha(role: Role) -> f32 {
    match settle() {
        Some(s) if role == Role::Radiance => (1.0 - (-frame_ms(role) / s.ms).exp()).clamp(0.01, 1.0),
        _ => 0.04,
    }
}

/// Reflection cap and optional floor (`VICTORY_AMBIENT_REFLECT=<cap>[,<floor>]`;
/// `0` or `off` leaves the title's reflections untouched).
fn parse_reflect(set: &str, default_cap: f32) -> [f32; 2] {
    let trimmed = set.trim();
    if trimmed.is_empty() {
        return [default_cap, 0.0];
    }
    if trimmed.eq_ignore_ascii_case("off") {
        return [0.0, 0.0];
    }
    let mut parts = trimmed.split(',').map(|p| p.trim().parse::<f32>().ok());
    let cap = parts
        .next()
        .flatten()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default_cap);
    let floor = parts
        .next()
        .flatten()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    [cap, floor]
}

fn reflect() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        // Off by default (matching VIctory-NVIDIA): `CS_RayMiss` specular
        // replacement handles sky-miss reflections cleanly without clamping
        // `CS_UpdateHistory` reflections; set `VICTORY_AMBIENT_REFLECT=<cap>`
        // explicitly to opt back into `hold()`.
        let raw = std::env::var("VICTORY_AMBIENT_REFLECT").unwrap_or_default();
        parse_reflect(&raw, 0.0)
    })
}

/// Cap on transparent-surface / dust volumetric light (`CS_SpatialFilterAlpha`,
/// `VICTORY_AMBIENT_ALPHA=<multiple>`; unset or `0` leaves it untouched;
/// `4` matches ProjectLeonida/mandy to remove white specks on glass/foliage/dust).
fn parse_alpha(raw: &str) -> f32 {
    raw.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn alpha() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_ALPHA").unwrap_or_default();
        let value = parse_alpha(&raw);
        if value > 0.0 {
            tracing::info!(alpha = value, "transparent/dust light capped (VICTORY_AMBIENT_ALPHA)");
        }
        value
    })
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// The sky dome `ps_sky_paraboloid_reflection` last drew into: held as a host
/// texture copy so it outlives any title release. Only the `R16G16B16A16_FLOAT`
/// 2D sky dome (128x128) is kept; the secondary `R11G11B10_FLOAT` target is
/// ignored so the sky level never jumps between the two (Belobug `e48eb83e`).
static SKY_IMAGE: Mutex<Option<Arc<crate::resource::HostTexture>>> = Mutex::new(None);
/// Last frame on which `sample_sky` reduced the sky dome into `cells[SKY_SLOT]`.
static SKY_SAMPLED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn sky_drawn(image: usize) {
    if !on() || sky_curve().is_none() {
        return;
    }
    let Some(copy) = crate::resource::host_copy(image as This) else {
        return;
    };
    // SAFETY: a live D3D12 resource.
    let d = unsafe { copy.texture.GetDesc() };
    if d.Format != DXGI_FORMAT_R16G16B16A16_FLOAT || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return;
    }
    let mut held = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner());
    if !held.as_ref().is_some_and(|h| Arc::ptr_eq(h, &copy)) {
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| {
            tracing::info!(
                width = d.Width,
                height = d.Height,
                slices = d.DepthOrArraySize,
                "ambient sky dome captured (ps_sky_paraboloid_reflection)"
            );
        });
        *held = Some(copy);
    }
}

const SKY_SOURCE: &str = r#"
#define RS_SKY "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u1)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define SKY_SLOT (2 * CELLS + 1)
#define SKY_MEAN_SLOT (2 * CELLS + 2)
cbuffer SkyParams : register(b0) {
    float gain;
    float least;
    float power;
    float unused_sky;
};
Texture2DArray<float4> sky : register(t0);
RWStructuredBuffer<float4> cells : register(u1);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
groupshared float3 gs_sky[64];

[RootSignature(RS_SKY)]
[numthreads(8, 8, 1)]
void sample_sky(uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    uint sw, sh, slices;
    sky.GetDimensions(sw, sh, slices);
    if (sw == 0 || sh == 0) {
        return;
    }
    int2 coord = int2((gtid.x * 2 + 1) * sw / 16, (gtid.y * 2 + 1) * sh / 16);
    float3 there = sky.Load(int4(coord, 0, 0)).rgb;
    there = any((asuint(there) & 0x7f800000u) == 0x7f800000u) ? 0.0 : clamp(there, 0.0, 8.0);
    gs_sky[gi] = there;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 32; s > 0; s >>= 1) {
        if (gi < s) gs_sky[gi] += gs_sky[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0) {
        float3 mean = gs_sky[0] / 64.0;
        float m = dot(mean, LUMA);
        const float3 NIGHT = float3(0.6, 0.75, 1.0);
        float3 hue = lerp(NIGHT, lerp(float3(1.0, 1.0, 1.0), mean / max(m, 1e-6), 0.5), saturate(m / 0.05));
        float3 sky_amb = hue * (gain * pow(max(m, 0.0), power) + least);
        cells[SKY_SLOT] = float4(sky_amb, 1.0);
        cells[SKY_MEAN_SLOT] = float4(mean, m);
    }
}
"#;

const SOURCE: &str = r#"
#if defined(PLACE) || defined(GATHER) || defined(RAISE) || defined(REFLECT)
#define NEEDS_DEPTH
#define RS "RootConstants(num32BitConstants=20, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), DescriptorTable(SRV(t0))"
#else
#define RS "RootConstants(num32BitConstants=20, b0), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#endif
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define SKY_SLOT (2 * CELLS + 1)
#define SKY_MEAN_SLOT (2 * CELLS + 2)
#define OUTDOOR_SLOT (2 * CELLS + 3)
#define SHARES (2 * CELLS + 4)
#define GEO (SHARES + 25 * CELLS)
#define PX 128
#define PY 72
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; uint mode;
    float jump; float fresh; float dt; float reflect_cap;
    float reflect_floor; float once; float least; float lowest;
};
// Cells: 0..CELLS surface radiance, CELLS slow mean (a = seconds since jump),
// CELLS+1..2*CELLS+1 view-space positions, SKY_SLOT sky-dome ambient,
// SKY_MEAN_SLOT raw sky mean, OUTDOOR_SLOT geometric outdoor coverage,
// SHARES.. title-own light share at the 25 sample points per cell (`once`).
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

#ifdef NEEDS_DEPTH
Texture2D<float> depth : register(t0);
// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}
#endif

bool bad_rgb(float3 c) {
    return any((asuint(c) & 0x7f800000u) == 0x7f800000u);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = bad_rgb(c) ? 0.0 : c;
        // Lamps and glints count, but not for everything (VIctory-NVIDIA's 20.0
        // HDR ceiling keeps full sunlit outdoor bounce instead of starving it).
        c /= max(1.0, dot(c, LUMA) / 20.0);
        // Not the stand-in's own light, reflected (`VICTORY_AMBIENT_ONCE=1`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    // Also track the log-geometric mean of lit cells (`cells[GEO]`, ported from
    // VIctory-NVIDIA PR #393): a bright sunset window is 200x brighter than the
    // room and skews the arithmetic mean, whereas the geometric mean tracks the
    // room's true ambient level.
    float logs = 0.0, lit = 0.0;
    for (uint i = 0; i < CELLS; i++) {
        float3 c = cells[i].rgb;
        sum += c;
        float l = dot(c, LUMA);
        if (l > 1e-5) {
            logs += log(l);
            lit += 1.0;
        }
    }
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    // Clock-settled adaptation (Belobug a-publier): a jump larger than `jump`
    // snaps immediately (room/scene cut) and resets the `fresh` timer.
    float a = max(dot(now, LUMA), 1e-5);
    float b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    float blend = jumped ? 1.0 : follow;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, blend) : now, age);
    float4 wasg = cells[GEO];
    float g = lit > 0.0 ? exp(logs / lit) : 0.0;
    cells[GEO] = float4(wasg.a > 0.0 ? lerp(wasg.r, g, blend) : g, 0.0, 0.0, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
groupshared float4 gs_pos[64];
groupshared float3 gs_rad[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void gather(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint idx = dtid.x;
    uint py = idx / PX;
    uint px = idx - py * PX;
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(px, py) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    float my_far = 0.0;
    float my_sky = 0.0;
    // Tile the 2,304 radiance cells through groupshared memory (36 tiles of 64),
    // reducing global VRAM reads 64x (~16 MiB vs 1.06 GiB per frame).
    [loop] for (uint base = 0; base < CELLS; base += 64) {
        uint c_idx = base + gtid.x;
        float4 c_pos = cells[CELLS + 1 + c_idx];
        gs_pos[gtid.x] = c_pos;
        gs_rad[gtid.x] = cells[c_idx].rgb;
        my_far += c_pos.z > 40.0 ? 1.0 : 0.0;
        my_sky += c_pos.z > 500.0 ? 1.0 : 0.0;
        GroupMemoryBarrierWithGroupSync();
        [unroll(8)] for (uint j = 0; j < 64; j++) {
            float4 c = gs_pos[j];
            float3 L = gs_rad[j];
            float3 d = c.xyz - p;
            float dd = dot(d, d);
            float w = c.w / (dd + r2);
            float3 dir = d * rsqrt(dd + 0.25 * r2);
            whole += w;
            toward += w * dir;
            light += w * L;
            red += w * L.r * dir;
            green += w * L.g * dir;
            blue += w * L.b * dir;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    whole = max(whole, 1e-6);
    float inv_whole = 1.0 / whole;
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = idx * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
    // Reduce exact geometric far/sky depth coverage unconditionally across
    // all threadgroups (zero conditional GroupMemoryBarrierWithGroupSync), and
    // let workgroup 0 thread 0 publish `cells[OUTDOOR_SLOT]` so indoor rooms
    // with bright ceiling lights are never misclassified as outdoors.
    gs_pos[gtid.x] = float4(my_far, my_sky, 0.0, 0.0);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = 32u; s > 0u; s >>= 1u) {
        if (gtid.x < s) {
            gs_pos[gtid.x].xy += gs_pos[gtid.x + s].xy;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gid.x == 0u && gtid.x == 0u) {
        float far_frac = gs_pos[0].x / float(CELLS);
        float sky_frac = gs_pos[0].y / float(CELLS);
        float target_out = saturate(max((far_frac - 0.14) / 0.24, (sky_frac - 0.06) / 0.16));
        float4 prev = cells[OUTDOOR_SLOT];
        bool snap = prev.w < 0.5 || cells[CELLS].a < 0.05;
        float smoothed = snap ? target_out : lerp(prev.x, target_out, max(follow, 0.12));
        cells[OUTDOOR_SLOT] = float4(smoothed, far_frac, sky_frac, 1.0);
    }
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// Suppress indoor probe-leak haze (brown veil at sunset) while preserving real
// HDR outdoor sky scattering, clouds, sun shafts, and horizon perspective.
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float2 uv = (float2(at.xy) + 0.5) / float2(w, h);
    uint2 q = min(uint2(uv * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    uint2 cc = min(uint2(uv * float2(CX, CY)), uint2(CX - 1, CY - 1));
    uint ci = cc.y * CX + cc.x;
    float3 cell_rad = cells[ci].rgb;
    float cell_z = cells[CELLS + 1 + ci].z;
    float far = float(at.z) / float(d);
    float sky_dir = saturate((cell_z - 120.0) / 280.0);
    float4 sky_slot = cells[SKY_SLOT];
    float sky_luma = sky_slot.w > 0.5 ? dot(sky_slot.rgb, LUMA) : 0.0;
    float room_luma = dot(cells[CELLS].rgb, LUMA);
    float local_luma = max(max(dot(seen_there, LUMA), dot(cell_rad, LUMA)), sky_luma * sky_dir);
    float far_boost = lerp(1.0, 8.0, sky_dir * saturate(far * 2.0));
    float cap = air * lerp(room_luma, local_luma * far_boost, max(far, sky_dir * 0.65));
    float3 c = scattered[at];
    // Drop NaN/Inf air cells (ported from ProjectLeonida/mandy): any NaN in
    // the volumetric scatter volume propagates along every view ray into the
    // upscaler as black patches / a black sun.
    if (bad_rgb(c)) { scattered[at] = float3(0.0, 0.0, 0.0); return; }
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#if defined(RAISE) || defined(HOLD)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
float3 sanitize_probe(float3 c) {
    if (bad_rgb(c)) return 0.0;
    c = max(c, 0.0);
    float hi = max(c.r, max(c.g, c.b));
    float lo = min(c.r, min(c.g, c.b));
    float mid = (c.r + c.g + c.b) - hi - lo;
    float rb_min = min(c.r, c.b);
    // Filter magenta garbage probes left by uninitialized probe memory (Belobug a-publier).
    if (c.g < 0.68 * rb_min && hi > 0.02) return 0.0;
    // Filter blue-violet probe garbage (VIctory-NVIDIA PR #29 / mandy fe612066):
    // natural sky keeps green above 0.4x blue and sunsets keep blue low.
    if (BLUE_DROP && c.b > 2.5 * c.g && c.b > c.r && c.b > 0.02) return 0.0;
    // Neutralize bright HDR pink/magenta-white probe leaks (temporally blended
    // magenta garbage + white sky light on floors/stairs) so they never glow neon pink.
    if (hi > 1.2 && c.g < 0.84 * rb_min) return float3(c.g, c.g, c.g) * 0.5;
    // Filter hyper-saturated single-channel garbage probe tiles (e.g. neon red
    // staircase blocks indoors where G and B are near zero), while keeping
    // natural warm sunset light where the middle channel stays >= 15% of peak.
    if (mid < 0.12 * hi && hi > 0.04) return 0.0;
    // Opt-in neon green probe garbage drop (`VICTORY_AMBIENT_GREEN=1`).
    if (GREEN_DROP && c.g > 1.8 * max(c.r, c.b) && c.g > 0.05) return 0.0;
    return c;
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the half-res reflections image (`CS_RayMiss`, before
// `CS_ResolveScreenSpace`):
// - mode 0 (MISS_OPAQUE): replace unoccluded 10-30 HDR sky-miss glare with
//   the scene's directional radiance estimate along the reflected ray.
// - mode 1 (MISS_ALPHA, default): apply the same directional replacement
//   indoors (fixing glowing white eyes / indoor glass) and fade smoothly to
//   zero outdoors so boat wakes and foam stay untouched.
// - mode 3 (MISS_ALPHA with VICTORY_AMBIENT_SPECULAR_ALPHA=1): full replacement
//   on alpha surfaces everywhere.
// - mode 2 (MISS_WATER): smooth C1 HDR soft-shoulder clamp on unoccluded sky-miss
//   reflections without reading seafloor depth normals, preserving natural water
//   ripples and reflections while stopping calm sunlit water from clipping into
//   a flat opaque white sheet.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    if (mode == 2u) {
        // Leave natural HDR water reflections intact (matching VIctory-NVIDIA),
        // only sanitizing NaN/Inf/negative values and extreme firefly spikes.
        float3 was = reflected[at.xy];
        was = bad_rgb(was) ? 0.0 : max(was, 0.0);
        float l = dot(was, LUMA);
        if (l > 48.0) {
            float over = l - 48.0;
            float out_l = 48.0 + (over * 16.0) / (over + 16.0);
            was *= out_l / l;
        }
        reflected[at.xy] = was;
        return;
    }
    // mode 1 (MISS_ALPHA default): PR #393 geometric-mean sky bound (1x room
    // ambient) weighted indoors without reading depth normals — eliminates
    // glowing white eyes, blue-violet indoor glass/paper glare, and depth-edge
    // halos while keeping outdoor boat wakes and foam untouched.
    if (mode == 1u) {
        float4 out_slot = cells[OUTDOOR_SLOT];
        float outdoor = out_slot.w > 0.5 ? out_slot.x : 0.0;
        float indoor_w = smoothstep(0.65, 0.15, outdoor);
        if (indoor_w <= 1e-4) return;
        float3 was = reflected[at.xy];
        was = bad_rgb(was) ? 0.0 : max(was, 0.0);
        float has = dot(was, LUMA);
        if (has <= 0.0) return;
        float3 room = max(cells[CELLS].rgb, 0.0);
        float4 geo = cells[GEO];
        float around = geo.a > 0.0 ? geo.r : dot(room, LUMA);
        float cap = max(around * level, 1e-4);
        if (has <= cap) return;
        float kept = cap / has;
        float3 toned = room * (cap / max(dot(room, LUMA), 1e-6));
        float3 bounded = lerp(toned, was * kept, kept);
        reflected[at.xy] = lerp(was, bounded, indoor_w);
        return;
    }
    float alpha_w = 1.0;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float inv_sum = 1.0 / sum;
    float3 all = float3(sr.w, sg.w, sb.w) * inv_sum;
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) * inv_sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level;
    found = bad_rgb(found) ? 0.0 : max(found, 0.0);
    float3 orig = reflected[at.xy];
    orig = bad_rgb(orig) ? 0.0 : max(orig, 0.0);
    float has = dot(orig, LUMA);
    float3 capped = orig * min(1.0, dot(found, LUMA) / max(has, 1e-6));
    float3 replaced = lerp(found, capped, constant);
    reflected[at.xy] = lerp(orig, replaced, alpha_w);
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    // Leave skybox pixels (reversed-Z infinite depth) untouched: keeps sky
    // dome / atmospheric lighting clean and skips 25-45% of screen outdoors.
    if (depth.Load(int3(p, 0)) <= 1e-6) return;
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce), using 4 dithered Golden-angle
    // taps with precomputed radii (33% faster full-res pass on Pascal) and a
    // 64px max radius + 0.42 floor so close-up characters keep crisp detail.
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 64.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 4;
        static const float RAD[4] = { 0.35355339, 0.61237244, 0.79056942, 0.93541435 };
        float inv_r2 = 1.0 / (radius * radius);
        [unroll] for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float sa, ca;
            sincos(a, sa, ca);
            float2 o = float2(ca, sa) * (RAD[i] * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
        }
        open = lerp(0.50, 1.0, saturate(1.0 - strength * 1.55 * sum / N));
    }
    float4 sky_slot = cells[SKY_SLOT];
    if (mode == 1u) {
        light[p] = pack(float3(1.0, 0.98, 0.94) * constant * open);
        return;
    }
    if (mode == 2u) {
        float3 sky_amb = sky_slot.w > 0.5 ? sky_slot.rgb : float3(1.0, 0.98, 0.94) * 0.6;
        light[p] = pack(sky_amb * level * open);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float inv_sum = 1.0 / sum;
    float3 all = float3(sr.w, sg.w, sb.w) * inv_sum;
    float3 found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) * inv_sum;
    // Keep back-facing surfaces (e.g. characters facing away from the sun or
    // camera) from dropping below 30% of local bounce radiance so cloth and
    // skin stay legible without flattening directional shading.
    found = clamp(found, 0.30 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    found = bad_rgb(found) ? 0.0 : max(found, 0.0);
    // Warm crease-shaded diffuse floor (`VICTORY_AMBIENT_FLOOR`, ported from
    // ProjectLeonida/mandy c69d4284 / cool_fox 98c3333): keeps shaded bridge
    // undersides, overhangs, and interiors legible while preserving crease AO.
    found = max(found, float3(1.0, 0.98, 0.94) * lowest * open);
    // Physically-proportional outdoor sky-dome hemisphere bounce: keeps shaded
    // boat consoles, vehicles, and backlit characters cleanly lit with real
    // sky hue & exposure instead of black silhouettes, while strictly staying
    // 0.0 in closed interiors (`outdoor == 0`).
    float4 out_slot = cells[OUTDOOR_SLOT];
    float outdoor = out_slot.w > 0.5 ? out_slot.x : 0.0;
    float4 sky_mean = cells[SKY_MEAN_SLOT];
    if (outdoor > 1e-3 && sky_mean.a > 1e-4) {
        float hemi = saturate(n.y * 0.5 + 0.5);
        float3 sky_bounce = sky_mean.rgb * lerp(0.18, 0.42, hemi) * level * open * outdoor;
        found = max(found, sky_bounce);
    }
    float3 was = sanitize_probe(unpack(light[p]));
    // What the title left counts as far as it can be true: the sky's full HDR
    // light outdoors, not uninitialized 32x32 probe blocks. Uses `fresh` settling
    // after cuts.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    // Never under the least light asked for (`VICTORY_AMBIENT_LEAST`, ported from
    // VIctory-NVIDIA PR #475): placed after the `was` clamp above so dark rooms
    // and night shadows stay readable without letting violet probe memory through.
    float3 floor_light = float3(1.0, 0.98, 0.94) * least * open;
    if (least > 0.0 && dot(found, LUMA) < dot(floor_light, LUMA)) found = floor_light;
    // Opt-in near-surface stale-probe mosaic suppression (`VICTORY_AMBIENT_NEAR=1`,
    // ported from ProjectLeonida/mandy b0306ef4): near faces/hair take `found`,
    // blending back to `max(was, found)` from 100 m to 250 m.
    float far_off = NEAR_FOUND ? saturate((c.z - 100.0) / 150.0) : 1.0;
    float3 now = lerp(found, max(was, found), far_off);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own (`VICTORY_AMBIENT_ONCE=1`).
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif

#ifdef HOLD
// Hold reflections (`CS_UpdateHistory`) to the light around (Belobug `44dcd437`
// & `c3bd5612`): removes whitewashed indoor unoccluded-sky glaze and filters
// magenta/saturated probe garbage while keeping crisp outdoor reflections.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 seen_there = sanitize_probe(unpack(light[p]));
    // Pull hyper-saturated single-channel sky-miss/history colour leaks towards
    // luminance (ported from ProjectLeonida/mandy `guard_reflect`).
    float seen_y = dot(seen_there, LUMA);
    float seen_peak = max(seen_there.r, max(seen_there.g, seen_there.b));
    seen_there = lerp(seen_there, seen_y.xxx, saturate((seen_peak / max(seen_y, 1e-6) - 2.0) * 0.5));
    float4 sky_slot = cells[SKY_SLOT];
    float4 out_slot = cells[OUTDOOR_SLOT];
    float outdoor = out_slot.w > 0.5 ? out_slot.x : 0.0;
    float3 sky_amb = sky_slot.w > 0.5 ? sky_slot.rgb : float3(1.0, 0.98, 0.94) * 0.6;
    float3 around;
    if (mode == 1u) {
        around = float3(1.0, 0.98, 0.94) * constant;
    } else if (mode == 2u) {
        around = sky_amb * level;
    } else {
        float2 uv = (float2(p) + 0.5) / float2(width, height);
        uint2 q = min(uint2(uv * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 local_pt = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        around = lerp(cells[CELLS].rgb, local_pt, 0.5) * level;
    }
    float has = max(dot(seen_there, LUMA), max(seen_there.r, max(seen_there.g, seen_there.b)) * 0.65);
    if (reflect_cap > 0.0) {
        float eff_cap = reflect_cap * lerp(0.28, 0.85, outdoor);
        float abs_cap = lerp(0.45, 2.5, outdoor);
        float most_r = clamp(dot(around, LUMA) * eff_cap, 1e-4, abs_cap);
        if (has > most_r) {
            float leak = saturate((has - most_r) / max(has, 1e-4));
            float3 capped = seen_there * (most_r / has);
            // Indoors (outdoor near 0), specular hits far above local room
            // radiance are unoccluded sky leaks through the ceiling: softly
            // replace harsh silver-white floor noise with warm room sheen.
            float3 warm = around * (eff_cap * 0.55);
            float warm_l = max(dot(warm, LUMA), 1e-5);
            warm *= min(1.0, most_r / warm_l);
            seen_there = lerp(capped, warm, (1.0 - outdoor) * smoothstep(0.2, 0.85, leak));
            has = dot(seen_there, LUMA);
        }
    }
    if (reflect_floor > 0.0) {
        float3 floor_light = (sky_slot.w > 0.5 ? lerp(around, sky_amb * level, 0.5) : around) * reflect_floor;
        if (has < dot(floor_light, LUMA)) {
            seen_there = floor_light;
        }
    }
    light[p] = pack(seen_there);
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
/// 0..CELLS radiance, CELLS slow mean, CELLS+1..2*CELLS+1 positions, +2 sky
/// slots, +1 outdoor coverage slot, +25*CELLS title-own share slots (`once`),
/// +1 log-geometric mean slot (`GEO`).
const CELL_BYTES: u64 = (2 * CELLS + 4 + 25 * CELLS + 1) * 16;
const POINT_BYTES: u64 = 128 * 72 * 48;
/// Ring of SRV slots for `sample_sky` (1 per frame; 256 outlives all flights).
const SKY_SLOTS: u32 = 256;

struct Pass {
    root: ID3D12RootSignature,
    /// Root signature with the depth SRV table (`t0`) for passes that read depth.
    depth_root: ID3D12RootSignature,
    sky_root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    hold: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    sky: ID3D12PipelineState,
    sky_views: ID3D12DescriptorHeap,
    sky_step: u32,
    sky_next: AtomicU32,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn green_drop() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_AMBIENT_GREEN"))
}

fn blue_drop() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_BLUE").is_none_or(|v| v != "0"))
}

fn near_found() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_AMBIENT_NEAR"))
}

fn pass_source(define: &str, [green, blue, near]: [bool; 3]) -> String {
    format!(
        "#define {define}\n#define GREEN_DROP {}\n#define BLUE_DROP {}\n#define NEAR_FOUND {}\n{SOURCE}",
        u32::from(green),
        u32::from(blue),
        u32::from(near),
    )
}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    use crate::rootsig::Param;
    let root = crate::rootsig::make(
        device,
        &[
            Param::Constants { register: 0, count: 20 },
            Param::UavTable { register: 0, count: 1 },
            Param::Uav(1),
            Param::Uav(2),
        ],
        "indirect light stand-in",
    )?;
    let depth_root = crate::rootsig::make(
        device,
        &[
            Param::Constants { register: 0, count: 20 },
            Param::UavTable { register: 0, count: 1 },
            Param::Uav(1),
            Param::Uav(2),
            Param::SrvTable { register: 0, count: 1, visibility: D3D12_SHADER_VISIBILITY_ALL },
        ],
        "indirect light stand-in (depth)",
    )?;
    let sky_root = crate::rootsig::make(
        device,
        &[
            Param::Constants { register: 0, count: 4 },
            Param::SrvTable { register: 0, count: 1, visibility: D3D12_SHADER_VISIBILITY_ALL },
            Param::Uav(1),
        ],
        "indirect light sky sampler",
    )?;
    let pipeline = |rs: &ID3D12RootSignature, src: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(src, entry, s!("cs_5_1"))?;
        // SAFETY: live root signature and compiled bytecode.
        unsafe {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(rs),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let options = [green_drop(), blue_drop(), near_found()];
    let part = |define: &str, entry| {
        let rs = if matches!(define, "PLACE" | "GATHER" | "RAISE" | "REFLECT") { &depth_root } else { &root };
        pipeline(rs, &pass_source(define, options), entry)
    };
    let keep = part("KEEP", s!("keep"))?;
    let mean = part("KEEP", s!("mean"))?;
    let place = part("PLACE", s!("place"))?;
    let gather = part("GATHER", s!("gather"))?;
    let raise = part("RAISE", s!("raise"))?;
    let air = part("AIR", s!("clear_air"))?;
    let hold = part("HOLD", s!("hold"))?;
    let reflect = part("REFLECT", s!("reflect_light"))?;
    let sky = pipeline(&sky_root, SKY_SOURCE, s!("sample_sky"))?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: plain shader-visible descriptor heap creation.
    let (sky_views, sky_step) = unsafe {
        let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SKY_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        (heap, device.GetDescriptorHandleIncrementSize(kind))
    };
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root,
        depth_root,
        sky_root,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        hold,
        reflect,
        sky,
        sky_views,
        sky_step,
        sky_next: AtomicU32::new(0),
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: AtomicBool = AtomicBool::new(false);

/// Whether [`after`] will record work for `role` right now (checked before
/// spending descriptor-heap work on `sample_sky`).
pub(crate) fn runs_for(role: Role) -> bool {
    let mode = set();
    if crate::pipeline::builder_runs() {
        return false;
    }
    match role {
        Role::Radiance => matches!(mode, Set::Estimate(_)) || specular().is_some(),
        Role::Air => matches!(mode, Set::Estimate(_)) && air() > 0.0 && KEPT.load(Ordering::Relaxed),
        Role::Alpha => matches!(mode, Set::Estimate(_)) && alpha() > 0.0 && KEPT.load(Ordering::Relaxed),
        Role::Resolve => mode != Set::Off && (!matches!(mode, Set::Estimate(_)) || KEPT.load(Ordering::Relaxed)),
        Role::Reflect => {
            if mode == Set::Off {
                return false;
            }
            let [cap, floor] = reflect();
            (cap > 0.0 || floor > 0.0) && (!matches!(mode, Set::Estimate(_)) || KEPT.load(Ordering::Relaxed))
        }
        Role::Miss => specular().is_some(),
    }
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    last_frame: AtomicU64,
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Ordering::Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Ordering::Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Ordering::Relaxed) != frame {
                s.frames.fetch_add(1, Ordering::Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Ordering::Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Ordering::Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Ordering::Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0 });
    tracing::info!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Ordering::Relaxed),
        s.ran.swap(0, Ordering::Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Ordering::Relaxed),
        s.not_ready.swap(0, Ordering::Relaxed),
    );
}

/// Samples the title's 128x128 sky reflection dome (`SKY_IMAGE`) once per
/// frame in a single 8x8 compute workgroup, storing the resulting sky hue and
/// atmospheric ambient level in `cells[SKY_SLOT]`.
///
/// Returns `true` if commands were recorded (in which case this changed the
/// list's descriptor heap, compute root signature, and pipeline state; the
/// caller must restore the title's descriptor heaps before running [`after`]).
pub(crate) fn sample_sky(list: &HostList) -> bool {
    let (Some(curve), Some(pass), Some(host)) = (sky_curve(), pass(), host()) else {
        return false;
    };
    let copy = SKY_IMAGE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(copy) = copy else {
        return false;
    };
    let frame = crate::frame::current();
    if SKY_SAMPLED_FRAME.swap(frame, Ordering::Relaxed) == frame {
        return false;
    }
    static FOLLOWS: std::sync::Once = std::sync::Once::new();
    FOLLOWS.call_once(|| {
        tracing::info!(
            gain = curve[0],
            least = curve[1],
            power = curve[2],
            "ambient light follows the sky dome (VICTORY_AMBIENT_SKY)"
        );
    });
    let read = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32;
    list.settle_copy(&copy, read);
    list.keep(&copy.texture);
    list.keep(&pass.cells);
    list.keep(&pass.sky_views);
    let slot = pass.sky_next.fetch_add(1, Ordering::Relaxed) % SKY_SLOTS;
    let l = &list.list;
    // SAFETY: an open list, a live sky texture settled to SRV state, and a
    // dedicated descriptor ring slot not read by any earlier list in flight.
    unsafe {
        let cpu = pass.sky_views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.sky_views.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.sky_step) as usize,
        };
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                },
            },
        };
        host.device.CreateShaderResourceView(&copy.texture, Some(&srv), at);
        l.SetDescriptorHeaps(&[Some(pass.sky_views.clone())]);
        l.SetComputeRootSignature(&pass.sky_root);
        let constants = [curve[0], curve[1], curve[2], 0.0f32];
        l.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.sky_step),
            },
        );
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetPipelineState(&pass.sky);
        l.Dispatch(1, 1, 1);
        uav_barrier(l);
    }
    true
}

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`] and [`Role::Miss`].
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's except for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
    /// For [`Role::Miss`]: surface layer (`MISS_OPAQUE`, `MISS_ALPHA`, `MISS_WATER`).
    pub(crate) miss_layer: u32,
}

/// Whether `VICTORY_AMBIENT_SPECULAR_ALPHA=1` forces full alpha-layer
/// reflection replacement outdoors too (default: indoors only, fixing glowing
/// eyes and indoor glass without darkening outdoor boat wakes).
fn specular_alpha_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "1"))
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant, mode) = match (role, set(), specular()) {
        (Role::Miss, _, Some(s)) => {
            let miss_mode = match views.miss_layer {
                MISS_OPAQUE => 0u32,
                MISS_ALPHA => if specular_alpha_all() { 3u32 } else { 1u32 },
                MISS_WATER => 2u32,
                _ => return false,
            };
            (s.share, s.sky, miss_mode)
        }
        (Role::Miss, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0, 0u32),
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level), _) => (level, 0.0f32, 0u32),
        (_, Set::Constant(level), _) => (0.0, level, 1u32),
        (_, Set::Sky(scale), _) => (scale, 0.0, 2u32),
    };
    if role == Role::Miss && !KEPT.load(Ordering::Relaxed) {
        note_miss(MissNote::NotReady);
        return false;
    }
    if !runs_for(role) {
        return false;
    }
    // Log the first two dispatches per role so Resolve/Radiance/Miss/Alpha are all visible.
    static SAID: Mutex<[u8; 6]> = Mutex::new([0; 6]);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let n = &mut said[role as usize];
        if *n < 2 {
            *n += 1;
            tracing::info!(?role, size = ?views.size, level, constant, mode, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let [reflect_cap, reflect_floor] = reflect();
    let s = settle();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 20];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow_alpha(role).to_bits();
    words[9] = most().to_bits();
    words[10] = if role == Role::Alpha { alpha() } else { air() }.to_bits();
    words[11] = mode;
    words[12] = s.map_or(0.0, |v| v.jump).to_bits();
    words[13] = s.map_or(0.0, |v| v.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    words[15] = reflect_cap.to_bits();
    words[16] = reflect_floor.to_bits();
    words[17] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[18] = least().to_bits();
    if role == Role::Resolve {
        words[19] = floor().to_bits();
    }
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        // Bind the depth SRV table only for roles that actually read depth
        // (`Role::Resolve`, `Role::Miss`), matching `mandy` `f0606a74`.
        l.SetComputeRootSignature(if views.depth.is_some() { &pass.depth_root } else { &pass.root });
        l.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.image);
        l.SetComputeRootUnorderedAccessView(2, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(3, pass.points.GetGPUVirtualAddress());
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(4, depth);
        }
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air | Role::Alpha => {
                run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2))
            }
            Role::Resolve => {
                if mode == 0 {
                    run(&pass.place, 8, 9, 1);
                    // 128 * 72 = 9,216 points = 144 groups of 64 threads.
                    run(&pass.gather, 144, 1, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::Reflect => {
                run(&pass.hold, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::Miss => {
                // Only directional SH replacement (mode 0 = opaque, mode 3 = forced
                // alpha estimate) needs depth normals and SH points; mode 1 (PR #393
                // geometric-mean alpha bound) and mode 2 (water HDR shoulder) skip
                // `place` + `gather` completely to save GPU time.
                if mode == 0 || mode == 3 {
                    // The points afresh, from this frame's depth: the diffuse
                    // stand-in makes them later in the frame.
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 144, 1, 1);
                }
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse("sky"), Set::Sky(1.0));
        assert_eq!(parse("sky:1.25"), Set::Sky(1.25));
        assert_eq!(parse("sky:0"), Set::Off);
        assert_eq!(parse("sky:nan"), Set::Off);
    }

    #[test]
    fn least_floor_and_most_settings() {
        assert_eq!(parse_least(""), 0.0);
        assert_eq!(parse_least("0"), 0.0);
        assert_eq!(parse_least("x"), 0.0);
        assert_eq!(parse_least("-1"), 0.0);
        assert_eq!(parse_least(" 0.16 "), 0.16);
        assert_eq!(parse_least("99"), 4.0);
        assert_eq!(parse_floor(""), 0.0);
        assert_eq!(parse_floor("0"), 0.0);
        assert_eq!(parse_floor("0.28"), 0.28);
        assert_eq!(parse_floor("99"), 4.0);
        assert_eq!(parse_most(""), 4.0);
        assert_eq!(parse_most("2"), 2.0);
        assert_eq!(parse_most("0"), 4.0);
        assert_eq!(parse_most("nan"), 4.0);
    }

    #[test]
    fn settle_sky_and_reflect_settings() {
        assert_eq!(
            parse_settle("250,3,0.5"),
            Some(Settle { ms: 250.0, jump: 3.0, fresh: 0.5 })
        );
        assert_eq!(parse_settle("0"), None);
        assert_eq!(parse_settle("off"), None);
        assert_eq!(parse_sky_curve(""), Some([0.36, 0.05, 0.4]));
        assert_eq!(parse_sky_curve("off"), None);
        assert_eq!(parse_sky_curve("0.5,0.08,0.35"), Some([0.5, 0.08, 0.35]));
        assert_eq!(parse_reflect("", 0.75), [0.75, 0.0]);
        assert_eq!(parse_reflect("off", 0.75), [0.0, 0.0]);
        assert_eq!(parse_reflect("0", 0.75), [0.0, 0.0]);
        assert_eq!(parse_reflect("0.6,0.12", 0.75), [0.6, 0.12]);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0 }));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"..CS_UpdateHistory_1234abcd.."), Some(Role::Reflect));
        assert_eq!(role(b"..CS_SpatialFilterAlpha_08e7839f_Wrapped.."), Some(Role::Alpha));
        assert_eq!(role(b"..CS_VarianceFilterAlpha_b92710bc_Wrapped.."), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(parse_alpha(""), 0.0);
        assert_eq!(parse_alpha("0"), 0.0);
        assert_eq!(parse_alpha("4"), 4.0);
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert!(is_sky_shader(b"..ps_sky_paraboloid_reflection_00112233.."));
        assert!(!is_sky_shader(b"..ps_deferred_lighting.."));
    }

    /// All eight compute passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }

    #[test]
    fn the_colour_drops_compile() {
        for options in [[false, false, false], [true, true, true], [false, true, false]] {
            let compiled = crate::host::compile(&pass_source("RAISE", options), s!("raise"), s!("cs_5_1"));
            assert!(compiled.as_ref().is_ok_and(|code| !code.is_empty()), "{options:?}: {compiled:?}");
        }
    }

    /// Executes `place`, `gather`, `raise`, and `hold` end-to-end on the live
    /// GPU under the D3D12 Debug Layer to verify zero hardware/validation faults.
    #[test]
    fn passes_execute_cleanly_on_gpu() {
        let Some(host) = host() else {
            return;
        };
        let p = make(&host.device, |bytes| host.uav_buffer(bytes)).expect("build ambient passes");
        let w = 64u32;
        let h = 36u32;
        let make_tex = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, init: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain default-heap 2D texture creation.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, init, None, &mut res)
                    .expect("create ambient test texture");
            }
            res.expect("texture resource")
        };
        let depth_tex = make_tex(
            DXGI_FORMAT_R32_FLOAT,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        let light_tex = make_tex(
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let rad_tex = make_tex(
            DXGI_FORMAT_R11G11B10_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: shader-visible test descriptor heap + views + command list execution.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 3,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("descriptor heap");
            let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
            let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
            let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            host.device.CreateShaderResourceView(&depth_tex, Some(&srv), cpu0);
            let uav_light = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            host.device.CreateUnorderedAccessView(
                &light_tex,
                None,
                Some(&uav_light),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step },
            );
            let uav_rad = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R11G11B10_FLOAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            host.device.CreateUnorderedAccessView(
                &rad_tex,
                None,
                Some(&uav_rad),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step * 2 },
            );
            let alloc: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("command list");
            let mut words = [0u32; 20];
            for (dst, v) in words.iter_mut().zip([0.75f32, 0.0, 1.0, 0.6, 0.1, 0.45]) {
                *dst = v.to_bits();
            }
            words[6] = w;
            words[7] = h;
            words[8] = 0.25f32.to_bits();
            words[9] = 2.0f32.to_bits();
            words[10] = 0.85f32.to_bits();
            words[11] = 0;
            words[12] = 3.0f32.to_bits();
            words[13] = 0.5f32.to_bits();
            words[14] = 0.033f32.to_bits();
            words[15] = 0.75f32.to_bits();
            words[16] = 0.0f32.to_bits();
            words[17] = 1.0f32.to_bits();
            words[18] = 0.10f32.to_bits();
            words[19] = 0.28f32.to_bits();
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            // Non-depth passes (`keep`, `mean`) bind `p.root` (no SRV table).
            list.SetComputeRootSignature(&p.root);
            list.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (step * 2) as u64 });
            list.SetComputeRootUnorderedAccessView(2, p.cells.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, p.points.GetGPUVirtualAddress());
            for (pso, x, y) in [(&p.keep, 8, 9), (&p.mean, 1, 1)] {
                list.SetPipelineState(pso);
                list.Dispatch(x, y, 1);
                uav_barrier(&list);
            }
            // Depth passes (`place`, `gather`, `reflect`) bind `p.depth_root`.
            list.SetComputeRootSignature(&p.depth_root);
            list.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (step * 2) as u64 });
            list.SetComputeRootUnorderedAccessView(2, p.cells.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, p.points.GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(4, gpu0);
            for (pso, x, y) in [
                (&p.place, 8, 9),
                (&p.gather, 144, 1),
                (&p.reflect, w.div_ceil(8), h.div_ceil(8)),
            ] {
                list.SetPipelineState(pso);
                list.Dispatch(x, y, 1);
                uav_barrier(&list);
            }
            // Exercise MISS_ALPHA (mode=1) and MISS_WATER (mode=2) paths on live GPU.
            for miss_mode in [1u32, 2u32] {
                words[11] = miss_mode;
                list.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
                list.SetPipelineState(&p.reflect);
                list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                uav_barrier(&list);
            }
            words[11] = 0;
            list.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 });
            list.SetPipelineState(&p.raise);
            list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            uav_barrier(&list);
            // `hold` uses `p.root` (no depth SRV table).
            list.SetComputeRootSignature(&p.root);
            list.SetComputeRoot32BitConstants(0, 20, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 });
            list.SetComputeRootUnorderedAccessView(2, p.cells.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, p.points.GetGPUVirtualAddress());
            list.SetPipelineState(&p.hold);
            list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            uav_barrier(&list);
            list.Close().expect("close ambient test list");
            let submitted = [Some(windows::core::Interface::cast::<ID3D12CommandList>(&list).expect("cast"))];
            host.queue().ExecuteCommandLists(&submitted);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            host.queue().Signal(&fence, 1).expect("signal");
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            assert!(host.device.GetDeviceRemovedReason().is_ok(), "device removed during ambient test");
        }
    }
}
