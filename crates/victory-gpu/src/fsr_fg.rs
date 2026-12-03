//! AMD FSR 3.1 2x Frame Generation (FidelityFX SDK 2.x frame generation +
//! frame interpolation swap chain), ported from `trustno1-coder/VIctory-NVIDIA`
//! for NVIDIA Pascal / GTX 1080 Ti and any non-DLSS-FG D3D12 GPU.
//!
//! - `VICTORY_FSR_FRAMEGEN=1`: replaces the plain DXGI swap chain with
//!   FidelityFX's frame interpolation swap chain and feeds each frame's depth,
//!   motion vectors, camera parameters, and hudless base plane into `PrepareV2`
//!   so 1 interpolated frame is generated between every 2 rendered frames (2x).
//! - `VICTORY_FSR_FRAMEGEN_DIR` or `VICTORY_FIDELITYFX_DIR`: folder holding
//!   AMD's Authenticode-signed `amd_fidelityfx_loader_dx12.dll` and
//!   `amd_fidelityfx_framegeneration_dx12.dll` (if a direct `.dll` file path is
//!   given, its parent directory is used automatically).
//! - `VICTORY_FRAMEGEN_X=0` disables frame generation without tearing down the
//!   swap chain; any non-zero value (default `2`) enables 2x generation.
//!
//! Any missing DLL, invalid Authenticode signature, or refused context leaves
//! plain presentation intact with a warning in the log.

use std::ffi::{CStr, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use crate::host::HostList;

const LOADER: &str = "amd_fidelityfx_loader_dx12.dll";
const FRAMEGEN: &str = "amd_fidelityfx_framegeneration_dx12.dll";

// Structure types (ffx_api.h, ffx_framegeneration.h, ffx_api_dx12.h,
// ffx_api_framegeneration_dx12.h of FidelityFX SDK 2.x).
const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
const DISPATCH_PREPARE_V2: u64 = 0x0002_000c;
const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000e;
/// `ffxCreateContextDescFrameGenerationHudless` (a header and one format).
const CREATE_FRAMEGENERATION_HUDLESS: u64 = 0x0002_0009;
const CREATE_SWAPCHAIN_FOR_HWND_DX12: u64 = 0x0003_0006;
const CREATE_SWAPCHAIN_VERSION_DX12: u64 = 0x0003_000b;
const DISPATCH_WAIT_FOR_PRESENTS_DX12: u64 = 0x0003_0007;

/// Frame generation API versions tried in order (SDK 2.1 uses 4.0.2;
/// FidelityFX 2.0 / 4.0.1 DLLs accept 4.0.1 or default header).
const FRAMEGENERATION_VERSIONS: [u32; 2] = [(4 << 22) | 2, (4 << 22) | 1];
const SWAPCHAIN_VERSION: u32 = 4 << 22;

// Upscaler create flags (ffx_upscale.h) forwarded from the title's upscaler.
pub const FFX_DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;
pub const FFX_MOTION_VECTORS_JITTER_CANCELLATION: u32 = 1 << 2;
pub const FFX_DEPTH_INVERTED: u32 = 1 << 3;
pub const FFX_DEPTH_INFINITE: u32 = 1 << 4;

// Frame generation context creation flags (ffx_framegeneration.h).
const FG_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FG_MV_JITTER_CANCELLATION: u32 = 1 << 2;
const FG_DEPTH_INVERTED: u32 = 1 << 3;
const FG_DEPTH_INFINITE: u32 = 1 << 4;
const FG_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;

/// Dispatch flag: draws tear and pacing lines (`VICTORY_FSR_FRAMEGEN_DEBUG=1`).
const FG_DRAW_DEBUG_TEAR_LINES: u32 = 1 << 0;
const FG_DRAW_DEBUG_PACING_LINES: u32 = 1 << 4;

// Resource states and types.
const STATE_COMMON: u32 = 1 << 0;
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
const STATE_COMPUTE_READ: u32 = 1 << 2;
const STATE_PIXEL_READ: u32 = 1 << 3;
const STATE_COPY_SRC: u32 = 1 << 4;
const STATE_COPY_DEST: u32 = 1 << 5;
const STATE_RENDER_TARGET: u32 = 1 << 8;
const STATE_DEPTH_ATTACHMENT: u32 = 1 << 9;
const TYPE_TEXTURE2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
const USAGE_DEPTHTARGET: u32 = 1 << 2;
const USAGE_STENCILTARGET: u32 = 1 << 5;

const OK: u32 = 0;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Camera and motion inputs captured from each upscaler dispatch.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub view_space_to_meters: f32,
    pub frame_ms: f32,
    pub reset: bool,
    pub flags: u32,
}

#[derive(Clone)]
struct Noted {
    id: u64,
    depth: Arc<crate::resource::HostTexture>,
    motion: Arc<crate::resource::HostTexture>,
    camera: Camera,
}

pub(crate) struct Inputs {
    pub(crate) depth: (ID3D12Resource, u32),
    pub(crate) motion: (ID3D12Resource, u32),
    pub(crate) camera: Camera,
}

struct Library(*mut c_void);
// SAFETY: Win32 HMODULE kept alive for process lifetime.
unsafe impl Send for Library {}
// SAFETY: Win32 HMODULE kept alive for process lifetime.
unsafe impl Sync for Library {}

#[repr(C)]
struct Header {
    kind: u64,
    next: *mut Header,
}

impl Header {
    fn new(kind: u64) -> Self {
        Header { kind, next: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Dims {
    width: u32,
    height: u32,
}

impl From<[u32; 2]> for Dims {
    fn from([width, height]: [u32; 2]) -> Self {
        Dims { width, height }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Floats {
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ResourceDescription {
    kind: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mip_count: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: ResourceDescription,
    state: u32,
}

impl Resource {
    const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription {
            kind: 0,
            format: 0,
            width: 0,
            height: 0,
            depth: 0,
            mip_count: 0,
            flags: 0,
            usage: 0,
        },
        state: STATE_COMMON,
    };

    /// `ffxApiGetResourceDX12` of a 2D texture in D3D12 state `state`.
    fn texture(texture: &ID3D12Resource, state: u32) -> Resource {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let usage = match desc.Format {
            DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => USAGE_DEPTHTARGET,
            DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                USAGE_DEPTHTARGET | USAGE_STENCILTARGET
            }
            _ => 0,
        } | if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
            USAGE_UAV
        } else {
            0
        };
        Resource {
            resource: texture.as_raw(),
            description: ResourceDescription {
                kind: TYPE_TEXTURE2D,
                format: surface_format(desc.Format),
                width: desc.Width as u32,
                height: desc.Height,
                depth: u32::from(desc.DepthOrArraySize),
                mip_count: u32::from(desc.MipLevels),
                flags: 0,
                usage,
            },
            state: ffx_state(state),
        }
    }
}

#[repr(C)]
struct CreateSwapChainForHwnd {
    header: Header,
    swap_chain: *mut *mut c_void,
    hwnd: HWND,
    desc: *const DXGI_SWAP_CHAIN_DESC1,
    fullscreen: *const c_void,
    factory: *mut c_void,
    queue: *mut c_void,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
struct CreateFrameGeneration {
    header: Header,
    flags: u32,
    display_size: Dims,
    max_render_size: Dims,
    back_buffer_format: u32,
}

#[repr(C)]
struct CreateBackend {
    header: Header,
    device: *mut c_void,
}

type FrameGenerationCallback = unsafe extern "C" fn(params: *mut Header, user: *mut c_void) -> u32;

#[repr(C)]
struct ConfigureFrameGeneration {
    header: Header,
    swap_chain: *mut c_void,
    present_callback: *const c_void,
    present_callback_user: *mut c_void,
    frame_generation_callback: Option<FrameGenerationCallback>,
    frame_generation_callback_user: *mut c_void,
    frame_generation_enabled: bool,
    allow_async_workloads: bool,
    hudless_color: Resource,
    flags: u32,
    only_present_generated: bool,
    generation_rect: Rect,
    frame_id: u64,
}

#[repr(C)]
struct PrepareV2 {
    header: Header,
    frame_id: u64,
    flags: u32,
    command_list: *mut c_void,
    render_size: Dims,
    jitter_offset: Floats,
    motion_vector_scale: Floats,
    frame_time_delta: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
    depth: Resource,
    motion_vectors: Resource,
    camera_position: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_forward: [f32; 3],
}

type Context = *mut c_void;
type Create = unsafe extern "C" fn(context: *mut Context, desc: *mut Header, memory: *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(context: *mut Context, memory: *const c_void) -> u32;
type Configure = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;
type Dispatch = unsafe extern "C" fn(context: *mut Context, desc: *const Header) -> u32;

struct Ffx {
    _framegen: Library,
    _loader: Library,
    create: Create,
    destroy: Destroy,
    configure: Configure,
    dispatch: Dispatch,
}

static FFX: OnceLock<Ffx> = OnceLock::new();
static SWAP_CHAIN: AtomicBool = AtomicBool::new(false);
static ON: AtomicBool = AtomicBool::new(false);
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);
static PRESENTS_OFF: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static HUDLESS_GIVEN: AtomicU64 = AtomicU64::new(0);

static NEXT_UPSCALE_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
static SUBMITTED: Mutex<Option<Noted>> = Mutex::new(None);
static PRESENTED_ID: AtomicU64 = AtomicU64::new(0);
static LAST_SCENE: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
static LAST_OUTPUT: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// Records the title's latest upscaler render & output dimensions for the Stats Panel.
pub(crate) fn record_sizes(render: [u32; 2], output: [u32; 2]) {
    if render[0] > 0 && render[1] > 0 {
        LAST_SCENE[0].store(render[0], Relaxed);
        LAST_SCENE[1].store(render[1], Relaxed);
    }
    if output[0] > 0 && output[1] > 0 {
        LAST_OUTPUT[0].store(output[0], Relaxed);
        LAST_OUTPUT[1].store(output[1], Relaxed);
    }
}

pub(crate) fn last_scene() -> Option<[u32; 2]> {
    let w = LAST_SCENE[0].load(Relaxed);
    let h = LAST_SCENE[1].load(Relaxed);
    (w > 0 && h > 0).then_some([w, h])
}

pub(crate) fn last_output() -> Option<[u32; 2]> {
    let w = LAST_OUTPUT[0].load(Relaxed);
    let h = LAST_OUTPUT[1].load(Relaxed);
    (w > 0 && h > 0).then_some([w, h])
}

struct Live {
    swap_chain_context: Box<Context>,
    swap_chain: *mut c_void,
    framegen: Option<(Box<Context>, [u32; 2], [u32; 2], DXGI_FORMAT, u32, DXGI_FORMAT)>,
    frame_id: u64,
    refused: Option<([u32; 2], [u32; 2])>,
}

// SAFETY: FidelityFX contexts used under `LIVE` mutex by one thread at a time.
unsafe impl Send for Live {}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

fn live() -> std::sync::MutexGuard<'static, Option<Live>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Checks the Authenticode signature of `path` offline (AMD signs its SDK DLLs).
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32))
    }
}

/// `VICTORY_FSR_FRAMEGEN=1`.
pub(crate) fn asked_from_env() -> bool {
    std::env::var("VICTORY_FSR_FRAMEGEN").is_ok_and(|v| v.trim() == "1")
}

/// Desired frame generation multiplier (`VICTORY_FRAMEGEN_X`; default `2`
/// when `VICTORY_FSR_FRAMEGEN=1`, `0` disables generation, `3`..=`6` selects
/// HelixSR-FG multi-frame generation).
pub(crate) fn wanted_multiplier() -> u32 {
    static MULT: OnceLock<u32> = OnceLock::new();
    *MULT.get_or_init(|| match std::env::var("VICTORY_FRAMEGEN_X") {
        Ok(v) => v.trim().parse::<u32>().unwrap_or(2).min(6),
        Err(_) => 2,
    })
}

/// Whether HelixSR-FG multi-frame generation owns presentation instead of AMD's
/// 2x-only FidelityFX swapchain wrapper.
pub(crate) fn using_helixsr_fg() -> bool {
    asked_from_env() && wanted_multiplier() >= 2 && crate::helixsr_fg::loaded()
}

/// Resolves the directory containing `amd_fidelityfx_loader_dx12.dll` and
/// `amd_fidelityfx_framegeneration_dx12.dll`. Accepts either a directory or a
/// direct `.dll` path in `VICTORY_FSR_FRAMEGEN_DIR` or `VICTORY_FIDELITYFX_DIR`.
pub(crate) fn dir_from_env() -> PathBuf {
    let raw = std::env::var_os("VICTORY_FSR_FRAMEGEN_DIR")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()));
    match raw {
        Some(path) => {
            let p = PathBuf::from(path);
            if p.is_file() {
                p.parent().map(Path::to_path_buf).unwrap_or(p)
            } else {
                p
            }
        }
        None => std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|d| d.join("fidelityfx")))
            .unwrap_or_else(|| PathBuf::from("fidelityfx")),
    }
}

/// Loads Frame Generation libraries once if `VICTORY_FSR_FRAMEGEN=1` is set:
/// prefers HelixSR-FG (2x–6x Pascal multi-frame generation) when
/// `VICTORY_FRAMEGEN_X >= 3` or `VICTORY_HELIXSR_FG=1`, and falls back cleanly
/// to AMD's signed FidelityFX 2x FSR 3.1 swap chain otherwise.
pub(crate) fn init_from_env() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let mult = wanted_multiplier();
        if !asked_from_env() || mult < 2 {
            return;
        }
        if crate::helixsr_fg::init_from_env(mult) {
            tracing::info!(
                multiplier = mult,
                "Multi-Frame Generation: HelixSR-FG active ({mult}x via triple-buffered paced presenter)"
            );
            return;
        }
        let dir = dir_from_env();
        let _ = init(&dir);
    });
}

/// Loads AMD's DLLs from `dir` (signatures checked first); whether they loaded.
pub(crate) fn init(dir: &Path) -> bool {
    if FFX.get().is_some() {
        return true;
    }
    match load(dir) {
        Ok(ffx) => {
            let _ = FFX.set(ffx);
            tracing::info!(
                folder = %dir.display(),
                "FSR 3.1 frame generation (2x): AMD FidelityFX DLLs loaded (Authenticode valid)"
            );
            true
        }
        Err(why) => {
            tracing::warn!(
                folder = %dir.display(),
                "FSR 3.1 frame generation: {why}; staying off"
            );
            false
        }
    }
}

fn load(dir: &Path) -> Result<Ffx, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let open = |name: &str| -> Result<Library, String> {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(format!("{} is missing", path.display()));
        }
        verify_signature(&path)?;
        let file = wide(&path);
        // Load only from its own folder and System32.
        // SAFETY: NUL-terminated full path.
        let module = unsafe {
            LoadLibraryExW(
                file.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err(format!("{name} did not load ({})", std::io::Error::last_os_error()));
        }
        Ok(Library(module))
    };
    // Load the framegen effect DLL first by full path so the loader binds it.
    let framegen = open(FRAMEGEN)?;
    let loader = open(LOADER)?;
    let module = loader.0;
    let find = |name: &CStr| {
        // SAFETY: loaded module and NUL-terminated symbol name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{LOADER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: export matches the FidelityFX SDK 2.x C ABI signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Ffx {
        create: get!(c"ffxCreateContext", Create),
        destroy: get!(c"ffxDestroyContext", Destroy),
        configure: get!(c"ffxConfigure", Configure),
        dispatch: get!(c"ffxDispatch", Dispatch),
        _loader: loader,
        _framegen: framegen,
    })
}

/// Display label of the active host FidelityFX upscaler provider (e.g.
/// `"HLX FSR 4 (4.1.2)"` or `"FSR 3.1.6"`), shown in the window title bar.
static UPSCALER_LABEL: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

pub fn set_upscaler_name(name: &str) {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return;
    }
    let label = if trimmed.starts_with("HLX") || trimmed.starts_with("FSR") {
        trimmed.to_owned()
    } else {
        format!("FSR {trimmed}")
    };
    *UPSCALER_LABEL.lock().unwrap_or_else(|e| e.into_inner()) = Some(label);
}

pub(crate) fn upscaler_name() -> Option<String> {
    UPSCALER_LABEL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether upscaler dispatches should record depth + motion vectors for FG.
pub(crate) fn noting() -> bool {
    FFX.get().is_some() || crate::helixsr_fg::loaded()
}

/// Records depth, motion vectors, and camera parameters from an upscaler
/// dispatch before its command list is submitted; returns its unique id.
pub(crate) fn note_upscale(
    depth: Arc<crate::resource::HostTexture>,
    motion: Arc<crate::resource::HostTexture>,
    camera: Camera,
) -> u64 {
    let id = NEXT_UPSCALE_ID.fetch_add(1, Relaxed);
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    // Cap pending list so abandoned/reset lists cannot accumulate forever.
    if pending.len() >= 32 {
        pending.drain(..16);
    }
    pending.push(Noted { id, depth, motion, camera });
    id
}

/// Called in exact submission order when the command list that recorded
/// upscaling `id` is executed on the host queue.
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let noted = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        pending.iter().position(|n| n.id == id).map(|i| pending.swap_remove(i))
    };
    if let Some(noted) = noted {
        let mut latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
        if latest.as_ref().is_none_or(|l| l.id < noted.id) {
            *latest = Some(noted);
        }
    }
}

pub(crate) fn fresh_inputs() -> Option<Inputs> {
    let latest = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    let n = latest.as_ref().filter(|n| n.id > PRESENTED_ID.load(Relaxed))?;
    PRESENTED_ID.store(n.id, Relaxed);
    Some(Inputs {
        depth: (n.depth.texture.clone(), n.depth.state.load(Relaxed)),
        motion: (n.motion.texture.clone(), n.motion.state.load(Relaxed)),
        camera: n.camera,
    })
}

/// Frames shown per rendered frame: `Some(3)` (or `2..=6`) while HelixSR-FG is
/// active, or `Some(2)` while AMD FSR 3.1 FG is active.
pub(crate) fn shown_per_frame() -> Option<u32> {
    if let Some(m) = crate::helixsr_fg::active_multiplier() {
        return Some(m);
    }
    (SWAP_CHAIN.load(Relaxed) && ON.load(Relaxed)).then_some(2)
}

/// Short backend name for the Stats Panel & window caption.
pub(crate) fn panel_fg_label() -> &'static str {
    if crate::helixsr_fg::active_multiplier().is_some() {
        "HELIXSR FG"
    } else {
        "FSR 3.1 FG"
    }
}

/// Creates FidelityFX's frame interpolation swap chain wrapping DXGI for `hwnd`
/// on `queue`; returns `None` to fall back to standard DXGI swap chain.
pub(crate) fn swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    let ffx = FFX.get()?;
    let mut made: *mut c_void = std::ptr::null_mut();
    let mut version = Version {
        header: Header::new(CREATE_SWAPCHAIN_VERSION_DX12),
        version: SWAPCHAIN_VERSION,
    };
    let mut create = CreateSwapChainForHwnd {
        header: Header::new(CREATE_SWAPCHAIN_FOR_HWND_DX12),
        swap_chain: &mut made,
        hwnd,
        desc,
        fullscreen: std::ptr::null(),
        factory: factory.as_raw(),
        queue: queue.as_raw(),
    };
    create.header.next = (&raw mut version).cast();
    let mut context: Box<Context> = Box::new(std::ptr::null_mut());
    // SAFETY: filled descriptions live through the call.
    let mut code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    if code != OK || made.is_null() {
        // Fallback: retry without explicit swapchain version header (some 2.x loaders reject older/newer pins).
        create.header.next = std::ptr::null_mut();
        made = std::ptr::null_mut();
        *context = std::ptr::null_mut();
        // SAFETY: filled description lives through the call.
        code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
    }
    if code != OK || made.is_null() {
        tracing::warn!(
            code,
            "FSR 3.1 frame generation: FidelityFX did not make the swap chain; falling back to plain DXGI"
        );
        return None;
    }
    // SAFETY: FidelityFX hands us an owning IDXGISwapChain4 reference.
    let swap_chain = unsafe { IDXGISwapChain4::from_raw(made) };
    let swap_chain = match swap_chain.cast::<IDXGISwapChain3>() {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "FSR 3.1 frame generation: swap chain has no IDXGISwapChain3");
            return None;
        }
    };
    *live() = Some(Live {
        swap_chain_context: context,
        swap_chain: swap_chain.as_raw(),
        framegen: None,
        frame_id: 0,
        refused: None,
    });
    SWAP_CHAIN.store(true, Release);
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        "FSR 3.1 frame generation: FidelityFX frame interpolation swap chain active"
    );
    Some(swap_chain)
}

/// Tears down the frame generation context before `ResizeBuffers`.
pub(crate) fn resizing() {
    let Some(ffx) = FFX.get() else { return };
    let mut guard = live();
    if let Some(live) = guard.as_mut()
        && retire(ffx, live)
    {
        tracing::info!("FSR 3.1 frame generation: context retired for swap chain resize");
    }
}

fn retire(ffx: &Ffx, live: &mut Live) -> bool {
    let Some((mut context, ..)) = live.framegen.take() else {
        return false;
    };
    live.frame_id += 1;
    let mut off = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: live.swap_chain,
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: None,
        frame_generation_callback_user: std::ptr::null_mut(),
        frame_generation_enabled: false,
        allow_async_workloads: false,
        hudless_color: Resource::NONE,
        flags: 0,
        only_present_generated: false,
        generation_rect: Rect::default(),
        frame_id: live.frame_id,
    };
    let mut wait = Header::new(DISPATCH_WAIT_FOR_PRESENTS_DX12);
    // SAFETY: our live contexts and filled descriptions.
    unsafe {
        (ffx.configure)(&mut *context, (&raw mut off).cast());
        (ffx.dispatch)(&mut *live.swap_chain_context, &raw mut wait);
        (ffx.destroy)(&mut *context, std::ptr::null());
    }
    live.refused = None;
    ON.store(false, Relaxed);
    true
}

unsafe extern "C" fn generate(params: *mut Header, user: *mut c_void) -> u32 {
    let Some(ffx) = FFX.get() else { return 1 };
    // SAFETY: `user` is the boxed FG context named in `ConfigureFrameGeneration`.
    unsafe { (ffx.dispatch)(user.cast(), params) }
}

/// Records `PrepareV2` into `copy` (the last list before `Present`) and
/// configures FidelityFX frame generation for this present.
pub(crate) fn before_present(
    device: &ID3D12Device,
    swap_chain: &IDXGISwapChain3,
    copy: &HostList,
    size: [u32; 2],
    format: DXGI_FORMAT,
    base: (&ID3D12Resource, u32),
    two_planes: bool,
) {
    if !SWAP_CHAIN.load(Acquire) {
        return;
    }
    let Some(ffx) = FFX.get() else { return };
    // On Series S two-plane present, `base` is already the hudless scene color.
    // Pass it only when its dimensions match the back buffer (FidelityFX
    // compares pixel-by-pixel to separate UI from scene motion).
    let hudless_enabled = std::env::var("VICTORY_FRAMEGEN_HUDLESS").map_or(true, |v| v.trim() != "0");
    let hudless: Option<(ID3D12Resource, u32)> = (two_planes && hudless_enabled)
        .then(|| (base.0.clone(), base.1))
        .filter(|(t, _)| {
            // SAFETY: live texture.
            let desc = unsafe { t.GetDesc() };
            let same = [desc.Width as u32, desc.Height] == size;
            if !same {
                once!(
                    info,
                    hudless = ?[desc.Width as u32, desc.Height],
                    back_buffer = ?size,
                    "FSR 3.1 frame generation: window size differs from base plane; hudless UI separation active in 1080p fullscreen (F11)"
                );
            }
            same
        });
    let hudless_format = hudless.as_ref().map_or(DXGI_FORMAT_UNKNOWN, |(t, _)| {
        // SAFETY: live texture.
        unsafe { t.GetDesc() }.Format
    });
    let mut guard = live();
    let Some(live) = guard.as_mut() else { return };
    let line = crate::queue::line_on();
    if !line {
        once!(
            warn,
            "FSR 3.1 frame generation: requires VICTORY_ASYNC_SUBMIT=1; staying off"
        );
    }
    let wanted = wanted_multiplier() != 0 && line;
    let fresh = if wanted { fresh_inputs() } else { None };
    if let Some(inputs) = &fresh {
        let render = inputs.camera.render;
        let made_for = live
            .framegen
            .as_ref()
            .map(|(_, s, r, f, flags, h)| (*s, *r, *f, *flags, *h));
        let flags = create_flags(&inputs.camera, format);
        let stale = made_for.is_some_and(|(s, r, f, fl, h)| {
            s != size
                || r[0] < render[0]
                || r[1] < render[1]
                || f != format
                || fl != flags
                || (hudless_format != DXGI_FORMAT_UNKNOWN && h != hudless_format)
        });
        if stale {
            crate::host::settle_now(crate::host::WHY_SYNC);
            retire(ffx, live);
            tracing::info!(
                display = ?size,
                max_render = ?render,
                "FSR 3.1 frame generation: recreating context for new dimensions/format"
            );
        }
        if live.framegen.is_none() && live.refused != Some((size, render)) {
            match create_context(ffx, device, size, render, format, flags, hudless_format) {
                Some(context) => {
                    tracing::info!(
                        display = ?size,
                        max_render = ?render,
                        format = format.0,
                        hudless_format = hudless_format.0,
                        flags = format_args!("{flags:#x}"),
                        "FSR 3.1 frame generation: context created"
                    );
                    live.framegen = Some((context, size, render, format, flags, hudless_format));
                    live.refused = None;
                }
                None => live.refused = Some((size, render)),
            }
        }
    }
    let Some((context, ..)) = live.framegen.as_mut() else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
        return;
    };
    live.frame_id += 1;
    let frame_id = live.frame_id;
    let debug = debug_flags();
    let mut prepared = false;
    if let Some(inputs) = &fresh {
        // Keep depth & motion textures alive while this present list executes on the GPU.
        copy.keep(&inputs.depth.0);
        copy.keep(&inputs.motion.0);
        let camera = inputs.camera;
        let depth = Resource::texture(&inputs.depth.0, inputs.depth.1);
        let motion = Resource::texture(&inputs.motion.0, inputs.motion.1);
        let meters = if camera.view_space_to_meters.is_finite() && camera.view_space_to_meters > 0.0 {
            camera.view_space_to_meters
        } else {
            1.0
        };
        let frame_ms = if camera.frame_ms.is_finite() && camera.frame_ms > 0.0 {
            camera.frame_ms
        } else {
            16.667
        };
        let mut prepare = PrepareV2 {
            header: Header::new(DISPATCH_PREPARE_V2),
            frame_id,
            flags: debug,
            command_list: copy.list.as_raw(),
            render_size: camera.render.into(),
            jitter_offset: Floats { x: camera.jitter[0], y: camera.jitter[1] },
            motion_vector_scale: Floats { x: camera.motion_scale[0], y: camera.motion_scale[1] },
            frame_time_delta: frame_ms,
            reset: camera.reset,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov_angle_vertical: camera.fov_y,
            view_space_to_meters_factor: meters,
            depth,
            motion_vectors: motion,
            camera_position: [0.0; 3],
            camera_up: [0.0, 1.0, 0.0],
            camera_right: [1.0, 0.0, 0.0],
            camera_forward: [0.0, 0.0, 1.0],
        };
        // SAFETY: live context, open list, and live depth/motion textures in tracked states.
        let code = unsafe { (ffx.dispatch)(&mut **context, (&raw mut prepare).cast()) };
        if code == OK {
            prepared = true;
            once!(
                info,
                render = ?camera.render,
                output = ?camera.output,
                back_buffer = ?size,
                depth_state = format_args!("{:#x}", inputs.depth.1),
                motion_state = format_args!("{:#x}", inputs.motion.1),
                near = camera.near,
                far = camera.far,
                fov = camera.fov_y,
                jitter = ?camera.jitter,
                mvec_scale = ?camera.motion_scale,
                frame_ms,
                "FSR 3.1 frame generation: first frame prepared (2x active)"
            );
        } else {
            FAILED.fetch_add(1, Relaxed);
            once!(warn, code, "FSR 3.1 frame generation: PrepareV2 dispatch failed");
        }
    }
    let on = prepared && wanted;
    if let (Some((texture, _)), true) = (&hudless, on) {
        copy.keep(texture);
    }
    let mut configure = ConfigureFrameGeneration {
        header: Header::new(CONFIGURE_FRAMEGENERATION),
        swap_chain: swap_chain.as_raw(),
        present_callback: std::ptr::null(),
        present_callback_user: std::ptr::null_mut(),
        frame_generation_callback: Some(generate),
        frame_generation_callback_user: (&raw mut **context).cast(),
        frame_generation_enabled: on,
        allow_async_workloads: false,
        hudless_color: match (&hudless, on) {
            (Some((texture, state)), true) => Resource::texture(texture, *state),
            _ => Resource::NONE,
        },
        flags: debug,
        only_present_generated: false,
        generation_rect: Rect {
            left: 0,
            top: 0,
            width: size[0] as i32,
            height: size[1] as i32,
        },
        frame_id,
    };
    // SAFETY: live context and filled configuration struct.
    let code = unsafe { (ffx.configure)(&mut **context, (&raw mut configure).cast()) };
    if code != OK {
        once!(warn, code, "FSR 3.1 frame generation: ConfigureFrameGeneration failed");
    }
    let on = on && code == OK;
    if ON.swap(on, Relaxed) != on {
        tracing::info!(on, frame_id, "FSR 3.1 frame generation state changed");
    }
    if on {
        PRESENTS_ON.fetch_add(1, Relaxed);
        if hudless.is_some() {
            HUDLESS_GIVEN.fetch_add(1, Relaxed);
            once!(info, two_planes, "FSR 3.1 frame generation: hudless UI separation active");
        }
    } else {
        PRESENTS_OFF.fetch_add(1, Relaxed);
    }
}

fn create_context(
    ffx: &Ffx,
    device: &ID3D12Device,
    size: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    flags: u32,
    hudless_format: DXGI_FORMAT,
) -> Option<Box<Context>> {
    let mut backend = CreateBackend {
        header: Header::new(CREATE_BACKEND_DX12),
        device: device.as_raw(),
    };
    let mut hudless = Version {
        header: Header::new(CREATE_FRAMEGENERATION_HUDLESS),
        version: surface_format(hudless_format),
    };
    let has_hudless = hudless_format != DXGI_FORMAT_UNKNOWN && hudless_format != format;
    if has_hudless {
        hudless.header.next = (&raw mut backend).cast();
    }
    let after_version: *mut Header = if has_hudless {
        (&raw mut hudless).cast()
    } else {
        (&raw mut backend).cast()
    };
    let mut create = CreateFrameGeneration {
        header: Header::new(CREATE_FRAMEGENERATION),
        flags,
        display_size: size.into(),
        max_render_size: render.into(),
        back_buffer_format: surface_format(format),
    };
    let mut last_code = 0u32;
    for candidate in [Some(FRAMEGENERATION_VERSIONS[0]), Some(FRAMEGENERATION_VERSIONS[1]), None] {
        let mut version = Version {
            header: Header::new(CREATE_FRAMEGENERATION_VERSION),
            version: candidate.unwrap_or(0),
        };
        if candidate.is_some() {
            version.header.next = after_version;
            create.header.next = (&raw mut version).cast();
        } else {
            create.header.next = after_version;
        }
        let mut context: Box<Context> = Box::new(std::ptr::null_mut());
        // SAFETY: filled descriptions live through the call.
        let code = unsafe { (ffx.create)(&mut *context, (&raw mut create).cast(), std::ptr::null()) };
        if code == OK && !context.is_null() {
            return Some(context);
        }
        last_code = code;
    }
    tracing::warn!(
        code = last_code,
        display = ?size,
        max_render = ?render,
        format = format.0,
        "FSR 3.1 frame generation: context creation failed; presents stay plain"
    );
    None
}

fn create_flags(camera: &Camera, format: DXGI_FORMAT) -> u32 {
    let mut flags = 0;
    if camera.flags & FFX_DISPLAY_RESOLUTION_MOTION_VECTORS != 0 {
        flags |= FG_DISPLAY_RESOLUTION_MV;
    }
    if camera.flags & FFX_MOTION_VECTORS_JITTER_CANCELLATION != 0 {
        flags |= FG_MV_JITTER_CANCELLATION;
    }
    if camera.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= FG_DEPTH_INVERTED;
    }
    if camera.flags & FFX_DEPTH_INFINITE != 0 {
        flags |= FG_DEPTH_INFINITE;
    }
    if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= FG_HIGH_DYNAMIC_RANGE;
    }
    flags
}

fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        if std::env::var("VICTORY_FSR_FRAMEGEN_DEBUG").is_ok_and(|v| v.trim() == "1") {
            FG_DRAW_DEBUG_TEAR_LINES | FG_DRAW_DEBUG_PACING_LINES
        } else {
            0
        }
    })
}

fn ffx_state(state: u32) -> u32 {
    let s = D3D12_RESOURCE_STATES(state as i32);
    if s == D3D12_RESOURCE_STATE_COMMON {
        return STATE_COMMON;
    }
    let mut out = 0;
    if s.contains(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        out |= STATE_UNORDERED_ACCESS;
    }
    if s.contains(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
        out |= STATE_COMPUTE_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
        out |= STATE_PIXEL_READ;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_SOURCE) {
        out |= STATE_COPY_SRC;
    }
    if s.contains(D3D12_RESOURCE_STATE_COPY_DEST) {
        out |= STATE_COPY_DEST;
    }
    if s.contains(D3D12_RESOURCE_STATE_RENDER_TARGET) {
        out |= STATE_RENDER_TARGET;
    }
    if s.contains(D3D12_RESOURCE_STATE_DEPTH_WRITE) || s.contains(D3D12_RESOURCE_STATE_DEPTH_READ) {
        out |= STATE_DEPTH_ATTACHMENT;
    }
    if out == 0 { STATE_COMMON } else { out }
}

fn surface_format(format: DXGI_FORMAT) -> u32 {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_R8_UINT | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT => 7,
        DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_D16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

/// Telemetry counters logged every ~10 seconds when the FG swap chain is live.
pub(crate) fn line_counts() -> Option<(u64, u64, u64, u64)> {
    static LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let due = LINES.fetch_add(1, Relaxed) % 10 == 9;
    (SWAP_CHAIN.load(Relaxed) && due).then(|| {
        (
            PRESENTS_ON.swap(0, Relaxed),
            PRESENTS_OFF.swap(0, Relaxed),
            FAILED.swap(0, Relaxed),
            HUDLESS_GIVEN.swap(0, Relaxed),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_headers() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(size_of::<ResourceDescription>(), 32);
        assert_eq!(size_of::<Resource>(), 48);
        assert_eq!(size_of::<CreateFrameGeneration>(), 40);
        assert_eq!(size_of::<CreateSwapChainForHwnd>(), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, hudless_color), 64);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, generation_rect), 120);
        assert_eq!(std::mem::offset_of!(ConfigureFrameGeneration, frame_id), 136);
        assert_eq!(size_of::<ConfigureFrameGeneration>(), 144);
        assert_eq!(std::mem::offset_of!(PrepareV2, command_list), 32);
        assert_eq!(std::mem::offset_of!(PrepareV2, frame_time_delta), 64);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_near), 72);
        assert_eq!(std::mem::offset_of!(PrepareV2, depth), 88);
        assert_eq!(std::mem::offset_of!(PrepareV2, camera_position), 184);
        assert_eq!(size_of::<PrepareV2>(), 232);
    }

    #[test]
    fn states_and_formats() {
        assert_eq!(ffx_state(0), STATE_COMMON);
        assert_eq!(ffx_state(0x8), STATE_UNORDERED_ACCESS);
        assert_eq!(ffx_state(0xC0), STATE_COMPUTE_READ | STATE_PIXEL_READ);
        assert_eq!(ffx_state(0x20), STATE_DEPTH_ATTACHMENT);
        assert_eq!(surface_format(DXGI_FORMAT_R8G8B8A8_UNORM), 10);
        assert_eq!(surface_format(DXGI_FORMAT_R10G10B10A2_UNORM), 17);
        assert_eq!(surface_format(DXGI_FORMAT_R32_TYPELESS), 37);
    }

    /// Live-GPU verification against AMD's signed FidelityFX SDK 2.x DLLs when
    /// present on the system: verifies Authenticode check, swap chain creation,
    /// FG context creation, PrepareV2 dispatch, ConfigureFrameGeneration, and
    /// clean teardown under the D3D12 Debug Layer.
    #[test]
    fn live_amd_dll_creates_swapchain_and_framegen_context() {
        let Some(raw) = std::env::var_os("VICTORY_FSR_FRAMEGEN_DIR")
            .or_else(|| std::env::var_os("VICTORY_FIDELITYFX_DIR"))
            .filter(|v| !v.is_empty())
        else {
            return;
        };
        let path = PathBuf::from(raw);
        let dir = if path.is_file() {
            path.parent().unwrap_or(path.as_path())
        } else {
            path.as_path()
        };
        if !dir.join(LOADER).is_file() || !dir.join(FRAMEGEN).is_file() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        assert!(init(dir), "signed AMD FidelityFX DLLs should load");
        let ffx = FFX.get().expect("FFX loaded");

        // Create a temporary hidden top-level window for the swap chain.
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
        };
        use windows::core::w;
        // SAFETY: plain hidden window + DXGI factory + D3D12 texture/list creation.
        unsafe {
            let hwnd = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!("victory-fsr-fg-test"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                320,
                180,
                None,
                None,
                None,
                None,
            )
            .expect("create hidden test hwnd");
            let factory: IDXGIFactory2 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("dxgi factory");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 320,
                Height: 180,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let sc = swap_chain(&factory, host.queue(), hwnd, &desc)
                .expect("FidelityFX frame interpolation swap chain");
            let flags = FG_DEPTH_INVERTED | FG_DEPTH_INFINITE;
            let mut ctx = create_context(
                ffx,
                &host.device,
                [320, 180],
                [320, 180],
                DXGI_FORMAT_R8G8B8A8_UNORM,
                flags,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            )
            .expect("FidelityFX frame generation context");

            let make_tex = |fmt: DXGI_FORMAT, init_state: D3D12_RESOURCE_STATES| {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let td = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 320,
                    Height: 180,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: fmt,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &td, init_state, None, &mut r)
                    .expect("create test texture");
                r.expect("texture")
            };
            let depth = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let mv = make_tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let alloc: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("command list");
            let mut prepare = PrepareV2 {
                header: Header::new(DISPATCH_PREPARE_V2),
                frame_id: 1,
                flags: 0,
                command_list: list.as_raw(),
                render_size: Dims { width: 320, height: 180 },
                jitter_offset: Floats { x: 0.0, y: 0.0 },
                motion_vector_scale: Floats { x: 320.0, y: 180.0 },
                frame_time_delta: 16.667,
                reset: true,
                camera_near: 0.1,
                camera_far: 1000.0,
                camera_fov_angle_vertical: 1.0,
                view_space_to_meters_factor: 1.0,
                depth: Resource::texture(&depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32),
                motion_vectors: Resource::texture(&mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32),
                camera_position: [0.0; 3],
                camera_up: [0.0, 1.0, 0.0],
                camera_right: [1.0, 0.0, 0.0],
                camera_forward: [0.0, 0.0, 1.0],
            };
            let pcode = (ffx.dispatch)(&mut *ctx, (&raw mut prepare).cast());
            assert_eq!(pcode, OK, "PrepareV2 dispatch should succeed");
            let mut cfg = ConfigureFrameGeneration {
                header: Header::new(CONFIGURE_FRAMEGENERATION),
                swap_chain: sc.as_raw(),
                present_callback: std::ptr::null(),
                present_callback_user: std::ptr::null_mut(),
                frame_generation_callback: Some(generate),
                frame_generation_callback_user: (&raw mut *ctx).cast(),
                frame_generation_enabled: true,
                allow_async_workloads: false,
                hudless_color: Resource::NONE,
                flags: 0,
                only_present_generated: false,
                generation_rect: Rect { left: 0, top: 0, width: 320, height: 180 },
                frame_id: 1,
            };
            let ccode = (ffx.configure)(&mut *ctx, (&raw mut cfg).cast());
            assert_eq!(ccode, OK, "ConfigureFrameGeneration should succeed");
            list.Close().expect("close list");
            let cmd = [Some(list.cast::<ID3D12CommandList>().expect("cast"))];
            host.queue().ExecuteCommandLists(&cmd);
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            host.queue().Signal(&fence, 1).expect("signal");
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }

            // Disable FG cleanly and destroy contexts before dropping the test swap chain.
            cfg.frame_generation_enabled = false;
            cfg.frame_generation_callback = None;
            cfg.frame_id = 2;
            let _ = (ffx.configure)(&mut *ctx, (&raw mut cfg).cast());
            if let Some(mut state) = live().take() {
                let mut wait = Header::new(DISPATCH_WAIT_FOR_PRESENTS_DX12);
                let _ = (ffx.dispatch)(&mut *state.swap_chain_context, &raw mut wait);
                let _ = (ffx.destroy)(&mut *ctx, std::ptr::null());
                let _ = (ffx.destroy)(&mut *state.swap_chain_context, std::ptr::null());
            } else {
                let _ = (ffx.destroy)(&mut *ctx, std::ptr::null());
            }
            SWAP_CHAIN.store(false, Release);
            drop(sc);
            let _ = DestroyWindow(hwnd);
            assert!(
                host.device.GetDeviceRemovedReason().is_ok(),
                "device removed during FSR 3.1 FG live test"
            );
        }
    }
}
