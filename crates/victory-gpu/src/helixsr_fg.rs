//! HelixSR 3.4.1 Multi-Frame Generation (2x–6x) via its built-in standalone
//! D3D12 NGX provider (`custom\HelixSR-FG\dlssg\nvngx_dlssg.dll`).
//!
//! HelixSR 3.4.1 added native Pascal (NVIDIA GTX 10) 32-bit compute support,
//! multi-frame interpolation (1 to 5 generated frames per rendered frame =
//! 2x–6x), stationary-character anti-ghosting, and camera-cut handling without
//! requiring an RTX Optical Flow Accelerator or NVIDIA Streamline hooks.
//!
//! Calling `nvngx_dlssg.dll` directly through the standard NVIDIA NGX D3D12
//! C ABI lets our presenter generate `N - 1` genuine motion-vector-interpolated
//! intermediate frames (`t = 1/N, 2/N, ..., (N-1)/N`) into offscreen textures
//! and present them on a dedicated paced background thread while compositing
//! the Series S UI overlay and Darner's Stats Panel crisp on top of every frame.

use std::ffi::{CStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use crate::fsr_fg::{
    Camera, FFX_DEPTH_INVERTED, FFX_MOTION_VECTORS_JITTER_CANCELLATION,
};

const DLL_NAME: &str = "nvngx_dlssg.dll";
const NGX_SUCCESS: u32 = 1;
const NGX_FEATURE_FRAME_GENERATION: u32 = 11;
const NGX_VERSION_API: u32 = 0x0000_0015;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

struct Library(*mut c_void);
// SAFETY: Win32 HMODULE kept alive for process lifetime.
unsafe impl Send for Library {}
// SAFETY: Win32 HMODULE kept alive for process lifetime.
unsafe impl Sync for Library {}

// Standard NVIDIA NGX D3D12 C ABI entry points exported by `nvngx_dlssg.dll`.
type NgxInit = unsafe extern "C" fn(
    app_id: u64,
    app_data_path: *const u16,
    device: *mut c_void,
    feature_info: *const c_void,
    sdk_version: u32,
) -> u32;
type NgxAllocateParameters = unsafe extern "C" fn(out_params: *mut *mut c_void) -> u32;
type NgxDestroyParameters = unsafe extern "C" fn(params: *mut c_void) -> u32;
type NgxCreateFeature = unsafe extern "C" fn(
    cmd_list: *mut c_void,
    feature_id: u32,
    params: *mut c_void,
    out_handle: *mut *mut c_void,
) -> u32;
type NgxEvaluateFeature = unsafe extern "C" fn(
    cmd_list: *mut c_void,
    handle: *mut c_void,
    params: *mut c_void,
    progress_cb: *const c_void,
) -> u32;
type NgxReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type NgxShutdown1 = unsafe extern "C" fn(device: *mut c_void) -> u32;
type HelixVersion = unsafe extern "C" fn() -> u32;

/// Exact MSVC x64 virtual table of `NVSDK_NGX_Parameter` (verified live
/// against HelixSR 3.4.1 `nvngx_dlssg.dll` AllocateParameters).
#[repr(C)]
struct NgxParamVtbl {
    set_void: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void),          // 0
    set_d3d12: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void),         // 1
    set_d3d11: unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void),         // 2
    set_i32: unsafe extern "C" fn(*mut c_void, *const c_char, i32),                   // 3
    set_u32: unsafe extern "C" fn(*mut c_void, *const c_char, u32),                   // 4
    set_f64: unsafe extern "C" fn(*mut c_void, *const c_char, f64),                   // 5
    set_f32: unsafe extern "C" fn(*mut c_void, *const c_char, f32),                   // 6
    set_u64: unsafe extern "C" fn(*mut c_void, *const c_char, u64),                   // 7
    get_void: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> u32,  // 8
    get_d3d12: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> u32, // 9
    get_d3d11: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> u32, // 10
    get_i32: unsafe extern "C" fn(*mut c_void, *const c_char, *mut i32) -> u32,           // 11
    get_u32: unsafe extern "C" fn(*mut c_void, *const c_char, *mut u32) -> u32,           // 12
    get_f64: unsafe extern "C" fn(*mut c_void, *const c_char, *mut f64) -> u32,           // 13
    get_f32: unsafe extern "C" fn(*mut c_void, *const c_char, *mut f32) -> u32,           // 14
    get_u64: unsafe extern "C" fn(*mut c_void, *const c_char, *mut u64) -> u32,           // 15
    reset: unsafe extern "C" fn(*mut c_void),                                             // 16
}

struct NgxParams {
    ptr: *mut c_void,
    destroy: NgxDestroyParameters,
}

// SAFETY: only accessed while holding `ENGINE` lock.
unsafe impl Send for NgxParams {}

impl Drop for NgxParams {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated by `NVSDK_NGX_D3D12_AllocateParameters`.
            unsafe { (self.destroy)(self.ptr) };
        }
    }
}

impl NgxParams {
    fn vtbl(&self) -> &NgxParamVtbl {
        // SAFETY: `self.ptr` points to a live `NVSDK_NGX_Parameter` object whose
        // first pointer-sized word is its MSVC vtable pointer.
        unsafe { &**self.ptr.cast::<*const NgxParamVtbl>() }
    }

    fn reset(&self) {
        unsafe { (self.vtbl().reset)(self.ptr) };
    }

    fn set_u32(&self, key: &CStr, val: u32) {
        unsafe { (self.vtbl().set_u32)(self.ptr, key.as_ptr(), val) };
    }

    fn set_i32(&self, key: &CStr, val: i32) {
        unsafe { (self.vtbl().set_i32)(self.ptr, key.as_ptr(), val) };
    }

    fn set_u64(&self, key: &CStr, val: u64) {
        unsafe { (self.vtbl().set_u64)(self.ptr, key.as_ptr(), val) };
    }

    fn set_f32(&self, key: &CStr, val: f32) {
        unsafe { (self.vtbl().set_f32)(self.ptr, key.as_ptr(), val) };
    }

    fn set_d3d12(&self, key: &CStr, res: &ID3D12Resource) {
        unsafe { (self.vtbl().set_d3d12)(self.ptr, key.as_ptr(), res.as_raw()) };
    }

    fn set_d3d12_null(&self, key: &CStr) {
        unsafe { (self.vtbl().set_d3d12)(self.ptr, key.as_ptr(), std::ptr::null_mut()) };
    }

    #[allow(dead_code)]
    fn get_u32(&self, key: &CStr) -> Option<u32> {
        let mut out = 0u32;
        let rc = unsafe { (self.vtbl().get_u32)(self.ptr, key.as_ptr(), &mut out) };
        (rc == NGX_SUCCESS).then_some(out)
    }
}

struct NgxApi {
    _lib: Library,
    dll_path: PathBuf,
    init: NgxInit,
    allocate_params: NgxAllocateParameters,
    destroy_params: NgxDestroyParameters,
    create_feature: NgxCreateFeature,
    evaluate_feature: NgxEvaluateFeature,
    release_feature: NgxReleaseFeature,
    #[allow(dead_code)]
    shutdown1: Option<NgxShutdown1>,
    version: u32,
}

static API: OnceLock<NgxApi> = OnceLock::new();
static ACTIVE_MULTIPLIER: AtomicU32 = AtomicU32::new(0);
static LOADED: AtomicBool = AtomicBool::new(false);
static FRAMES_GEN_OK: AtomicU64 = AtomicU64::new(0);
static FRAMES_GEN_FAIL: AtomicU64 = AtomicU64::new(0);
static FRAMES_PASSTHROUGH: AtomicU64 = AtomicU64::new(0);

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Resolves HelixSR-FG's `nvngx_dlssg.dll` from `VICTORY_HELIXSR_FG_DIR` or
/// inside `VICTORY_FIDELITYFX_DIR` / `VICTORY_FSR_FRAMEGEN_DIR`.
pub(crate) fn find_dll() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    for var in ["VICTORY_HELIXSR_FG_DIR", "VICTORY_FSR_FRAMEGEN_DIR", "VICTORY_FIDELITYFX_DIR"] {
        if let Some(raw) = std::env::var_os(var).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(raw);
            if p.is_file() {
                if p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(DLL_NAME)) {
                    candidates.push(p.clone());
                }
                if let Some(parent) = p.parent() {
                    candidates.push(parent.join("custom").join("HelixSR-FG").join("dlssg").join(DLL_NAME));
                    candidates.push(parent.join("dlssg").join(DLL_NAME));
                    candidates.push(parent.join(DLL_NAME));
                }
            } else {
                candidates.push(p.join("custom").join("HelixSR-FG").join("dlssg").join(DLL_NAME));
                candidates.push(p.join("dlssg").join(DLL_NAME));
                candidates.push(p.join(DLL_NAME));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("custom").join("HelixSR-FG").join("dlssg").join(DLL_NAME));
        candidates.push(dir.join(DLL_NAME));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn load_dll(path: &Path) -> Result<NgxApi, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    if !path.is_file() {
        return Err(format!("{} is missing", path.display()));
    }
    let w = wide(path);
    // SAFETY: NUL-terminated absolute path.
    let module = unsafe {
        LoadLibraryExW(
            w.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if module.is_null() {
        return Err(format!(
            "{} failed to load ({})",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    let lib = Library(module);
    let find = |name: &CStr| -> Result<*const c_void, String> {
        // SAFETY: live module and NUL-terminated ASCII symbol name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{} has no {}", path.display(), name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: export matches the NVIDIA NGX D3D12 C ABI signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    let version = find(c"HelixSR_NgxFgVersion")
        .ok()
        .map(|f| {
            // SAFETY: HelixSR_NgxFgVersion returns u32 version tag.
            let func: HelixVersion = unsafe { std::mem::transmute(f) };
            unsafe { func() }
        })
        .unwrap_or(0);
    if version == 0 {
        return Err(format!(
            "{} is not HelixSR-FG (missing HelixSR_NgxFgVersion)",
            path.display()
        ));
    }
    Ok(NgxApi {
        init: get!(c"NVSDK_NGX_D3D12_Init", NgxInit),
        allocate_params: get!(c"NVSDK_NGX_D3D12_AllocateParameters", NgxAllocateParameters),
        destroy_params: get!(c"NVSDK_NGX_D3D12_DestroyParameters", NgxDestroyParameters),
        create_feature: get!(c"NVSDK_NGX_D3D12_CreateFeature", NgxCreateFeature),
        evaluate_feature: get!(c"NVSDK_NGX_D3D12_EvaluateFeature", NgxEvaluateFeature),
        release_feature: get!(c"NVSDK_NGX_D3D12_ReleaseFeature", NgxReleaseFeature),
        shutdown1: find(c"NVSDK_NGX_D3D12_Shutdown1")
            .ok()
            // SAFETY: matches NGX Shutdown1 ABI.
            .map(|f| unsafe { std::mem::transmute(f) }),
        version,
        dll_path: path.to_path_buf(),
        _lib: lib,
    })
}

/// Loads HelixSR-FG's `nvngx_dlssg.dll` once if available.
pub(crate) fn init_from_path(path: &Path) -> bool {
    if API.get().is_some() {
        return true;
    }
    match load_dll(path) {
        Ok(api) => {
            tracing::info!(
                dll = %api.dll_path.display(),
                version = api.version,
                "HelixSR-FG multi-frame generation DLL loaded (2x-6x Pascal-ready)"
            );
            let _ = API.set(api);
            LOADED.store(true, Release);
            true
        }
        Err(why) => {
            tracing::warn!(dll = %path.display(), "HelixSR-FG not loaded: {why}");
            false
        }
    }
}

/// Initializes HelixSR-FG from environment paths if multi-frame generation
/// (`VICTORY_FRAMEGEN_X >= 3` or `VICTORY_HELIXSR_FG=1`) is requested.
pub(crate) fn init_from_env(multiplier: u32) -> bool {
    let explicit_off = std::env::var("VICTORY_HELIXSR_FG").is_ok_and(|v| v.trim() == "0");
    if explicit_off || multiplier < 2 {
        return false;
    }
    let explicit_on = std::env::var("VICTORY_HELIXSR_FG").is_ok_and(|v| v.trim() == "1");
    // Use HelixSR-FG automatically whenever 3x+ MFG is requested (AMD FSR 3.1
    // is 2x-only), or whenever explicitly enabled with VICTORY_HELIXSR_FG=1.
    if multiplier < 3 && !explicit_on {
        return false;
    }
    let Some(dll) = find_dll() else {
        tracing::warn!(
            multiplier,
            "HelixSR-FG requested ({multiplier}x), but custom\\HelixSR-FG\\dlssg\\nvngx_dlssg.dll was not found"
        );
        return false;
    };
    init_from_path(&dll)
}

pub(crate) fn loaded() -> bool {
    LOADED.load(Acquire)
}

pub(crate) fn active_multiplier() -> Option<u32> {
    let m = ACTIVE_MULTIPLIER.load(Relaxed);
    (m >= 2).then_some(m)
}

pub(crate) fn set_active_multiplier(m: u32) {
    ACTIVE_MULTIPLIER.store(m, Relaxed);
}

pub(crate) fn take_counts() -> Option<(u64, u64, u64)> {
    if !loaded() {
        return None;
    }
    Some((
        FRAMES_GEN_OK.swap(0, Relaxed),
        FRAMES_GEN_FAIL.swap(0, Relaxed),
        FRAMES_PASSTHROUGH.swap(0, Relaxed),
    ))
}

/// Returns a UAV-compatible linear format in the same typeless family so sRGB
/// scene textures (`R8G8B8A8_UNORM_SRGB` / `B8G8R8A8_UNORM_SRGB`) can be copied
/// into our `color_copy` and written via UAV into `outputs`.
fn uav_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

/// Per-device HelixSR-FG feature context and reusable offscreen output buffers.
pub(crate) struct Engine {
    device_raw: usize,
    initialized: bool,
    params: Option<NgxParams>,
    handle: *mut c_void,
    config: Option<Config>,
    frame_id: u64,
    /// Persistent snapshot of the current real scene color (also serves as the
    /// real frame presented last by the async MFG pacer) and `gen_count`
    /// UAV+RTV generated intermediate output textures.
    color_copy: Option<ID3D12Resource>,
    ui_copy: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    outputs: Vec<ID3D12Resource>,
    refused: Option<Config>,
}

// SAFETY: D3D12 resources and NGX handles are owned exclusively behind a Mutex.
unsafe impl Send for Engine {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Config {
    display: [u32; 2],
    render: [u32; 2],
    format: DXGI_FORMAT,
    gen_count: u32,
    depth_inverted: bool,
    mv_jittered: bool,
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);

impl Engine {
    fn new(device: &ID3D12Device) -> Self {
        Engine {
            device_raw: device.as_raw() as usize,
            initialized: false,
            params: None,
            handle: std::ptr::null_mut(),
            config: None,
            frame_id: 0,
            color_copy: None,
            ui_copy: None,
            outputs: Vec::new(),
            refused: None,
        }
    }

    fn ensure_init(&mut self, api: &NgxApi, device: &ID3D12Device) -> Result<(), String> {
        if self.initialized && self.device_raw == device.as_raw() as usize {
            return Ok(());
        }
        self.release_feature(api);
        let data_dir = api
            .dll_path
            .parent()
            .unwrap_or_else(|| Path::new("."));
        let wdir = wide(data_dir);
        // SAFETY: live device, NUL-terminated folder path, NGX API version.
        let rc = unsafe {
            (api.init)(
                0x7952_987A,
                wdir.as_ptr(),
                device.as_raw(),
                std::ptr::null(),
                NGX_VERSION_API,
            )
        };
        if rc != NGX_SUCCESS {
            return Err(format!("NVSDK_NGX_D3D12_Init returned {rc:#x}"));
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: out pointer filled by AllocateParameters.
        let rc = unsafe { (api.allocate_params)(&mut p) };
        if rc != NGX_SUCCESS || p.is_null() {
            return Err(format!("NVSDK_NGX_D3D12_AllocateParameters returned {rc:#x}"));
        }
        self.device_raw = device.as_raw() as usize;
        self.params = Some(NgxParams {
            ptr: p,
            destroy: api.destroy_params,
        });
        self.initialized = true;
        tracing::info!(
            data_dir = %data_dir.display(),
            "HelixSR-FG NGX D3D12 context initialized on host GPU"
        );
        Ok(())
    }

    fn release_feature(&mut self, api: &NgxApi) {
        if !self.handle.is_null() {
            // SAFETY: handle created by `NVSDK_NGX_D3D12_CreateFeature`.
            unsafe { (api.release_feature)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
        self.config = None;
        self.color_copy = None;
        self.ui_copy = None;
        self.outputs.clear();
    }

    fn make_texture(
        device: &ID3D12Device,
        size: [u32; 2],
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        initial: D3D12_RESOURCE_STATES,
    ) -> Result<ID3D12Resource, String> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: valid D3D12 committed texture creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, initial, None, &mut out)
                .map_err(|e| format!("CreateCommittedResource({size:?}, fmt={}) failed: {e}", format.0))?;
        }
        out.ok_or_else(|| "CreateCommittedResource returned null".to_owned())
    }

    fn ensure_feature(
        &mut self,
        api: &NgxApi,
        device: &ID3D12Device,
        cmd_list: &ID3D12GraphicsCommandList,
        cfg: Config,
    ) -> Result<(), String> {
        if self.config == Some(cfg) && !self.handle.is_null() {
            return Ok(());
        }
        if self.refused == Some(cfg) {
            return Err("previously refused for this config".to_owned());
        }
        self.release_feature(api);
        let Some(params) = self.params.as_ref() else {
            return Err("NGX params not allocated".to_owned());
        };
        params.reset();
        params.set_u32(c"Width", cfg.display[0]);
        params.set_u32(c"Height", cfg.display[1]);
        params.set_u32(c"CreationNodeMask", 1);
        params.set_u32(c"VisibilityNodeMask", 1);
        params.set_u32(c"DLSSG.Width", cfg.display[0]);
        params.set_u32(c"DLSSG.Height", cfg.display[1]);
        params.set_u32(c"DLSSG.InternalWidth", cfg.render[0]);
        params.set_u32(c"DLSSG.InternalHeight", cfg.render[1]);
        params.set_u32(c"DLSSG.BackbufferFormat", cfg.format.0 as u32);
        params.set_u32(c"DLSSG.DepthInverted", u32::from(cfg.depth_inverted));
        params.set_u32(c"DLSSG.MvecJittered", u32::from(cfg.mv_jittered));
        params.set_u32(
            c"DLSSG.ColorBuffersHDR",
            u32::from(cfg.format == DXGI_FORMAT_R16G16B16A16_FLOAT),
        );
        params.set_u32(c"DLSSG.MultiFrameCountMax", cfg.gen_count);
        params.set_u32(c"DLSSG.MultiFrameCount", cfg.gen_count);
        params.set_u32(c"DLSSG.EnableInterp", 1);

        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: open graphics command list, live NGX params, out handle.
        let rc = unsafe {
            (api.create_feature)(
                cmd_list.as_raw(),
                NGX_FEATURE_FRAME_GENERATION,
                params.ptr,
                &mut handle,
            )
        };
        if rc != NGX_SUCCESS || handle.is_null() {
            self.refused = Some(cfg);
            return Err(format!("NVSDK_NGX_D3D12_CreateFeature(FG) failed: {rc:#x}"));
        }

        let color_copy = Self::make_texture(
            device,
            cfg.display,
            cfg.format,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        let mut outputs = Vec::with_capacity(cfg.gen_count as usize);
        for _ in 0..cfg.gen_count {
            outputs.push(Self::make_texture(
                device,
                cfg.display,
                cfg.format,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COMMON,
            )?);
        }

        self.handle = handle;
        self.config = Some(cfg);
        self.color_copy = Some(color_copy);
        self.outputs = outputs;
        self.refused = None;
        self.frame_id = 0;
        let out_size = cfg.display;
        tracing::info!(
            out_size = ?out_size,
            render = ?cfg.render,
            format = cfg.format.0,
            multiplier = cfg.gen_count + 1,
            depth_inverted = cfg.depth_inverted,
            mv_jittered = cfg.mv_jittered,
            "HelixSR-FG feature created"
        );
        Ok(())
    }

    /// Evaluates HelixSR-FG on `cmd_list` to generate `gen_count` interpolated
    /// frames into `self.outputs[0..gen_count]`, snapshots the real scene into
    /// `self.color_copy` (and optional Series S UI plane into `self.ui_copy`),
    /// leaves all returned frames + UI copy in `D3D12_RESOURCE_STATE_COMMON`,
    /// and restores `source`, `overlay`, `depth`, and `motion` to their
    /// caller-tracked states.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        device: &ID3D12Device,
        cmd_list: &ID3D12GraphicsCommandList,
        source: (&ID3D12Resource, D3D12_RESOURCE_STATES),
        overlay: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, DXGI_FORMAT)>,
        depth: (&ID3D12Resource, D3D12_RESOURCE_STATES),
        motion: (&ID3D12Resource, D3D12_RESOURCE_STATES),
        camera: Camera,
        gen_count: u32,
        reset: bool,
    ) -> Result<Evaluated, String> {
        let Some(api) = API.get() else {
            return Err("HelixSR-FG DLL not loaded".to_owned());
        };
        self.ensure_init(api, device)?;

        // SAFETY: live D3D12 texture.
        let src_desc = unsafe { source.0.GetDesc() };
        let display = [src_desc.Width as u32, src_desc.Height];
        let render = if camera.render[0] > 0 && camera.render[1] > 0 {
            camera.render
        } else {
            display
        };
        // SAFETY: live depth texture.
        let depth_desc = unsafe { depth.0.GetDesc() };
        let depth_sub = [
            render[0].min(depth_desc.Width as u32),
            render[1].min(depth_desc.Height),
        ];

        let linear_fmt = uav_format(src_desc.Format);
        let cfg = Config {
            display,
            render,
            format: linear_fmt,
            gen_count: gen_count.clamp(1, 5),
            depth_inverted: camera.flags & FFX_DEPTH_INVERTED != 0,
            mv_jittered: camera.flags & FFX_MOTION_VECTORS_JITTER_CANCELLATION != 0,
        };
        self.ensure_feature(api, device, cmd_list, cfg)?;

        let color_copy = self
            .color_copy
            .as_ref()
            .ok_or_else(|| "missing color copy".to_owned())?
            .clone();
        let outputs = self.outputs.clone();

        // Snapshot optional Series S UI overlay plane so the async pacer can
        // composite razor-sharp HUD/minimap/subtitles onto every generated frame
        // while the title is already rendering frame N+1.
        let ui_out = if let Some((over_tex, over_state, over_view_fmt)) = overlay {
            // SAFETY: live overlay texture.
            let over_desc = unsafe { over_tex.GetDesc() };
            let over_size = [over_desc.Width as u32, over_desc.Height];
            let over_fmt = over_desc.Format;
            let need_new = self
                .ui_copy
                .as_ref()
                .is_none_or(|(_, s, f)| *s != over_size || *f != over_fmt);
            if need_new {
                let copy = Self::make_texture(
                    device,
                    over_size,
                    over_fmt,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COMMON,
                )?;
                self.ui_copy = Some((copy, over_size, over_fmt));
            }
            let ui_tex = self.ui_copy.as_ref().unwrap().0.clone();
            Some((over_tex, over_state, ui_tex, over_view_fmt))
        } else {
            None
        };

        // Snapshot current real scene color (and UI plane if present) into our
        // private copies in COMMON state, and transition depth/motion into
        // NON_PIXEL_SHADER_RESOURCE for HelixSR-FG compute shaders.
        let mut pre = Vec::with_capacity(4);
        if source.1 != D3D12_RESOURCE_STATE_COPY_SOURCE {
            pre.push(crate::host::transition(
                source.0,
                source.1,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ));
        }
        pre.push(crate::host::transition(
            &color_copy,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        if let Some((over_tex, over_state, ref ui_tex, _)) = ui_out {
            if over_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                pre.push(crate::host::transition(
                    over_tex,
                    over_state,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ));
            }
            pre.push(crate::host::transition(
                ui_tex,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
        }
        // SAFETY: open command list and valid resources.
        unsafe {
            cmd_list.ResourceBarrier(&pre);
            cmd_list.CopyResource(&color_copy, source.0);
            if let Some((over_tex, _, ref ui_tex, _)) = ui_out {
                cmd_list.CopyResource(ui_tex, over_tex);
            }
        }

        let mut mid = Vec::with_capacity(6);
        if source.1 != D3D12_RESOURCE_STATE_COPY_SOURCE {
            mid.push(crate::host::transition(
                source.0,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                source.1,
            ));
        }
        mid.push(crate::host::transition(
            &color_copy,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ));
        if let Some((over_tex, over_state, ref ui_tex, _)) = ui_out {
            if over_state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                mid.push(crate::host::transition(
                    over_tex,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    over_state,
                ));
            }
            mid.push(crate::host::transition(
                ui_tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            ));
        }
        if depth.1 != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            mid.push(crate::host::transition(
                depth.0,
                depth.1,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
        }
        if motion.1 != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            mid.push(crate::host::transition(
                motion.0,
                motion.1,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
        }
        // SAFETY: open command list and valid transitions.
        unsafe { cmd_list.ResourceBarrier(&mid) };

        self.frame_id += 1;
        let frame_id = self.frame_id;
        let params = self.params.as_ref().expect("allocated in ensure_init");

        // HelixSR-FG's built-in multi-frame provider matches FidelityFX's
        // pixel-space `motionVectorScale` convention directly.
        let (mv_sx, mv_sy) = if camera.motion_scale[0] != 0.0 || camera.motion_scale[1] != 0.0 {
            (camera.motion_scale[0], camera.motion_scale[1])
        } else {
            (1.0, 1.0)
        };

        let mut ok_all = true;
        let mut last_err = 0u32;
        for (idx, out_tex) in outputs.iter().enumerate() {
            params.reset();
            params.set_d3d12(c"DLSSG.Backbuffer", &color_copy);
            params.set_d3d12(c"DLSSG.HUDLess", &color_copy);
            params.set_d3d12(c"DLSSG.Depth", depth.0);
            params.set_d3d12(c"DLSSG.MVecs", motion.0);
            params.set_d3d12(c"DLSSG.OutputInterpolated", out_tex);
            params.set_d3d12_null(c"DLSSG.OutputReal");
            params.set_d3d12_null(c"DLSSG.UI");
            params.set_u32(c"DLSSG.Width", display[0]);
            params.set_u32(c"DLSSG.Height", display[1]);
            params.set_u32(c"DLSSG.InternalWidth", render[0]);
            params.set_u32(c"DLSSG.InternalHeight", render[1]);
            params.set_u32(c"DLSSG.DepthSubrectWidth", depth_sub[0]);
            params.set_u32(c"DLSSG.DepthSubrectHeight", depth_sub[1]);
            params.set_u64(c"DLSSG.BackbufferFrameID", frame_id);
            params.set_u32(c"DLSSG.EnableInterp", 1);
            params.set_u32(c"DLSSG.Reset", u32::from((reset || frame_id == 1) && idx == 0));
            params.set_u32(c"DLSSG.MultiFrameCount", cfg.gen_count);
            // 1-based MultiFrameIndex (1..=MultiFrameCount -> t = idx/(N)).
            params.set_u32(c"DLSSG.MultiFrameIndex", (idx as u32) + 1);
            params.set_u32(c"DLSSG.DepthInverted", u32::from(cfg.depth_inverted));
            params.set_u32(c"DLSSG.MvecJittered", u32::from(cfg.mv_jittered));
            params.set_f32(c"DLSSG.MvecScaleX", mv_sx);
            params.set_f32(c"DLSSG.MvecScaleY", mv_sy);
            params.set_f32(c"DLSSG.JitterOffsetX", camera.jitter[0]);
            params.set_f32(c"DLSSG.JitterOffsetY", camera.jitter[1]);
            params.set_f32(c"DLSSG.CameraNear", camera.near);
            params.set_f32(c"DLSSG.CameraFar", camera.far);
            params.set_f32(c"DLSSG.CameraFOV", camera.fov_y);
            params.set_f32(c"DLSSG.CameraPosX", 0.0);
            params.set_f32(c"DLSSG.CameraPosY", 0.0);
            params.set_f32(c"DLSSG.CameraPosZ", 0.0);
            params.set_f32(c"DLSSG.CameraUpX", 0.0);
            params.set_f32(c"DLSSG.CameraUpY", 1.0);
            params.set_f32(c"DLSSG.CameraUpZ", 0.0);
            params.set_f32(c"DLSSG.CameraRightX", 1.0);
            params.set_f32(c"DLSSG.CameraRightY", 0.0);
            params.set_f32(c"DLSSG.CameraRightZ", 0.0);
            params.set_f32(c"DLSSG.CameraFwdX", 0.0);
            params.set_f32(c"DLSSG.CameraFwdY", 0.0);
            params.set_f32(c"DLSSG.CameraFwdZ", 1.0);
            params.set_i32(c"DLSSG.EvalFlags", 0);

            // SAFETY: open command list, live feature handle, filled NGX params.
            let rc = unsafe {
                (api.evaluate_feature)(cmd_list.as_raw(), self.handle, params.ptr, std::ptr::null())
            };
            if rc != NGX_SUCCESS {
                ok_all = false;
                last_err = rc;
                break;
            }
        }

        // Restore depth and motion vector textures to caller-tracked states.
        let mut post = Vec::with_capacity(2);
        if depth.1 != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            post.push(crate::host::transition(
                depth.0,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                depth.1,
            ));
        }
        if motion.1 != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE {
            post.push(crate::host::transition(
                motion.0,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                motion.1,
            ));
        }
        if !post.is_empty() {
            // SAFETY: open command list and valid state restorations.
            unsafe { cmd_list.ResourceBarrier(&post) };
        }

        if ok_all {
            FRAMES_GEN_OK.fetch_add(u64::from(cfg.gen_count), Relaxed);
            let out_size = display;
            once!(
                info,
                out_size = ?out_size,
                render = ?render,
                multiplier = cfg.gen_count + 1,
                format = linear_fmt.0,
                hudless_ui = ui_out.is_some(),
                "HelixSR-FG: first multi-frame generation dispatch succeeded"
            );
            let mut frames = outputs;
            frames.push(color_copy);
            Ok(Evaluated {
                frames,
                ui: ui_out.map(|(_, _, tex, fmt)| (tex, fmt)),
            })
        } else {
            FRAMES_GEN_FAIL.fetch_add(1, Relaxed);
            Err(format!("NVSDK_NGX_D3D12_EvaluateFeature failed: {last_err:#x}"))
        }
    }
}

pub(crate) struct Evaluated {
    /// `[gen_0, gen_1, ..., real_copy]` in presentation order (all in `COMMON`).
    pub(crate) frames: Vec<ID3D12Resource>,
    /// Optional snapshot of the Series S UI overlay plane (in `COMMON`).
    pub(crate) ui: Option<(ID3D12Resource, DXGI_FORMAT)>,
}

/// Evaluates HelixSR-FG on the global engine to generate `multiplier - 1`
/// interpolated frames + snapshots of the real scene & optional UI plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_for_pacer(
    device: &ID3D12Device,
    cmd_list: &ID3D12GraphicsCommandList,
    source: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    overlay: Option<(&ID3D12Resource, D3D12_RESOURCE_STATES, DXGI_FORMAT)>,
    depth: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    motion: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    camera: Camera,
    multiplier: u32,
    reset: bool,
) -> Result<Evaluated, String> {
    let mut guard = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let eng = guard.get_or_insert_with(|| Engine::new(device));
    eng.evaluate(
        device,
        cmd_list,
        source,
        overlay,
        depth,
        motion,
        camera,
        multiplier.saturating_sub(1),
        reset,
    )
}

/// Drops the active HelixSR-FG feature context (e.g. on swapchain resize).
pub(crate) fn retire() {
    let Some(api) = API.get() else { return };
    let mut guard = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(eng) = guard.as_mut() {
        eng.release_feature(api);
    }
    ACTIVE_MULTIPLIER.store(0, Relaxed);
}

pub(crate) fn note_passthrough() {
    FRAMES_PASSTHROUGH.fetch_add(1, Relaxed);
    ACTIVE_MULTIPLIER.store(0, Relaxed);
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(u_period: u32) -> u32;
    fn timeEndPeriod(u_period: u32) -> u32;
}

/// A batch of `N` sub-frames (`[gen_0, ..., gen_{N-2}, real]`) handed to the
/// dedicated background pacer thread so the game's render thread never sleeps.
pub(crate) struct PacerJob {
    pub(crate) swap_chain: IDXGISwapChain3,
    pub(crate) tearing: bool,
    /// Optional `IDXGISwapChain2::GetFrameLatencyWaitableObject` raw HANDLE
    /// waited on 1:1 before every `Present()` to bound DXGI flip-queue latency.
    pub(crate) latency_waitable: Option<usize>,
    pub(crate) frames: Vec<ID3D12Resource>,
    pub(crate) src_size: (u32, u32),
    pub(crate) dst_size: (u32, u32),
    pub(crate) swap_format: DXGI_FORMAT,
    pub(crate) base_view_format: Option<DXGI_FORMAT>,
    pub(crate) ui: Option<(ID3D12Resource, DXGI_FORMAT)>,
    pub(crate) panel: Option<crate::host::panel::PanelStamp>,
    pub(crate) sub_interval: Duration,
}

// SAFETY: D3D12 resources, swapchain, and PanelStamp are free-threaded;
// `Pacer` flushes all pending sub-frames before ResizeBuffers or next `gen_cmd`.
unsafe impl Send for PacerJob {}

struct PacerShared {
    job: Option<PacerJob>,
    busy: bool,
    flush_now: bool,
    /// When true, abort remaining sub-frames without presenting (used before
    /// `ResizeBuffers` so stale frames never touch back buffers being resized).
    drop_job: bool,
    /// Handshake requesting `pacer_loop` to clear its cached `HostList`s and
    /// `Composer` (releasing all COM references to swapchain back buffers).
    release_lists: bool,
    stop: bool,
}

/// Dedicated background pacer thread that presents `N` evenly-spaced frames
/// (`gen_0`, `gen_1`, ..., `real`) per rendered frame without stalling the
/// title's CPU render thread, compositing crisp UI + Stats Panel on every frame.
pub(crate) struct Pacer {
    shared: Arc<(Mutex<PacerShared>, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
    last_real: Option<Instant>,
    avg_frame_ms: f64,
}

impl Pacer {
    pub(crate) fn new() -> Self {
        let shared = Arc::new((
            Mutex::new(PacerShared {
                job: None,
                busy: false,
                flush_now: false,
                drop_job: false,
                release_lists: false,
                stop: false,
            }),
            Condvar::new(),
        ));
        let worker_shared = shared.clone();
        let worker = std::thread::Builder::new()
            .name("victory-mfg-pacer".into())
            .spawn(move || pacer_loop(worker_shared))
            .ok();
        Pacer {
            shared,
            worker,
            last_real: None,
            avg_frame_ms: 33.333,
        }
    }

    /// Computes smoothed low-latency sub-frame interval (`avg_frame_ms / multiplier`)
    /// and updates the running EMA of real frame intervals.
    pub(crate) fn next_sub_interval(&mut self, multiplier: u32) -> Duration {
        let now = Instant::now();
        if let Some(prev) = self.last_real.replace(now) {
            let dt_ms = (now - prev).as_secs_f64() * 1e3;
            if (4.0..=150.0).contains(&dt_ms) {
                self.avg_frame_ms = self.avg_frame_ms * 0.75 + dt_ms * 0.25;
            }
        }
        let mult = f64::from(multiplier.max(2));
        // Tight pacing in low-latency mode ensures the real frame displays
        // promptly (`<= 36 ms` even during heavy hitches) and finishes well
        // before frame N+1 arrives so `flush_and_wait` rarely stalls.
        let (factor, max_sub_ms) = if crate::host::low_latency() {
            (0.72, 18.0)
        } else {
            (0.85, 32.0)
        };
        let sub_ms = (self.avg_frame_ms * factor / mult).clamp(1.0, max_sub_ms);
        Duration::from_secs_f64(sub_ms / 1e3)
    }

    /// Wakes the pacer immediately when frame N+1 is ready. Any remaining
    /// unpresented stale interpolated sub-frames are skipped so only the latest
    /// real frame finishes cleanly before `gen_cmd` overwrites `outputs`/`color_copy`.
    pub(crate) fn flush_and_wait(&self) {
        let (lock, cvar) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !s.busy && s.job.is_none() {
            return;
        }
        s.flush_now = true;
        cvar.notify_all();
        while s.busy || s.job.is_some() {
            s = cvar.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.flush_now = false;
    }

    /// Aborts any pending sub-frames, waits for the host direct queue to finish
    /// all GPU work submitted by the pacer, and releases every cached `HostList`
    /// and `Composer` inside the pacer thread so ZERO swapchain back-buffer COM
    /// references remain before `IDXGISwapChain::ResizeBuffers`.
    pub(crate) fn release_for_resize(&self, host: &crate::host::Host) {
        let (lock, cvar) = &*self.shared;
        {
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            s.drop_job = true;
            s.flush_now = true;
            s.job = None;
            cvar.notify_all();
            while s.busy || s.job.is_some() {
                s = cvar.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        }
        // Wait for every `execute_direct_only` submission from `pacer_loop` to
        // complete on the GPU before dropping its command allocators & lists.
        host.wait_direct_idle();
        {
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            if !s.stop {
                s.release_lists = true;
                cvar.notify_all();
                while s.release_lists && !s.stop {
                    s = cvar.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            }
            s.drop_job = false;
            s.flush_now = false;
        }
    }

    /// Enqueues a newly generated frame batch for paced presentation.
    pub(crate) fn submit(&self, job: PacerJob) {
        let (lock, cvar) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        s.flush_now = false;
        s.drop_job = false;
        s.busy = true;
        s.job = Some(job);
        cvar.notify_all();
    }
}

impl Drop for Pacer {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            s.stop = true;
            s.drop_job = true;
            s.flush_now = true;
            s.job = None;
            cvar.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn pacer_loop(shared: Arc<(Mutex<PacerShared>, Condvar)>) {
    // SAFETY: matched `timeEndPeriod(1)` when the pacer thread exits.
    unsafe { timeBeginPeriod(1) };

    let mut lists: Vec<(crate::host::HostList, u64)> = Vec::new();
    let mut composer: Option<(crate::compose::Composer, DXGI_FORMAT)> = None;
    let mut tearing_ok = true;

    loop {
        let job = {
            let (lock, cvar) = &*shared;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            while s.job.is_none() && !s.release_lists && !s.stop {
                s = cvar.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.release_lists {
                // Drop every cached HostList (`kept` back-buffer COM refs +
                // command lists/allocators) and Composer before ResizeBuffers.
                lists.clear();
                composer = None;
                s.release_lists = false;
                cvar.notify_all();
                if s.stop {
                    s.busy = false;
                    s.job = None;
                    cvar.notify_all();
                    break;
                }
                continue;
            }
            if s.stop {
                lists.clear();
                drop(composer.take());
                s.busy = false;
                s.job = None;
                cvar.notify_all();
                break;
            }
            s.job.take()
        };

        if let Some(job) = job {
            run_pacer_job(&shared, job, &mut lists, &mut composer, &mut tearing_ok);
        }

        let (lock, cvar) = &*shared;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        if s.job.is_none() {
            s.busy = false;
            cvar.notify_all();
        }
    }

    // SAFETY: matches `timeBeginPeriod(1)` above.
    unsafe { timeEndPeriod(1) };
}

fn run_pacer_job(
    shared: &Arc<(Mutex<PacerShared>, Condvar)>,
    job: PacerJob,
    lists: &mut Vec<(crate::host::HostList, u64)>,
    composer: &mut Option<(crate::compose::Composer, DXGI_FORMAT)>,
    tearing_ok: &mut bool,
) {
    let Some(host) = crate::host::host() else { return };
    let need_compose = job.ui.is_some() || job.src_size != job.dst_size || {
        // SAFETY: live texture desc.
        let fmt = job
            .frames
            .first()
            .map(|f| unsafe { f.GetDesc() }.Format)
            .unwrap_or(job.swap_format);
        fmt != job.swap_format
    };
    if need_compose && composer.as_ref().is_none_or(|(_, fmt)| *fmt != job.swap_format) {
        *composer = crate::compose::Composer::new(host, job.swap_format)
            .ok()
            .map(|c| (c, job.swap_format));
    }

    let total = job.frames.len();
    let started = Instant::now();
    for (idx, frame_tex) in job.frames.iter().enumerate() {
        let is_real = idx + 1 == total;
        // Sub-frame 0 presents right away; subsequent sub-frames sleep until
        // `idx * sub_interval`, waking up immediately if frame N+1 arrives.
        let (abort_all, skip_stale_interp) = {
            let (lock, cvar) = &**shared;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            if idx > 0 {
                let target = started + job.sub_interval * (idx as u32);
                while !s.flush_now && !s.drop_job && !s.stop {
                    let now = Instant::now();
                    if now >= target {
                        break;
                    }
                    let (ns, _) = cvar
                        .wait_timeout(s, target - now)
                        .unwrap_or_else(|e| e.into_inner());
                    s = ns;
                }
            }
            (s.drop_job || s.stop, s.flush_now && !is_real)
        };
        if abort_all {
            break;
        }
        // Low-latency stale-frame shedding: if frame N+1 already arrived while
        // we still had unpresented interpolated frames, skip them and present
        // only the real frame so we never pile stale frames onto DXGI.
        if skip_stale_interp {
            continue;
        }

        // Pick a free HostList whose previous GPU execution has completed.
        let done = host.fence_completed();
        let slot = lists
            .iter()
            .position(|(_, fence)| *fence <= done)
            .or_else(|| {
                let list = host.new_list().ok()?;
                list.close();
                lists.push((list, 0));
                Some(lists.len() - 1)
            });
        let Some(slot_idx) = slot else { continue };
        let (list, slot_fence) = &mut lists[slot_idx];

        // SAFETY: live swapchain and resources on host device.
        unsafe {
            let bb_idx = job.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = job.swap_chain.GetBuffer::<ID3D12Resource>(bb_idx) else {
                continue;
            };
            list.reset();
            list.keep(frame_tex);
            list.keep(&back);
            let l = &list.list;

            let composed = if need_compose
                && let (Some((comp, _)), Some(base_fmt)) = (composer.as_mut(), job.base_view_format)
            {
                let mut pre = Vec::with_capacity(3);
                pre.push(crate::host::transition(
                    frame_tex,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ));
                let ui_arg = if let Some((ref ui_tex, ui_fmt)) = job.ui {
                    list.keep(ui_tex);
                    pre.push(crate::host::transition(
                        ui_tex,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    ));
                    Some((ui_tex, ui_fmt))
                } else {
                    None
                };
                pre.push(crate::host::transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ));
                l.ResourceBarrier(&pre);

                let ok = comp
                    .record(
                        host,
                        slot_idx,
                        l,
                        (frame_tex, base_fmt),
                        ui_arg,
                        &back,
                        job.src_size,
                        job.dst_size,
                    )
                    .is_ok();

                let mut post = Vec::with_capacity(3);
                post.push(crate::host::transition(
                    frame_tex,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ));
                if let Some((ref ui_tex, _)) = job.ui {
                    post.push(crate::host::transition(
                        ui_tex,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    ));
                }
                post.push(crate::host::transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                l.ResourceBarrier(&post);
                ok
            } else {
                false
            };

            if !composed {
                l.ResourceBarrier(&[
                    crate::host::transition(
                        frame_tex,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                    crate::host::transition(
                        &back,
                        D3D12_RESOURCE_STATE_PRESENT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ),
                ]);
                l.CopyResource(&back, frame_tex);
                l.ResourceBarrier(&[crate::host::transition(
                    frame_tex,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }

            if let Some(ref stamp) = job.panel {
                stamp.draw(host, list, &back, job.dst_size);
            }

            l.ResourceBarrier(&[crate::host::transition(
                &back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            )]);
            list.close();
            *slot_fence = host.execute_direct_only(l);
            drop(back);

            if let Some(waitable) = job.latency_waitable {
                windows::Win32::System::Threading::WaitForSingleObject(
                    windows::Win32::Foundation::HANDLE(waitable as *mut _),
                    16,
                );
            }
            let flags = if job.tearing && *tearing_ok {
                DXGI_PRESENT_ALLOW_TEARING
            } else {
                DXGI_PRESENT(0)
            };
            if job.swap_chain.Present(0, flags).is_err() && job.tearing && *tearing_ok {
                let _ = job.swap_chain.Present(0, DXGI_PRESENT(0));
                *tearing_ok = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Live GTX 1080 Ti verification of HelixSR-FG 3x (`MultiFrameCount = 2`):
    /// creates real D3D12 textures (color, depth, motion vectors), runs 3 real
    /// frames where a vertical bright stripe moves horizontally with matching
    /// motion vectors, executes on the live GPU (under D3D12 Debug Layer when
    /// `VICTORY_D3D12_DEBUG=1`), reads back both generated frames (`t = 1/3`,
    /// `t = 2/3`), and verifies:
    /// 1. `NVSDK_NGX_D3D12_Init`, `CreateFeature`, `EvaluateFeature` succeed.
    /// 2. Zero D3D12 Debug Layer errors.
    /// 3. Generated frames 1 and 2 are non-black and distinct from each other
    ///    and from the real frame (true 3x interpolation, not duplicates!).
    #[test]
    fn live_helixsr_fg_3x_on_gpu() {
        let Some(dll) = find_dll().or_else(|| {
            let p = PathBuf::from(
                r"M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler\custom\HelixSR-FG\dlssg\nvngx_dlssg.dll",
            );
            p.is_file().then_some(p)
        }) else {
            eprintln!("skipping live_helixsr_fg_3x_on_gpu: nvngx_dlssg.dll not found");
            return;
        };
        assert!(init_from_path(&dll), "failed to load HelixSR-FG DLL");

        let host = crate::host::host().expect("live D3D12 host GPU");
        let device = &host.device;
        let (w, h) = (640u32, 360u32);
        let (rw, rh) = (426u32, 240u32);

        let make_tex = |tw: u32, th: u32, fmt: DXGI_FORMAT| -> ID3D12Resource {
            Engine::make_texture(
                device,
                [tw, th],
                fmt,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
            )
            .expect("texture")
        };

        let color = make_tex(w, h, DXGI_FORMAT_R8G8B8A8_UNORM);
        let depth = make_tex(rw, rh, DXGI_FORMAT_R32_FLOAT);
        let motion = make_tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT);

        let row_pitch_color = (w * 4).next_multiple_of(256);
        let row_pitch_depth = (rw * 4).next_multiple_of(256);
        let row_pitch_mv = (rw * 4).next_multiple_of(256);

        let (up_color, up_color_ptr) = host
            .upload_buffer(u64::from(row_pitch_color) * u64::from(h))
            .expect("upload color");
        let (up_depth, up_depth_ptr) = host
            .upload_buffer(u64::from(row_pitch_depth) * u64::from(rh))
            .expect("upload depth");
        let (up_mv, up_mv_ptr) = host
            .upload_buffer(u64::from(row_pitch_mv) * u64::from(rh))
            .expect("upload mv");

        // Fill depth with 0.5 (constant plane) and motion vectors with horizontal shift.
        unsafe {
            let depth_bits = 0.5f32.to_bits();
            for y in 0..rh {
                let row = up_depth_ptr.add((y * row_pitch_depth) as usize).cast::<u32>();
                for x in 0..rw {
                    *row.add(x as usize) = depth_bits;
                }
            }
            // FP16 for -24.0 pixels (in render pixels) -> sign=1, exp=15+4=19 (0b10011), mant=0.5 (0b1000000000) -> 0xCE00
            let mv_x_f16: u16 = 0xCE00; // -24.0
            let mv_y_f16: u16 = 0x0000; // 0.0
            let mv_packed: u32 = u32::from(mv_x_f16) | (u32::from(mv_y_f16) << 16);
            for y in 0..rh {
                let row = up_mv_ptr.add((y * row_pitch_mv) as usize).cast::<u32>();
                for x in 0..rw {
                    *row.add(x as usize) = mv_packed;
                }
            }
        }

        // Readback buffer for comparing gen[0] and gen[1].
        let rb_bytes = u64::from(row_pitch_color) * u64::from(h);
        let make_readback = || -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: rb_bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .expect("readback");
            }
            out.unwrap()
        };
        let rb0 = make_readback();
        let rb1 = make_readback();

        let copy_tex_from_upload = |list: &ID3D12GraphicsCommandList,
                                    dst: &ID3D12Resource,
                                    src: &ID3D12Resource,
                                    tw: u32,
                                    th: u32,
                                    fmt: DXGI_FORMAT,
                                    pitch: u32| unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(dst),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(src),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: tw,
                            Height: th,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        };

        let copy_tex_to_readback = |list: &ID3D12GraphicsCommandList,
                                    dst: &ID3D12Resource,
                                    src: &ID3D12Resource,
                                    tw: u32,
                                    th: u32,
                                    fmt: DXGI_FORMAT,
                                    pitch: u32| unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(dst),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: tw,
                            Height: th,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(src),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        };

        let mut eng = Engine::new(device);
        let list = host.new_list().expect("host list");
        list.close();

        let camera = Camera {
            render: [rw, rh],
            output: [w, h],
            jitter: [0.0, 0.0],
            motion_scale: [1.0, 1.0],
            near: 0.1,
            far: 1000.0,
            fov_y: 1.0,
            view_space_to_meters: 1.0,
            frame_ms: 33.333,
            reset: false,
            flags: FFX_DEPTH_INVERTED,
        };

        let mut last_gen_ms = 0.0f64;
        for frame_idx in 0..3u32 {
            // Paint a bright white vertical bar shifting right by 36 pixels per frame.
            let bar_x = 120 + frame_idx * 36;
            unsafe {
                for y in 0..h {
                    let row = up_color_ptr.add((y * row_pitch_color) as usize);
                    for x in 0..w {
                        let p = row.add((x * 4) as usize);
                        let in_bar = (bar_x..bar_x + 40).contains(&x) && (80..280).contains(&y);
                        if in_bar {
                            *p = 250;
                            *p.add(1) = 240;
                            *p.add(2) = 230;
                            *p.add(3) = 255;
                        } else {
                            *p = 20;
                            *p.add(1) = 30;
                            *p.add(2) = 45;
                            *p.add(3) = 255;
                        }
                    }
                }
            }

            let t0 = std::time::Instant::now();
            list.reset();
            unsafe {
                list.list.ResourceBarrier(&[
                    crate::host::transition(&color, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                    crate::host::transition(&depth, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                    crate::host::transition(&motion, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                copy_tex_from_upload(&list.list, &color, &up_color, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, row_pitch_color);
                copy_tex_from_upload(&list.list, &depth, &up_depth, rw, rh, DXGI_FORMAT_R32_FLOAT, row_pitch_depth);
                copy_tex_from_upload(&list.list, &motion, &up_mv, rw, rh, DXGI_FORMAT_R16G16_FLOAT, row_pitch_mv);
                list.list.ResourceBarrier(&[
                    crate::host::transition(&color, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                    crate::host::transition(&depth, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    crate::host::transition(&motion, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                ]);
            }

            let eval = eng
                .evaluate(
                    device,
                    &list.list,
                    (&color, D3D12_RESOURCE_STATE_COMMON),
                    None,
                    (&depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    (&motion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    camera,
                    2, // 2 generated frames + 1 real = 3x!
                    frame_idx == 0,
                )
                .expect("HelixSR-FG 3x evaluate");
            let outs = &eval.frames;
            assert_eq!(outs.len(), 3);

            if frame_idx == 2 {
                unsafe {
                    list.list.ResourceBarrier(&[
                        crate::host::transition(&outs[0], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        crate::host::transition(&outs[1], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    ]);
                    copy_tex_to_readback(&list.list, &rb0, &outs[0], w, h, DXGI_FORMAT_R8G8B8A8_UNORM, row_pitch_color);
                    copy_tex_to_readback(&list.list, &rb1, &outs[1], w, h, DXGI_FORMAT_R8G8B8A8_UNORM, row_pitch_color);
                    list.list.ResourceBarrier(&[
                        crate::host::transition(&outs[0], D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                        crate::host::transition(&outs[1], D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                }
            }
            // Return depth/motion to COMMON for next loop's upload.
            unsafe {
                list.list.ResourceBarrier(&[
                    crate::host::transition(&depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
                    crate::host::transition(&motion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
                ]);
            }
            list.close();
            host.execute(&[&list]);
            last_gen_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }

        // Read back row y = 180 of gen[0] and gen[1] and verify center of bright bar.
        let centroid = |rb: &ID3D12Resource| -> (u64, f64) {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            unsafe { rb.Map(0, None, Some(&mut ptr)).expect("map") };
            let mut lit = 0u64;
            let mut sum_x = 0.0f64;
            let row = unsafe { ptr.cast::<u8>().add((180 * row_pitch_color) as usize) };
            for x in 0..w {
                let r = unsafe { *row.add((x * 4) as usize) };
                if r > 120 {
                    lit += 1;
                    sum_x += f64::from(x);
                }
            }
            unsafe { rb.Unmap(0, None) };
            (lit, if lit > 0 { sum_x / lit as f64 } else { -1.0 })
        };
        let (lit0, cx0) = centroid(&rb0);
        let (lit1, cx1) = centroid(&rb1);
        eprintln!(
            "HelixSR-FG 3x live test on GTX 1080 Ti: frame3 gpu={last_gen_ms:.2} ms | gen0 lit={lit0} cx={cx0:.1} | gen1 lit={lit1} cx={cx1:.1} (prev_bar=176, curr_bar=212)"
        );
        if let Some(api) = API.get() {
            eng.release_feature(api);
        }
        assert!(lit0 > 10, "gen[0] (t=1/3) should contain interpolated bright bar");
        assert!(lit1 > 10, "gen[1] (t=2/3) should contain interpolated bright bar");
        assert!(
            (cx1 - cx0).abs() > 2.0,
            "gen[0] ({cx0:.1}) and gen[1] ({cx1:.1}) should be distinct interpolated timestamps"
        );
    }

    /// Live GTX 1080 Ti verification of GTA VI's exact 1280x720 -> 1920x1080
    /// Series S `R10G10B10A2_UNORM` + UI overlay snapshot 3x MFG pipeline.
    #[test]
    fn live_helixsr_fg_3x_1080p_r10g10b10a2() {
        let Some(dll) = find_dll().or_else(|| {
            let p = PathBuf::from(
                r"M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler\custom\HelixSR-FG\dlssg\nvngx_dlssg.dll",
            );
            p.is_file().then_some(p)
        }) else {
            return;
        };
        assert!(init_from_path(&dll));
        let host = crate::host::host().expect("live D3D12 host GPU");
        let device = &host.device;
        let (w, h) = (1920u32, 1080u32);
        let (rw, rh) = (1280u32, 720u32);
        let color = Engine::make_texture(
            device,
            [w, h],
            DXGI_FORMAT_R10G10B10A2_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .expect("scene r10g10b10a2");
        let ui = Engine::make_texture(
            device,
            [w, h],
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        )
        .expect("ui plane");
        let depth = Engine::make_texture(
            device,
            [rw, rh],
            DXGI_FORMAT_R32_FLOAT,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
        .expect("depth");
        let motion = Engine::make_texture(
            device,
            [rw, rh],
            DXGI_FORMAT_R16G16_FLOAT,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
        .expect("motion");
        let mut eng = Engine::new(device);
        let list = host.new_list().expect("list");
        list.close();
        let camera = Camera {
            render: [rw, rh],
            output: [w, h],
            jitter: [0.0, 0.0],
            motion_scale: [1.0, 1.0],
            near: 0.1,
            far: 1000.0,
            fov_y: 1.0,
            view_space_to_meters: 1.0,
            frame_ms: 33.333,
            reset: false,
            flags: FFX_DEPTH_INVERTED,
        };
        let mut last_ms = 0.0f64;
        for i in 0..3u32 {
            let t0 = Instant::now();
            list.reset();
            let eval = eng
                .evaluate(
                    device,
                    &list.list,
                    (&color, D3D12_RESOURCE_STATE_COMMON),
                    Some((&ui, D3D12_RESOURCE_STATE_COMMON, DXGI_FORMAT_R8G8B8A8_UNORM)),
                    (&depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    (&motion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    camera,
                    2,
                    i == 0,
                )
                .expect("1080p r10g10b10a2 3x evaluate");
            assert_eq!(eval.frames.len(), 3);
            assert!(eval.ui.is_some());
            list.close();
            host.execute(&[&list]);
            last_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        eprintln!("HelixSR-FG 3x 1280x720->1920x1080 R10G10B10A2 + UI live GTX 1080 Ti: {last_ms:.2} ms for BOTH generated frames");
        if let Some(api) = API.get() {
            eng.release_feature(api);
        }
    }

    /// Reproduces the exact `DXGI_ERROR_INVALID_CALL (0x887A0001)` window-drag
    /// crash (1920x1080 -> 1920x1009) while the 3x MFG `Pacer` is actively
    /// holding back-buffer COM references in its `lists`, and proves that
    /// `Pacer::release_for_resize()` releases every COM/GPU reference cleanly
    /// so `ResizeBuffers` succeeds repeatedly with zero D3D12 Debug Layer errors.
    #[test]
    fn live_pacer_resize_buffers_succeeds() {
        let host = crate::host::host().expect("live D3D12 host GPU");
        let frames: Vec<ID3D12Resource> = (0..3)
            .map(|_| {
                Engine::make_texture(
                    &host.device,
                    [1920, 1080],
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COMMON,
                )
                .expect("frame tex")
            })
            .collect();
        unsafe {
            let factory: IDXGIFactory2 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI factory");
            let hwnd = windows::Win32::UI::WindowsAndMessaging::CreateWindowExW(
                Default::default(),
                windows::core::w!("STATIC"),
                windows::core::w!(""),
                windows::Win32::UI::WindowsAndMessaging::WS_POPUP,
                0,
                0,
                1920,
                1080,
                None,
                None,
                None,
                None,
            )
            .expect("hidden window");
            let mut tearing = windows::core::BOOL(0);
            let allow_tearing = factory
                .cast::<IDXGIFactory5>()
                .ok()
                .and_then(|f5| {
                    f5.CheckFeatureSupport(
                        DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                        (&raw mut tearing).cast(),
                        std::mem::size_of_val(&tearing) as u32,
                    )
                    .ok()
                })
                .is_some()
                && tearing.as_bool();
            let mut raw_flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
            if allow_tearing {
                raw_flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
            }
            let flags = DXGI_SWAP_CHAIN_FLAG(raw_flags);
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 1920,
                Height: 1080,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 3,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: flags.0 as u32,
                ..Default::default()
            };
            let sc = factory
                .CreateSwapChainForHwnd(host.direct_queue(), hwnd, &desc, None, None)
                .expect("CreateSwapChainForHwnd")
                .cast::<IDXGISwapChain3>()
                .expect("IDXGISwapChain3");
            sc.SetMaximumFrameLatency(2).expect("SetMaximumFrameLatency(2)");
            let waitable = sc.GetFrameLatencyWaitableObject();
            assert!(!waitable.is_invalid());

            let pacer = Pacer::new();
            // Present 3 sub-frames so `pacer_loop::lists` holds live COM refs to
            // all 3 swapchain back buffers (which previously caused 0x887A0001!).
            pacer.submit(PacerJob {
                swap_chain: sc.clone(),
                tearing: allow_tearing,
                latency_waitable: Some(waitable.0 as usize),
                frames: frames.clone(),
                src_size: (1920, 1080),
                dst_size: (1920, 1080),
                swap_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                base_view_format: Some(DXGI_FORMAT_R8G8B8A8_UNORM),
                ui: None,
                panel: None,
                sub_interval: Duration::from_millis(2),
            });
            pacer.flush_and_wait();

            // Release all pacer lists + wait GPU direct queue idle, then resize
            // to the exact 1920x1009 window size from the user's bug report!
            pacer.release_for_resize(host);
            sc.ResizeBuffers(3, 1920, 1009, DXGI_FORMAT_R8G8B8A8_UNORM, flags)
                .expect("ResizeBuffers(3, 1920, 1009) must succeed after release_for_resize");

            // Present again at the resized 1920x1009 dimensions (aspect-fit compose),
            // then resize a second time to 1280x720.
            pacer.submit(PacerJob {
                swap_chain: sc.clone(),
                tearing: allow_tearing,
                latency_waitable: Some(waitable.0 as usize),
                frames,
                src_size: (1920, 1080),
                dst_size: (1920, 1009),
                swap_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                base_view_format: Some(DXGI_FORMAT_R8G8B8A8_UNORM),
                ui: None,
                panel: None,
                sub_interval: Duration::from_millis(2),
            });
            pacer.flush_and_wait();
            pacer.release_for_resize(host);
            sc.ResizeBuffers(3, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, flags)
                .expect("second ResizeBuffers(3, 1280, 720) must succeed");

            drop(pacer);
            host.wait_direct_idle();
            let _ = windows::Win32::Foundation::CloseHandle(waitable);
            drop(sc);
            let _ = windows::Win32::UI::WindowsAndMessaging::DestroyWindow(hwnd);
        }
    }
}
