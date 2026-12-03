//! `amd_fidelityfx_loader_xbox.dll`: AMD FidelityFX's API, served by the
//! host's PC build of it on the host GPU when the user names a folder (or
//! direct DLL path) that holds one (`VICTORY_FIDELITYFX_DIR`). Without it,
//! or if it offers no upscaler for the host GPU, this module stays out of
//! the registry and the title's own console DLLs run as before.
//!
//! Both builds have the same API (the FidelityFX SDK's, MIT): five functions
//! over chains of descriptions, each starting with a type id and the next
//! one's address; contexts are opaque pointers. The console-specific parts
//! are translated: the backend description names the console device (type
//! 0x0100_0002; on PC type 2 with the host device), and a dispatch names the
//! title's command list and resources (their host list and host copies, in
//! the states the title gives, see `victory_gpu::external`). The rest passes
//! through unchanged: sizes, flags, jitter, motion-vector scale, camera
//! values, the resource descriptions, the context. Only the upscaler: other
//! effects (frame generation) are refused.
#![allow(non_snake_case)]
// Title code calls these through its import table.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use victory_gpu::object::Object;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::core::Interface;

use crate::{HleModule, hle_export};

/// The PC build's upscaler, which has the five functions itself.
const DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";

// Return codes.
const OK: u32 = 0;
const UNKNOWN_TYPE: u32 = 2;
const NO_PROVIDER: u32 = 4;
const PARAMETER: u32 = 6;

// Description types.
const CREATE_UPSCALE: u64 = 0x1_0000;
const DISPATCH_UPSCALE: u64 = 0x1_0001;
const GET_JITTER_PHASE_COUNT: u64 = 0x1_0004;
const CONSOLE_BACKEND: u64 = 0x100_0002;
const HOST_BACKEND: u64 = 2;
const GET_VERSIONS: u64 = 4;
const GET_PROVIDER_VERSION: u64 = 6;
const MEMORY_USAGE_WITH_DEVICE: u64 = 0x1_0009;

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    kind: u64,
    next: *mut Header,
}

/// An upscaler context: flags, largest render and output sizes, a message
/// callback.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    message: usize,
}

/// The backend description: a device.
#[repr(C)]
struct Backend {
    header: Header,
    device: *mut c_void,
}

/// A resource, its description (type, format, sizes, mips, flags, usage)
/// and the state it is in.
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}

/// One upscaling: the command list, then colour, depth, motion vectors,
/// exposure, reactive mask, transparency mask and output; then jitter,
/// motion-vector scale, sizes, sharpening, frame time, pre-exposure, reset,
/// camera and flags, which pass through.
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    list: *mut c_void,
    resources: [Resource; 7],
    rest: [u32; 18],
}

const _: () = assert!(size_of::<CreateUpscale>() == 0x30);
const _: () = assert!(size_of::<Resource>() == 0x30);
const _: () = assert!(size_of::<DispatchUpscale>() == 0x1b0);

/// The versions a backend offers: count in and out, ids, names.
#[repr(C)]
#[derive(Clone, Copy)]
struct GetVersions {
    header: Header,
    create_kind: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MemoryUsageWithDevice {
    header: Header,
    device: *mut c_void,
    max_render: [u32; 2],
    max_output: [u32; 2],
    flags: u32,
    usage: *mut c_void,
}

/// `ffxQueryDescUpscaleGetJitterPhaseCount` (`0x1_0004`).
#[repr(C)]
#[derive(Clone, Copy)]
struct GetJitterPhaseCount {
    header: Header,
    render_width: u32,
    display_width: u32,
    out_phase_count: *mut i32,
}

const _: () = assert!(size_of::<GetJitterPhaseCount>() == 0x20);

/// AMD FSR's Halton jitter phase count formula: `ceil(8 * (display / render)^2)`,
/// clamped to `[1, 256]` so the title's modulo/division at `+0x28f03e8` can never
/// divide by zero under custom `VICTORY_FFX_SCALE` presets (`balanced`, `0.5`, etc.).
fn fallback_jitter_phase_count(render_width: u32, display_width: u32) -> i32 {
    if render_width == 0 || display_width == 0 {
        return 16;
    }
    let ratio = f64::from(display_width) / f64::from(render_width);
    (8.0 * ratio * ratio).ceil().clamp(1.0, 256.0) as i32
}

#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const c_char,
}

type Create = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
/// Configure, query and dispatch.
type Call = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;

struct Host {
    create: Create,
    destroy: Destroy,
    configure: Call,
    query: Call,
    dispatch: Call,
    device: ID3D12Device,
}

// SAFETY: D3D12 devices are free-threaded; the rest is code.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

static HOST: OnceLock<Host> = OnceLock::new();

/// Upscaler creation flags remembered per host context handle, so FSR 3.1
/// frame generation receives exact depth/MV flags (`FFX_DEPTH_INVERTED`, etc.).
static CONTEXT_FLAGS: std::sync::Mutex<std::collections::BTreeMap<usize, u32>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Serves the title's FidelityFX calls with the PC upscaler in `dir`
/// (`VICTORY_FIDELITYFX_DIR`, either a folder holding
/// `amd_fidelityfx_upscaler_dx12.dll` or a direct path to a DLL file) if it
/// offers one for the host GPU; else the title's own DLLs run. Call once,
/// before the import registry is first used: it holds this module only when
/// serving.
pub fn use_host_dir(dir: Option<&Path>) {
    let Some(dir) = dir else {
        tracing::info!(
            "no FidelityFX folder (VICTORY_FIDELITYFX_DIR): a title's own FidelityFX DLLs run"
        );
        return;
    };
    match load(dir) {
        Ok((host, versions)) => {
            tracing::info!(folder = %dir.display(), versions, "FidelityFX: the host's upscaler serves the title's");
            let _ = HOST.set(host);
        }
        Err(why) => tracing::warn!(
            folder = %dir.display(),
            "FidelityFX: {why}; the title's own DLLs run"
        ),
    }
}

/// Whether the host's FidelityFX serves the title's.
pub(crate) fn serving() -> bool {
    HOST.get().is_some()
}

fn load(dir: &Path) -> Result<(Host, String), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    // The search flags below want a full path. Accept either a folder holding
    // `amd_fidelityfx_upscaler_dx12.dll` or a direct DLL path.
    let target = if dir.is_file() {
        dir.to_path_buf()
    } else {
        dir.join(DLL)
    };
    let path = std::path::absolute(&target).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {DLL} there"));
    }
    let dll_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| DLL.to_owned());
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // Its own folder and System32 only, never the current folder.
    let search = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    // SAFETY: a NUL-terminated path to the user's FidelityFX build.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), search) };
    if module.is_null() {
        return Err(format!(
            "{dll_name} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{dll_name} has no {}", name.to_string_lossy()))
    };
    let device = victory_gpu::external::host_device().ok_or("there is no host GPU")?;
    // SAFETY: the API's exports, with its signatures.
    let host = unsafe {
        Host {
            create: std::mem::transmute::<*const c_void, Create>(find(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, Destroy>(find(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const c_void, Call>(find(c"ffxConfigure")?),
            query: std::mem::transmute::<*const c_void, Call>(find(c"ffxQuery")?),
            dispatch: std::mem::transmute::<*const c_void, Call>(find(c"ffxDispatch")?),
            device,
        }
    };
    let versions = versions(&host)?;
    Ok((host, versions))
}

/// The upscaler versions the host DLL offers for the host GPU, by name; an
/// error if none.
fn versions(host: &Host) -> Result<String, String> {
    let mut count = 0u64;
    let mut query = GetVersions {
        header: Header {
            kind: GET_VERSIONS,
            next: null_mut(),
        },
        create_kind: CREATE_UPSCALE,
        device: host.device.as_raw(),
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a version query naming the host device.
    let code = unsafe { (host.query)(null_mut(), &mut query.header) };
    if code != OK || count == 0 {
        return Err(format!(
            "it offers no upscaler for the host GPU (code {code})"
        ));
    }
    let mut names = vec![null::<c_char>(); count as usize];
    query.names = names.as_mut_ptr();
    // SAFETY: as above, with room for `count` names.
    unsafe { (host.query)(null_mut(), &mut query.header) };
    Ok(names
        .iter()
        .filter(|n| !n.is_null())
        // SAFETY: NUL-terminated names the DLL keeps.
        .map(|&n| unsafe { CStr::from_ptr(n) }.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(", "))
}

/// A provider chosen at creation.
#[repr(C)]
struct OverrideVersion {
    header: Header,
    id: u64,
}

const OVERRIDE_VERSION: u64 = 5;

/// The id of the upscaler version whose name holds `want`, if the host DLL
/// offers one for the host GPU.
fn version_id(host: &Host, want: &str) -> Option<u64> {
    let mut count = 0u64;
    let mut query = GetVersions {
        header: Header { kind: GET_VERSIONS, next: null_mut() },
        create_kind: CREATE_UPSCALE,
        device: host.device.as_raw(),
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a version query naming the host device.
    unsafe { (host.query)(null_mut(), &mut query.header) };
    let mut ids = vec![0u64; count as usize];
    let mut names = vec![null::<c_char>(); count as usize];
    query.ids = ids.as_mut_ptr();
    query.names = names.as_mut_ptr();
    // SAFETY: as above, with room for `count` of each.
    unsafe { (host.query)(null_mut(), &mut query.header) };
    let found = ids.iter().zip(&names).find(|&(_, &n)| {
        // SAFETY: NUL-terminated names the DLL keeps.
        !n.is_null() && unsafe { CStr::from_ptr(n) }.to_string_lossy().contains(want)
    });
    tracing::info!(want, found = found.is_some(), "FidelityFX: provider asked for");
    found.map(|(&id, _)| id)
}

/// Puts the host backend after the title's upscaler description, in place
/// of the console's backend that follows it (where the title puts it);
/// anywhere else the console's is left for the host DLL to ignore, ours
/// coming first.
fn link(upscale: &mut CreateUpscale, backend: &mut Backend) {
    let after = upscale.header.next;
    // SAFETY: the title's chain.
    backend.header.next = match unsafe { after.as_ref() } {
        Some(h) if h.kind == CONSOLE_BACKEND => h.next,
        _ => after,
    };
    backend.header.kind = HOST_BACKEND;
    upscale.header.next = &raw mut backend.header;
}

/// A FidelityFX resource state as the host resource state it means (as the
/// PC backend reads it); `None` for generic read and indirect arguments,
/// which a host texture cannot be in.
fn host_state(state: u32) -> Option<u32> {
    Some(match state {
        0x1 | 0x80 => 0,  // common, present
        0x2 => 0x8,       // unordered access
        0x4 => 0x40,      // compute read
        0x8 => 0x80,      // pixel read
        0xc => 0xc0,      // both
        0x10 => 0x800,    // copy source
        0x20 => 0x400,    // copy destination
        0x100 => 0x4,     // render target
        0x200 => 0x10,    // depth write
        _ => return None, // generic read, indirect arguments
    })
}

extern "C" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a chain of descriptions.
    let kind = unsafe { (*desc).kind };
    if kind != CREATE_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only the upscaler runs on the host; another effect was refused"
        );
        return NO_PROVIDER;
    }
    // SAFETY: an upscaler description, by its type.
    let mut upscale = unsafe { desc.cast::<CreateUpscale>().read() };
    let mut backend = Backend {
        header: Header {
            kind: HOST_BACKEND,
            next: null_mut(),
        },
        device: host.device.as_raw(),
    };
    link(&mut upscale, &mut backend);
    // Experiments: create flags cleared (`VICTORY_FFX_CLEAR_FLAGS`, hex;
    // automatic exposure, 0x20, off changed nothing of the posterized
    // picture, run BV), a provider chosen by a part of its name
    // (`VICTORY_FFX_VERSION`).
    if let Some(mask) = std::env::var("VICTORY_FFX_CLEAR_FLAGS")
        .ok()
        .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
    {
        upscale.flags &= !mask;
    }
    let mut chosen = OverrideVersion {
        header: Header { kind: OVERRIDE_VERSION, next: null_mut() },
        id: 0,
    };
    let requested = std::env::var("VICTORY_FFX_VERSION")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let mut linked_override = false;
    if let Some(id) = requested.as_deref().and_then(|want| version_id(host, want)) {
        chosen.id = id;
        // Behind our backend, through the chain that holds it (`link`): the
        // host reads it there, not by this function's name for it. Skip any
        // leading console OverrideVersion so it cannot shadow ours.
        let ours = upscale.header.next;
        // SAFETY: our own backend, linked just above and alive for the call.
        unsafe {
            let mut rest = (*ours).next;
            while let Some(h) = rest.as_ref() {
                if h.kind == OVERRIDE_VERSION {
                    rest = h.next;
                } else {
                    break;
                }
            }
            chosen.header.next = rest;
            (*ours).next = &raw mut chosen.header;
        }
        linked_override = true;
    }
    // SAFETY: a PC chain; the title's later descriptions live for the call.
    let mut code = unsafe { (host.create)(context, &mut upscale.header, memory) };
    // Graceful fallback: if HelixSR HLX FSR 4 refuses a specific configuration
    // on this GPU, automatically fall back to AMD FSR 3.1 listed in the same
    // DLL (`amd_fidelityfx_upscaler_dx12.amd.dll`) when present.
    if code != OK
        && requested.as_deref().is_none_or(|w| !w.contains("3.1"))
        && let Some(fallback_id) = version_id(host, "3.1")
    {
        tracing::warn!(
            code,
            requested = requested.as_deref().unwrap_or("default"),
            "FidelityFX: primary upscaler version failed; falling back to FSR 3.1"
        );
        chosen.id = fallback_id;
        if !linked_override {
            let ours = upscale.header.next;
            // SAFETY: our own backend, linked just above and alive for the call.
            unsafe {
                chosen.header.next = (*ours).next;
                (*ours).next = &raw mut chosen.header;
            }
        }
        // SAFETY: same live PC chain with updated fallback version id.
        code = unsafe { (host.create)(context, &mut upscale.header, memory) };
    }
    if code != OK {
        tracing::error!(code, render = ?upscale.max_render, output = ?upscale.max_output, flags = format_args!("{:#x}", upscale.flags), "FidelityFX: the host refused the title's upscaler");
        return code;
    }
    // SAFETY: `context` was written by `host.create` on OK.
    let ctx_key = unsafe { *context } as usize;
    if ctx_key != 0 {
        CONTEXT_FLAGS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ctx_key, upscale.flags);
    }
    let mut version = ProviderVersion {
        header: Header {
            kind: GET_PROVIDER_VERSION,
            next: null_mut(),
        },
        id: 0,
        name: null(),
    };
    // SAFETY: a provider query on the context just made.
    unsafe { (host.query)(context, &mut version.header) };
    // SAFETY: a NUL-terminated name the DLL keeps, if any.
    let name = (!version.name.is_null())
        .then(|| unsafe { CStr::from_ptr(version.name) }.to_string_lossy());
    if let Some(ref provider) = name {
        victory_gpu::external::set_fsr_upscaler_name(provider);
    }
    tracing::info!(
        provider = name.as_deref().unwrap_or("?"),
        id = format_args!("{:#x}", version.id),
        render = ?upscale.max_render,
        output = ?upscale.max_output,
        flags = format_args!("{:#x}", upscale.flags),
        "FidelityFX: upscaler context on the host"
    );
    OK
}

extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    if !context.is_null() {
        // SAFETY: the title passes its context pointer.
        let key = unsafe { *context } as usize;
        if key != 0 {
            CONTEXT_FLAGS.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
        }
    }
    // SAFETY: the title passes its context.
    HOST.get()
        .map_or(NO_PROVIDER, |h| unsafe { (h.destroy)(context, memory) })
}

/// Settings (key-value pairs, debug messages) name nothing console-specific.
extern "C" fn ffxConfigure(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    // SAFETY: the title passes its context and descriptions.
    HOST.get()
        .map_or(NO_PROVIDER, |h| unsafe { (h.configure)(context, desc) })
}

extern "C" fn ffxQuery(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    // Substitute the host D3D12 device for device-bearing queries (matching ReVIctory).
    if kind == GET_VERSIONS {
        // SAFETY: description header identifies `GetVersions`.
        let mut query = unsafe { *desc.cast::<GetVersions>() };
        query.device = host.device.as_raw();
        // SAFETY: host query with host device; writes into title's output pointers.
        return unsafe { (host.query)(context, &mut query.header) };
    }
    if kind == MEMORY_USAGE_WITH_DEVICE {
        // SAFETY: description header identifies `MemoryUsageWithDevice`.
        let mut query = unsafe { *desc.cast::<MemoryUsageWithDevice>() };
        query.device = host.device.as_raw();
        // SAFETY: host query with host device; writes into title's output pointer.
        return unsafe { (host.query)(context, &mut query.header) };
    }
    // SAFETY: as above.
    let code = unsafe { (host.query)(context, desc) };
    if kind == GET_JITTER_PHASE_COUNT {
        // Guard against a zero/invalid phase count (e.g. under custom
        // `VICTORY_FFX_SCALE=balanced` / `0.5`, preventing the divide-by-zero
        // at title `+0x28f03e8`).
        // SAFETY: description header identifies `GetJitterPhaseCount`.
        let query = unsafe { &*desc.cast::<GetJitterPhaseCount>() };
        if !query.out_phase_count.is_null() {
            // SAFETY: non-null out pointer provided by the title.
            let got = unsafe { *query.out_phase_count };
            if code != OK || got <= 0 {
                let phases = fallback_jitter_phase_count(query.render_width, query.display_width);
                // SAFETY: non-null out pointer provided by the title.
                unsafe { *query.out_phase_count = phases };
                once!(
                    warn,
                    code,
                    got,
                    render_width = query.render_width,
                    display_width = query.display_width,
                    phases,
                    "FidelityFX: guarded zero/failed jitter phase count query"
                );
                return OK;
            }
        }
    }
    code
}

extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(host) = HOST.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a description.
    let kind = unsafe { (*desc).kind };
    if kind != DISPATCH_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only upscaling runs on the host; a dispatch was refused"
        );
        return UNKNOWN_TYPE;
    }
    // SAFETY: an upscaling, by its type.
    let mut dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
    let list = dispatch.list.cast::<Object>().cast_const();
    // The description is read now; it may run later (the title's list calls
    // written down, `VICTORY_THIN`): what it chains on is not kept.
    if !dispatch.header.next.is_null() {
        once!(info, "FidelityFX: a description chained on the upscaling is left out");
        dispatch.header.next = null_mut();
    }
    // SAFETY: the title passes its context, the host's.
    let ctx = unsafe { *context };
    let create_flags = CONTEXT_FLAGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(ctx as usize))
        .copied()
        .unwrap_or(0);
    let job = Job {
        dispatch,
        context: ctx,
        create_flags,
    };
    victory_gpu::external::later(
        list,
        Box::new(move |list| {
            let job = job;
            job.run(host, list);
        }),
    );
    OK
}

/// One upscaling, run on a list whose host list records the title's.
struct Job {
    dispatch: DispatchUpscale,
    context: *mut c_void,
    create_flags: u32,
}

// SAFETY: plain values and the title's objects, which live until its list
// has run.
unsafe impl Send for Job {}

impl Job {
    fn run(mut self, host: &Host, list: *const Object) {
        let dispatch = &mut self.dispatch;
        // Experiment: no upscaling, the colour the title gives copied to the
        // output's top-left corner (`VICTORY_FFX_BYPASS=1`).
        if std::env::var_os("VICTORY_FFX_BYPASS").is_some_and(|v| v == "1") {
            let (color, output) = (&dispatch.resources[0], &dispatch.resources[6]);
            if let (Some(cs), Some(os)) = (host_state(color.state), host_state(output.state)) {
                let done = victory_gpu::external::copy_corner(
                    list,
                    output.resource.cast::<Object>().cast_const(),
                    os,
                    color.resource.cast::<Object>().cast_const(),
                    cs,
                    dispatch.rest[4],
                    dispatch.rest[5],
                );
                once!(info, done = done.is_some(), "FidelityFX: bypassed, the colour copied to the output");
            }
            return;
        }
        // Capture title depth & motion-vector resource objects before replacing
        // them with host D3D12 pointers, for FSR 3.1 frame generation.
        let title_depth = dispatch.resources[1].resource.cast::<Object>().cast_const();
        let title_motion = dispatch.resources[2].resource.cast::<Object>().cast_const();
        // Alive for the call (the list holds them too).
        let mut textures = Vec::new();
        // The output, if the title made it without unordered access (its own
        // upscaler writes it otherwise): the upscaler writes a stand-in,
        // copied over it after. The title object, the stand-in, the state.
        let mut stand_in = None;
        for (i, r) in dispatch.resources.iter_mut().enumerate().filter(|(_, r)| !r.resource.is_null()) {
            let title = r.resource.cast::<Object>().cast_const();
            let Some(wanted) = host_state(r.state) else {
                once!(warn, index = i, state = r.state, "FidelityFX: a resource in a state the host does not name; the upscaling did not run");
                return;
            };
            let Some((texture, state)) = victory_gpu::external::host_texture(list, title, wanted) else {
                once!(
                    warn,
                    index = i,
                    state = r.state,
                    why = victory_gpu::external::why_no_host_texture(list, title),
                    "FidelityFX: a resource has no host texture; the upscaling did not run"
                );
                return;
            };
            if state == wanted {
                r.resource = texture.as_raw();
                textures.push(texture);
                continue;
            }
            const UNORDERED: u32 = 0x8;
            let Some(writable) =
                (wanted == UNORDERED).then(|| victory_gpu::external::writable_stand_in(&texture)).flatten()
            else {
                once!(warn, index = i, state = r.state, host_state = state, "FidelityFX: a resource's host texture cannot be in its state; the upscaling did not run");
                return;
            };
            r.resource = writable.as_raw();
            stand_in = Some((title, writable.clone(), wanted));
            textures.push(writable);
        }
        once!(info, formats = ?textures.iter().map(|t| {
            // SAFETY: a live texture.
            unsafe { t.GetDesc() }.Format.0
        }).collect::<Vec<_>>(), "FidelityFX: first upscaling, host formats of its textures");
        // What the title passes besides the resources: jitter, motion-vector
        // scale, sizes, sharpening, frame time, pre-exposure, reset, camera,
        // flags; and the resources' descriptions and states.
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 600 == 0 {
            let r = &dispatch.rest;
            let f = |i: usize| f32::from_bits(r[i]);
            tracing::info!(
                jitter = ?(f(0), f(1)),
                mv_scale = ?(f(2), f(3)),
                render = ?(r[4], r[5]),
                upscale = ?(r[6], r[7]),
                sharpening = ?(r[8], f(9)),
                frame_ms = f(10),
                pre_exposure = f(11),
                reset = r[12],
                camera = ?(f(13), f(14), f(15), f(16)),
                flags = format_args!("{:#x}", r[17]),
                descriptions = ?dispatch.resources.iter().map(|x| (x.description, x.state)).collect::<Vec<_>>(),
                "FidelityFX: an upscaling's values"
            );
        }
        // Sharpening (RCAS) at `VICTORY_FFX_SHARPNESS` (0 to 1): the title
        // turns it off (its console FSR4 has no need of it), which leaves
        // FSR 3's picture, upscaled 1.5 times, soft.
        if let Some(k) = std::env::var("VICTORY_FFX_SHARPNESS").ok().and_then(|v| v.trim().parse::<f32>().ok()) {
            let k = k.clamp(0.0, 1.0);
            dispatch.rest[8] = u32::from(k > 0.0);
            dispatch.rest[9] = k.to_bits();
        }
        // Experiment: motion vectors scaled (`VICTORY_FFX_MV_SCALE`, 0: none).
        if let Some(k) = std::env::var("VICTORY_FFX_MV_SCALE").ok().and_then(|v| v.parse::<f32>().ok()) {
            dispatch.rest[2] = (f32::from_bits(dispatch.rest[2]) * k).to_bits();
            dispatch.rest[3] = (f32::from_bits(dispatch.rest[3]) * k).to_bits();
        }
        // Experiment: another pre-exposure (`VICTORY_FFX_PRE_EXPOSURE`).
        if let Some(e) = std::env::var("VICTORY_FFX_PRE_EXPOSURE").ok().and_then(|v| v.parse::<f32>().ok()) {
            dispatch.rest[11] = e.to_bits();
        }
        // Experiment: no history (`VICTORY_FFX_RESET=1`).
        if std::env::var_os("VICTORY_FFX_RESET").is_some_and(|v| v == "1") {
            dispatch.rest[12] = 1;
        }
        let mut context = self.context;
        let code = victory_gpu::external::record(list, |host_list| {
            dispatch.list = host_list.as_raw();
            // SAFETY: the PC dispatch on host objects; the context is the host's.
            unsafe { (host.dispatch)(&raw mut context, &raw mut dispatch.header) }
        })
        .unwrap_or(PARAMETER);
        if code != OK {
            once!(warn, code, "FidelityFX: the host's upscaling failed");
            return;
        }
        if !title_depth.is_null() && !title_motion.is_null() {
            let r = &dispatch.rest;
            let f = |i: usize| f32::from_bits(r[i]);
            victory_gpu::external::note_fsr_upscale(
                list,
                title_depth,
                title_motion,
                victory_gpu::external::FsrUpscaleCamera {
                    render: [r[4], r[5]],
                    output: [r[6], r[7]],
                    jitter: [f(0), f(1)],
                    motion_scale: [f(2), f(3)],
                    near: f(13),
                    far: f(14),
                    fov_y: f(15),
                    view_space_to_meters: f(16),
                    frame_ms: f(10),
                    reset: r[12] != 0,
                    flags: self.create_flags,
                },
            );
        }
        if let Some((title, writable, wanted)) = stand_in
            && victory_gpu::external::copy_back(list, title, &writable, wanted).is_none()
        {
            once!(warn, "FidelityFX: the upscaled picture was not copied to the title's output");
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![
            hle_export!(ffxConfigure),
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxDispatch),
            hle_export!(ffxQuery),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(kind: u64, next: *mut Header) -> Header {
        Header { kind, next }
    }

    /// The title's chain: upscaler, console backend, version.
    #[test]
    fn the_console_backend_becomes_the_hosts() {
        let mut version = header(0x1_000b, null_mut());
        let mut console = Backend {
            header: header(CONSOLE_BACKEND, &raw mut version),
            device: 0x1234 as *mut c_void,
        };
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut console.header),
            flags: 0x29,
            max_render: [1280, 720],
            max_output: [1920, 1080],
            message: 0,
        };
        let mut backend = Backend {
            header: header(0, null_mut()),
            device: 0x5678 as *mut c_void,
        };
        link(&mut upscale, &mut backend);
        assert_eq!(upscale.header.next, &raw mut backend.header);
        assert_eq!(backend.header.kind, HOST_BACKEND);
        assert_eq!(backend.header.next, &raw mut version);
        assert_eq!(backend.device, 0x5678 as *mut c_void);
        // Without a console backend right after it, ours goes in front.
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut version),
            ..upscale
        };
        link(&mut upscale, &mut backend);
        assert_eq!(backend.header.next, &raw mut version);
    }

    /// Without the PC build the title's own DLL serves its imports.
    #[test]
    fn without_the_dll_the_titles_own_runs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).err().unwrap().contains(DLL));
        assert!(!serving());
        let symbol = victory_pe::ImportSymbol::Name {
            hint: 0,
            name: "ffxCreateContext".into(),
        };
        let resolver = crate::HleResolver::new(crate::HostPolicy::none());
        assert_eq!(
            resolver.classify("amd_fidelityfx_loader_xbox.dll", &symbol),
            None
        );
    }

    #[test]
    fn resource_states_read_as_the_pc_backend_reads_them() {
        assert_eq!(host_state(0xc), Some(0xc0));
        assert_eq!(host_state(0x2), Some(0x8));
        assert_eq!(host_state(0x200), Some(0x10));
        assert_eq!(host_state(0x14), None);
    }

    /// If `VICTORY_FIDELITYFX_DIR` is set when running tests, verify the DLL
    /// loads cleanly against the live host GPU and offers at least one upscaler.
    #[test]
    fn host_dll_if_configured_offers_upscaler_on_gpu() {
        let Some(dir) = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()) else {
            return;
        };
        let (_host, versions) = load(Path::new(&dir)).expect("configured FidelityFX DLL should load");
        assert!(!versions.is_empty(), "FidelityFX DLL offered no upscaler versions");
        eprintln!("FidelityFX host GPU versions ({}): {versions}", Path::new(&dir).display());
    }

    #[test]
    fn jitter_phase_count_fallback_is_never_zero() {
        assert_eq!(fallback_jitter_phase_count(1280, 1920), 18); // Quality 1.5x
        assert_eq!(fallback_jitter_phase_count(1130, 1920), 24); // Balanced 1.7x
        assert_eq!(fallback_jitter_phase_count(960, 1920), 32);  // Performance 2.0x
        assert_eq!(fallback_jitter_phase_count(1920, 1920), 8);  // Native 1.0x
        assert_eq!(fallback_jitter_phase_count(0, 1920), 16);
        assert_eq!(fallback_jitter_phase_count(1130, 0), 16);
    }

    /// Live GPU end-to-end test: when `VICTORY_FIDELITYFX_DIR` points to
    /// HelixSR's `HLX FSR 4` DLL, creates a real Balanced (`1130x636 -> 1920x1080`)
    /// FSR 4.1.2 context on the live host GPU, queries jitter phase count,
    /// dispatches two frames under the D3D12 Debug Layer (reset + steady state),
    /// waits for GPU completion, and verifies zero device removal.
    #[test]
    fn hlx_fsr4_creates_and_dispatches_on_gpu() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(dir) = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()) else {
            return;
        };
        let (host, versions) = load(Path::new(&dir)).expect("load FidelityFX DLL");
        let Some(hlx_id) = version_id(&host, "HLX").or_else(|| version_id(&host, "4.1")) else {
            eprintln!("skipping HLX FSR 4 dispatch check (versions: {versions})");
            return;
        };
        for (label, rw, rh, sharp) in [
            ("Balanced", 1130u32, 636u32, 0.0f32),
            ("Native 1080p", 1920u32, 1080u32, 0.25f32),
        ] {
        let (dw, dh) = (1920u32, 1080u32);
        let mut chosen = OverrideVersion {
            header: Header { kind: OVERRIDE_VERSION, next: null_mut() },
            id: hlx_id,
        };
        let mut backend = Backend {
            header: Header { kind: HOST_BACKEND, next: &raw mut chosen.header },
            device: host.device.as_raw(),
        };
        let mut create = CreateUpscale {
            header: Header { kind: CREATE_UPSCALE, next: &raw mut backend.header },
            // HIGH_DYNAMIC_RANGE | DEPTH_INFINITE | DEPTH_INVERTED | MV_JITTER_CANCEL
            flags: 0x1d,
            max_render: [rw, rh],
            max_output: [dw, dh],
            message: 0,
        };
        let mut ctx: *mut c_void = null_mut();
        // SAFETY: valid D3D12 device and live CreateUpscale chain.
        let code = unsafe { (host.create)(&raw mut ctx, &raw mut create.header, null()) };
        assert_eq!(code, OK, "HLX FSR 4 {label} ffxCreateContext failed with code {code}");
        assert!(!ctx.is_null());
        let mut prov = ProviderVersion {
            header: Header { kind: GET_PROVIDER_VERSION, next: null_mut() },
            id: 0,
            name: null(),
        };
        // SAFETY: querying provider version on live context.
        unsafe { (host.query)(&raw mut ctx, &raw mut prov.header) };
        let pname = (!prov.name.is_null())
            .then(|| unsafe { CStr::from_ptr(prov.name) }.to_string_lossy().into_owned())
            .unwrap_or_default();
        eprintln!("HLX FSR 4 {label} live context created: provider={pname} id={:#x} ({rw}x{rh} -> {dw}x{dh})", prov.id);
        assert!(pname.contains("HLX") || pname.contains("4.1"), "unexpected provider: {pname}");

        let mut phase_count = 0i32;
        let mut jitter_q = GetJitterPhaseCount {
            header: Header { kind: GET_JITTER_PHASE_COUNT, next: null_mut() },
            render_width: rw,
            display_width: dw,
            out_phase_count: &raw mut phase_count,
        };
        // SAFETY: querying jitter phase count on live context.
        let jcode = unsafe { (host.query)(&raw mut ctx, &raw mut jitter_q.header) };
        eprintln!("HLX FSR 4 {label} jitter phase query: code={jcode} phases={phase_count}");
        assert!(jcode == OK && phase_count > 0, "unexpected jitter phase response: code={jcode} phases={phase_count}");

        let make_tex = |w: u64, h: u32, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, init: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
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
            // SAFETY: standard D3D12 resource creation.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, init, None, &mut res)
                    .expect("create FSR 4 test texture");
            }
            res.expect("texture")
        };
        let color = make_tex(u64::from(rw), rh, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let depth = make_tex(u64::from(rw), rh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let motion = make_tex(u64::from(rw), rh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let output = make_tex(u64::from(dw), dh, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let mk_res = |tex: &ID3D12Resource, ffx_fmt: u32, w: u32, h: u32, usage: u32, state: u32| Resource {
            resource: tex.as_raw(),
            description: [2, ffx_fmt, w, h, 1, 1, 0, usage],
            state,
        };
        let empty = Resource { resource: null_mut(), description: [0; 8], state: 1 };
        // FFX surface formats: RGBA16F=3, R32F=13, RG16F=14.
        let mut rest = [0u32; 18];
        rest[2] = (-(rw as f32)).to_bits();
        rest[3] = (-(rh as f32)).to_bits();
        rest[4] = rw;
        rest[5] = rh;
        rest[6] = dw;
        rest[7] = dh;
        rest[8] = u32::from(sharp > 0.0);
        rest[9] = sharp.to_bits();
        rest[10] = 16.667f32.to_bits();
        rest[11] = 1.0f32.to_bits();
        rest[12] = 1; // reset on first frame
        rest[13] = 1000.0f32.to_bits(); // cameraNear (inverted)
        rest[14] = 0.1f32.to_bits();    // cameraFar
        rest[15] = 1.0f32.to_bits();    // fovY
        rest[16] = 1.0f32.to_bits();    // meters
        // SAFETY: live D3D12 queue, list, fence, and HLX FSR 4 dispatch.
        unsafe {
            let queue: ID3D12CommandQueue = host.device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = host.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("alloc");
            let list: ID3D12GraphicsCommandList = host.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("list");
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            for (step, reset_flag) in [(1u64, 1u32), (2u64, 0u32)] {
                if step > 1 {
                    alloc.Reset().expect("reset alloc");
                    list.Reset(&alloc, None).expect("reset list");
                }
                rest[12] = reset_flag;
                let mut disp = DispatchUpscale {
                    header: Header { kind: DISPATCH_UPSCALE, next: null_mut() },
                    list: list.as_raw(),
                    resources: [
                        mk_res(&color, 3, rw, rh, 0, 0x4),
                        mk_res(&depth, 13, rw, rh, 0, 0x4),
                        mk_res(&motion, 14, rw, rh, 0, 0x4),
                        empty,
                        empty,
                        empty,
                        mk_res(&output, 3, dw, dh, 2, 0x2),
                    ],
                    rest,
                };
                let t0 = std::time::Instant::now();
                let dcode = (host.dispatch)(&raw mut ctx, &raw mut disp.header);
                assert_eq!(dcode, OK, "HLX FSR 4 {label} ffxDispatch step {step} failed with code {dcode}");
                list.Close().expect("close");
                let cmd = [Some(list.cast::<ID3D12CommandList>().expect("cast"))];
                queue.ExecuteCommandLists(&cmd);
                queue.Signal(&fence, step).expect("signal");
                while fence.GetCompletedValue() < step {
                    std::thread::yield_now();
                }
                eprintln!("HLX FSR 4 {label} step {step} (reset={reset_flag}, sharp={sharp}) completed in {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            assert!(host.device.GetDeviceRemovedReason().is_ok(), "device removed during HLX FSR 4 {label} dispatch");
            let _ = (host.destroy)(&raw mut ctx, null());
        }
        }
    }
}
