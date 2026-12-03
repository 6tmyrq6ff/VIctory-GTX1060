//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.
//!
//! With `VICTORY_THIN=1` the title's list calls are only written down and
//! made later on a list of ours (`crate::list::thin`): such work is written
//! down too ([`later`]) and runs there, in its place among the calls.

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// Runs `work` on the list whose host list records the title list `list`'s
/// calls at this point: now on `list` itself, or, if its calls are written
/// down, on the list of ours that makes them, when it gets there. What
/// `work` names must live until then (the title keeps the resources of a
/// list alive until it has run).
pub fn later(list: *const Object, work: Box<dyn FnOnce(*const Object) + Send>) {
    if let Some(work) = crate::list::thin::later(list, work) {
        work(list);
    }
}

/// A title texture's host copy, moved to the host resource `state` in the
/// list `list` (inside [`later`]), and the state it is in: `state` without
/// the bits the host copy cannot take (see `host::legal_state`). What the
/// list records next finds it there and must leave it there. The list holds
/// the texture until it is reset. `None` for a buffer, or without a host
/// list.
pub fn host_texture(list: *const Object, resource: *const Object, state: u32) -> Option<(ID3D12Resource, u32)> {
    crate::list::with_state(list, |host, draw_state| draw_state.flush_mesh_batch(host));
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_copy(resource)?.texture.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Why [`host_texture`] found nothing, for a log.
pub fn why_no_host_texture(list: *const Object, resource: *const Object) -> String {
    let has_list = crate::list::host_list(list).is_some();
    let resource = !resource.is_null() && crate::resource::is_resource(resource);
    format!("host list: {has_list}; a title resource: {resource}")
}

/// A texture shaders can write, of `texture`'s shape, in unordered-access
/// state, for a library to write in place of a title texture whose host
/// copy shaders cannot write; [`copy_back`] then copies it over. Typeless
/// for an sRGB format, which the host cannot write unordered. One per
/// shape, kept for the run; `None` if the host refuses one.
pub fn writable_stand_in(texture: &ID3D12Resource) -> Option<ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_TEXTURE_LAYOUT_UNKNOWN,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    static MADE: std::sync::Mutex<Vec<([u64; 5], ID3D12Resource)>> = std::sync::Mutex::new(Vec::new());
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    // sRGB to its typeless family: RGBA8, BGRA8, BGRX8.
    let format = match d.Format.0 {
        29 => 27,
        91 => 90,
        93 => 92,
        f => f,
    };
    let key = [d.Width, u64::from(d.Height), u64::from(d.DepthOrArraySize), u64::from(d.MipLevels), format as u64];
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, t)) = made.iter().find(|(k, _)| *k == key) {
        return Some(t.clone());
    }
    let host = crate::host::host()?;
    let desc = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT(format),
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Alignment: 0,
        ..d
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; our out pointer.
    let made_it = unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut out)
    };
    if let Err(e) = made_it {
        tracing::warn!(error = %e, ?desc, "no writable stand-in for a texture");
        return None;
    }
    let out = out?;
    crate::host::name(&out, || format!("writable stand-in {}x{} f{format}", d.Width, d.Height));
    tracing::info!(width = d.Width, height = d.Height, format = d.Format.0, "a writable stand-in for a texture shaders cannot write");
    made.push((key, out.clone()));
    Some(out)
}

/// Copies `from` (a [`writable_stand_in`], in unordered-access state, which
/// it is left in) over the host copy of the title texture `resource` in the
/// list `list` (inside [`later`]), which is then left in `state` (as
/// [`host_texture`]).
pub fn copy_back(list: *const Object, resource: *const Object, from: &ID3D12Resource, state: u32) -> Option<()> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    const UNORDERED: i32 = 0x8;
    const COPY_SOURCE: i32 = 0x800;
    crate::list::with_state(list, |host, draw_state| draw_state.flush_mesh_batch(host));
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_copy(resource)?.texture.clone();
    crate::list::ensure_state(host, resource, 0x400);
    let there = crate::host::transition(from, State(UNORDERED), State(COPY_SOURCE));
    let back = crate::host::transition(from, State(COPY_SOURCE), State(UNORDERED));
    // SAFETY: an open list and live textures of one shape.
    unsafe {
        host.list.ResourceBarrier(&[there]);
        host.list.CopyResource(&texture, from);
        host.list.ResourceBarrier(&[back]);
    }
    crate::list::ensure_state(host, resource, state);
    Some(())
}

/// Copies the top-left `width` x `height` of title texture `src` into title
/// texture `dst` in the list `list` (inside [`later`]), both left in the
/// states given after (as [`host_texture`]). For looking at what a library
/// is given.
pub fn copy_corner(
    list: *const Object,
    dst: *const Object,
    dst_state: u32,
    src: *const Object,
    src_state: u32,
    width: u32,
    height: u32,
) -> Option<()> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    };
    crate::list::with_state(list, |host, draw_state| draw_state.flush_mesh_batch(host));
    let host = crate::list::host_list(list)?;
    let to = crate::resource::host_copy(dst)?.texture.clone();
    let from = crate::resource::host_copy(src)?.texture.clone();
    crate::list::ensure_state(host, dst, 0x400);
    crate::list::ensure_state(host, src, 0x800);
    let at = |r: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer; the location never releases it.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let area = D3D12_BOX { left: 0, top: 0, front: 0, right: width, bottom: height, back: 1 };
    // SAFETY: an open list and live textures in copy states.
    unsafe { host.list.CopyTextureRegion(&at(&to), 0, 0, 0, &at(&from), Some(&area)) };
    crate::list::ensure_state(host, dst, dst_state);
    crate::list::ensure_state(host, src, src_state);
    Some(())
}

pub use crate::fsr_fg::Camera as FsrUpscaleCamera;
pub use crate::fsr_fg::set_upscaler_name as set_fsr_upscaler_name;

/// Notes an upscaler dispatch's depth, motion vectors, and camera parameters
/// on `list` for AMD FSR 3.1 frame generation (`VICTORY_FSR_FRAMEGEN=1`).
pub fn note_fsr_upscale(
    list: *const Object,
    depth: *const Object,
    motion: *const Object,
    camera: FsrUpscaleCamera,
) {
    crate::fsr_fg::record_sizes(camera.render, camera.output);
    if !crate::fsr_fg::noting() {
        return;
    }
    let (Some(host_list), Some(depth_copy), Some(motion_copy)) = (
        crate::list::host_list(list),
        crate::resource::host_copy(depth),
        crate::resource::host_copy(motion),
    ) else {
        return;
    };
    let id = crate::fsr_fg::note_upscale(depth_copy, motion_copy, camera);
    host_list.note_upscale(id);
}

/// Runs `f` with the host list behind the list `list` (inside [`later`]),
/// open for recording; `None` without one. What `f` binds (descriptor
/// heaps, root signatures, pipeline) is replaced before the list's next
/// draw or dispatch.
pub fn record<R>(list: *const Object, f: impl FnOnce(&ID3D12GraphicsCommandList) -> R) -> Option<R> {
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        state.flush_mesh_batch(host);
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}
