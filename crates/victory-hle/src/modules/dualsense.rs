//! PlayStation controllers (PS5 DualSense / DualSense Edge and PS4 DualShock 4
//! v1 / v2 / USB Wireless Adaptor) over native Windows HID.
//!
//! The console reports gamepads through GameInput; on a PC, Sony PlayStation
//! controllers are standard HID devices rather than XInput devices, so the
//! title never sees them without third-party wrappers like DS4Windows or Steam
//! Input. This module reads their HID reports natively over USB and Bluetooth
//! and exposes the exact same state shape as the XInput source in `gameinput`.
//!
//! Referenced from `Belobug/VIctory-Belobug-AMD` PR #367 (GPL-3.0-or-later)
//! and extended with:
//! - Full Sony PlayStation PID coverage: DualSense (`0x0ce6`), DualSense Edge
//!   (`0x0df2`), DualShock 4 v1 (`0x05c4`), DualShock 4 v2 (`0x09cc`), and
//!   DualShock 4 USB Wireless Adaptor (`0x0ba0`).
//! - HID top-level collection filtering (`UsagePage = GenericDesktop`,
//!   `Usage = Gamepad | Joystick`) so USB audio/vendor interfaces are skipped.
//! - Primary parsing via Windows' HID parser (`HidP_*`) with an automatic
//!   raw-byte fallback for Bluetooth extended reports (`0x31` on DualSense,
//!   `0x11` on DualShock 4) whose usages are often omitted by the Windows HID
//!   report descriptor.
//! - Touchpad Click (`usage 14`) mapped to `VIEW` alongside Create/Share
//!   (`usage 9`), matching PlayStation GTA camera/interaction controls.
//! - Native USB rumble output reports (`0x02` for DualSense, `0x05` for
//!   DualShock 4) when write access is available, falling back cleanly to
//!   read-only mode otherwise.

#![allow(non_snake_case)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, HDEVINFO, SP_DEVICE_INTERFACE_DATA,
    SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces,
    SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    GUID_DEVINTERFACE_HID, HID_USAGE_GENERIC_GAMEPAD, HID_USAGE_GENERIC_HATSWITCH,
    HID_USAGE_GENERIC_JOYSTICK, HID_USAGE_GENERIC_RX, HID_USAGE_GENERIC_RY, HID_USAGE_GENERIC_RZ,
    HID_USAGE_GENERIC_X, HID_USAGE_GENERIC_Y, HID_USAGE_GENERIC_Z, HID_USAGE_PAGE_BUTTON,
    HID_USAGE_PAGE_GENERIC, HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS,
    HidD_FreePreparsedData, HidD_GetAttributes, HidD_GetPreparsedData, HidP_GetCaps,
    HidP_GetUsageValue, HidP_GetUsages, HidP_Input, PHIDP_PREPARSED_DATA,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, ReadFile, WriteFile,
};

/// Gamepad buttons, the bits the title maps (same values as `gameinput`).
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Sony's vendor id and supported PlayStation controller product ids.
const SONY: u16 = 0x054c;
const DUALSHOCK4_V1: u16 = 0x05c4;
const DUALSHOCK4_V2: u16 = 0x09cc;
const DUALSHOCK4_DONGLE: u16 = 0x0ba0;
const DUALSENSE: u16 = 0x0ce6;
const DUALSENSE_EDGE: u16 = 0x0df2;

const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;

/// Controller generation, used for raw-byte report fallback and USB rumble.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    DualSense,
    DualShock4,
}

fn model_for_product(vendor: u16, product: u16) -> Option<(Model, &'static str)> {
    if vendor != SONY {
        return None;
    }
    match product {
        DUALSENSE => Some((Model::DualSense, "DualSense")),
        DUALSENSE_EDGE => Some((Model::DualSense, "DualSense Edge")),
        DUALSHOCK4_V1 => Some((Model::DualShock4, "DualShock 4")),
        DUALSHOCK4_V2 => Some((Model::DualShock4, "DualShock 4 v2")),
        DUALSHOCK4_DONGLE => Some((Model::DualShock4, "DualShock 4 Wireless Adaptor")),
        _ => None,
    }
}

/// A pad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reading {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

static READING: Mutex<Option<Reading>> = Mutex::new(None);
/// Packed rumble motors: low frequency in bits 0..16, high frequency in 16..32.
static RUMBLE: AtomicU32 = AtomicU32::new(0);
static START: Once = Once::new();

/// The pad's newest state, starting the background HID reader on first use.
pub fn latest() -> Option<Reading> {
    START.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("playstation-hid".into())
            .spawn(reader);
    });
    *READING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Updates the desired low/high-frequency rumble motor speeds (`0..=u16::MAX`).
/// Delivered asynchronously on the HID thread for USB PlayStation controllers.
pub fn set_rumble(low: u16, high: u16) {
    let packed = u32::from(low) | (u32::from(high) << 16);
    RUMBLE.store(packed, Ordering::Relaxed);
}

/// An open PlayStation HID gamepad: its handle, HID preparsed descriptor, and
/// report lengths.
struct Pad {
    handle: HANDLE,
    preparsed: PHIDP_PREPARSED_DATA,
    model: Model,
    name: &'static str,
    input_len: usize,
    output_len: usize,
    writable: bool,
}

impl Drop for Pad {
    fn drop(&mut self) {
        // SAFETY: both came from the Windows HID API for this handle.
        unsafe {
            HidD_FreePreparsedData(self.preparsed);
            CloseHandle(self.handle);
        }
    }
}

fn reader() {
    loop {
        if let Some(pad) = open_pad() {
            read_reports(&pad);
            tracing::info!(controller = pad.name, "PlayStation controller disconnected");
        }
        *READING.lock().unwrap_or_else(|e| e.into_inner()) = None;
        RUMBLE.store(0, Ordering::Relaxed);
        // Re-scan periodically for hot-plugged or woken wireless controllers.
        std::thread::sleep(Duration::from_secs(2));
    }
}

/// Reads reports until the pad disconnects. Unrecognized reports are ignored.
fn read_reports(pad: &Pad) {
    let mut buf = vec![0u8; pad.input_len.max(78)];
    let log = std::env::var_os("VICTORY_PAD_LOG").is_some();
    let mut last: Option<Reading> = None;
    let mut rumble_ok = pad.writable && pad.input_len == 64;
    let mut last_rumble = 0u32;
    let mut last_rumble_at = Instant::now() - Duration::from_secs(1);

    loop {
        let mut read = 0u32;
        // SAFETY: a live HID handle and a buffer sized to at least input_len.
        let ok = unsafe {
            ReadFile(
                pad.handle,
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut read,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || read == 0 {
            return;
        }
        if let Some(reading) = parse(pad.model, pad.preparsed, &buf[..read as usize])
            && last != Some(reading)
        {
            if log && last.is_none_or(|before| before.buttons != reading.buttons) {
                tracing::info!(
                    controller = pad.name,
                    buttons = format_args!("{:#x}", reading.buttons),
                    left = format_args!("{:.2},{:.2}", reading.left_x, reading.left_y),
                    right = format_args!("{:.2},{:.2}", reading.right_x, reading.right_y),
                    triggers = format_args!("{:.2},{:.2}", reading.left_trigger, reading.right_trigger),
                    "PlayStation HID report"
                );
            }
            last = Some(reading);
            *READING.lock().unwrap_or_else(|e| e.into_inner()) = Some(reading);
        }
        if rumble_ok {
            let wanted = RUMBLE.load(Ordering::Relaxed);
            let elapsed = last_rumble_at.elapsed();
            let changed = wanted != last_rumble && elapsed >= Duration::from_millis(16);
            let keepalive = wanted != 0 && elapsed >= Duration::from_millis(400);
            if (changed || keepalive)
                && let Some(report) = usb_rumble_report(
                    pad.model,
                    (wanted & 0xffff) as u16,
                    (wanted >> 16) as u16,
                    pad.output_len,
                )
            {
                let mut written = 0u32;
                // SAFETY: live writable HID handle and valid output report buffer.
                let sent = unsafe {
                    WriteFile(
                        pad.handle,
                        report.as_ptr().cast(),
                        report.len() as u32,
                        &mut written,
                        std::ptr::null_mut(),
                    )
                };
                if sent == 0 {
                    rumble_ok = false;
                } else {
                    last_rumble = wanted;
                    last_rumble_at = Instant::now();
                }
            }
        }
    }
}

/// Builds a USB HID rumble output report for DualSense (`0x02`) or DualShock 4
/// (`0x05`). Returns `None` if `output_len` does not match a USB HID output
/// report (e.g. Bluetooth requires CRC-32 framed packets).
fn usb_rumble_report(model: Model, low: u16, high: u16, output_len: usize) -> Option<Vec<u8>> {
    let strong = (low >> 8) as u8;
    let weak = (high >> 8) as u8;
    match model {
        Model::DualSense if (48..=64).contains(&output_len) => {
            let mut out = vec![0u8; output_len];
            out[0] = 0x02;
            // valid_flag0: bit 0 = compatible rumble emulation, bit 1 = haptics select.
            // valid_flag1 stays 0 so lightbar, mute LED, and adaptive triggers stay untouched.
            out[1] = 0x03;
            out[2] = 0x00;
            out[3] = weak;
            out[4] = strong;
            Some(out)
        }
        Model::DualShock4 if (32..=64).contains(&output_len) => {
            let mut out = vec![0u8; output_len];
            out[0] = 0x05;
            // valid_flag0: bit 0 = enable rumble only (leave lightbar and flash untouched).
            out[1] = 0x01;
            out[4] = weak;
            out[5] = strong;
            Some(out)
        }
        _ => None,
    }
}

/// Opens the first connected Sony PlayStation gamepad HID interface.
fn open_pad() -> Option<Pad> {
    for path in device_paths() {
        // Prefer read+write so USB rumble works; fall back to read-only if
        // another process or system policy restricts write access.
        let mut writable = true;
        // SAFETY: NUL-terminated UTF-16 path returned by SetupAPI.
        let mut handle = unsafe {
            CreateFileW(
                path.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            writable = false;
            // SAFETY: NUL-terminated UTF-16 path returned by SetupAPI.
            handle = unsafe {
                CreateFileW(
                    path.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                )
            };
        }
        if handle == INVALID_HANDLE_VALUE {
            continue;
        }
        // SAFETY: plain Windows struct for which all zeroes is valid.
        let mut attributes: HIDD_ATTRIBUTES = unsafe { std::mem::zeroed() };
        attributes.Size = std::mem::size_of::<HIDD_ATTRIBUTES>() as u32;
        // SAFETY: live HID handle and valid attributes buffer.
        let known = unsafe { HidD_GetAttributes(handle, &mut attributes) };
        if let Some((model, name)) = known
            .then(|| model_for_product(attributes.VendorID, attributes.ProductID))
            .flatten()
        {
            let mut preparsed: PHIDP_PREPARSED_DATA = 0;
            // SAFETY: live HID handle and output pointer.
            if !unsafe { HidD_GetPreparsedData(handle, &mut preparsed) } {
                // SAFETY: handle came from CreateFileW above.
                unsafe { CloseHandle(handle) };
                continue;
            }
            // SAFETY: plain Windows struct for which all zeroes is valid.
            let mut caps: HIDP_CAPS = unsafe { std::mem::zeroed() };
            // SAFETY: preparsed data is live until freed.
            let status = unsafe { HidP_GetCaps(preparsed, &mut caps) };
            let is_gamepad = status == HIDP_STATUS_SUCCESS
                && caps.UsagePage == HID_USAGE_PAGE_GENERIC
                && matches!(caps.Usage, HID_USAGE_GENERIC_GAMEPAD | HID_USAGE_GENERIC_JOYSTICK);
            if !is_gamepad {
                // Skip non-gamepad HID collections (e.g. headset audio controls).
                // SAFETY: both came from the HID API for this device.
                unsafe {
                    HidD_FreePreparsedData(preparsed);
                    CloseHandle(handle);
                }
                continue;
            }
            let input_len = usize::from(caps.InputReportByteLength).max(1);
            let output_len = usize::from(caps.OutputReportByteLength);
            tracing::info!(
                controller = name,
                product = format_args!("{:#06x}", attributes.ProductID),
                input_report = input_len,
                output_report = output_len,
                rumble = writable && input_len == 64 && output_len >= 32,
                "PlayStation controller connected over HID"
            );
            return Some(Pad {
                handle,
                preparsed,
                model,
                name,
                input_len,
                output_len,
                writable,
            });
        }
        // SAFETY: handle came from CreateFileW above and was not kept.
        unsafe { CloseHandle(handle) };
    }
    None
}

/// Every present HID interface's NUL-terminated UTF-16 device path.
fn device_paths() -> Vec<Vec<u16>> {
    let mut paths = Vec::new();
    // SAFETY: HID interface class, no enumerator or parent window.
    let set: HDEVINFO = unsafe {
        SetupDiGetClassDevsW(
            &GUID_DEVINTERFACE_HID,
            std::ptr::null(),
            std::ptr::null_mut(),
            DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
        )
    };
    if set == -1 {
        return paths;
    }
    let mut index = 0u32;
    loop {
        // SAFETY: plain Windows struct for which all zeroes is valid.
        let mut interface: SP_DEVICE_INTERFACE_DATA = unsafe { std::mem::zeroed() };
        interface.cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32;
        // SAFETY: live device info set and interface struct.
        if unsafe {
            SetupDiEnumDeviceInterfaces(
                set,
                std::ptr::null(),
                &GUID_DEVINTERFACE_HID,
                index,
                &mut interface,
            )
        } == 0
        {
            break;
        }
        index += 1;
        let mut required = 0u32;
        // SAFETY: queries the required byte size for the detail struct.
        unsafe {
            SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                std::ptr::null_mut(),
                0,
                &mut required,
                std::ptr::null_mut(),
            )
        };
        if required <= 4 {
            continue;
        }
        let mut buffer = vec![0u8; required as usize];
        let detail = buffer
            .as_mut_ptr()
            .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
        // SAFETY: buffer is sized to `required`; cbSize is the fixed header size.
        unsafe {
            (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
            if SetupDiGetDeviceInterfaceDetailW(
                set,
                &interface,
                detail,
                required,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ) == 0
            {
                continue;
            }
        }
        // DevicePath begins immediately after the u32 cbSize field as UTF-16.
        let max_u16 = (buffer.len() - 4) / 2;
        // SAFETY: API wrote a NUL-terminated UTF-16 path within `buffer[4..]`.
        let raw = unsafe { std::slice::from_raw_parts(buffer.as_ptr().add(4).cast::<u16>(), max_u16) };
        let len = raw.iter().position(|&c| c == 0).unwrap_or(max_u16);
        let mut path = raw[..len].to_vec();
        path.push(0);
        paths.push(path);
    }
    // SAFETY: set came from SetupDiGetClassDevsW above.
    unsafe { SetupDiDestroyDeviceInfoList(set) };
    paths
}

/// A declared usage's value in `report`, if the descriptor defines it for this report ID.
fn usage_value(preparsed: PHIDP_PREPARSED_DATA, report: &[u8], usage: u16) -> Option<u32> {
    let mut value = 0u32;
    // SAFETY: report and preparsed data are live.
    let status = unsafe {
        HidP_GetUsageValue(
            HidP_Input,
            HID_USAGE_PAGE_GENERIC,
            0,
            usage,
            &mut value,
            preparsed,
            report.as_ptr(),
            report.len() as u32,
        )
    };
    (status == HIDP_STATUS_SUCCESS).then_some(value)
}

/// The buttons held in `report`, as HID usage numbers 1 to 14.
fn usage_buttons(preparsed: PHIDP_PREPARSED_DATA, report: &[u8]) -> Option<Vec<u16>> {
    let mut usages = [0u16; 32];
    let mut len = usages.len() as u32;
    // SAFETY: report and preparsed data are live; HidP_GetUsages reads the report.
    let status = unsafe {
        HidP_GetUsages(
            HidP_Input,
            HID_USAGE_PAGE_BUTTON,
            0,
            usages.as_mut_ptr(),
            &mut len,
            preparsed,
            report.as_ptr() as *mut u8,
            report.len() as u32,
        )
    };
    (status == HIDP_STATUS_SUCCESS).then(|| usages[..len as usize].to_vec())
}

/// Whether `report` carries a PlayStation input report ID:
/// - `0x01`: USB or basic Bluetooth on both DualSense and DualShock 4
/// - `0x31`: extended Bluetooth on DualSense / DualSense Edge
/// - `0x11`: extended Bluetooth on DualShock 4
fn input_report(model: Model, report: &[u8]) -> bool {
    match (model, report.first()) {
        (Model::DualSense, Some(0x01 | 0x31)) => true,
        (Model::DualShock4, Some(0x01 | 0x11)) => true,
        _ => false,
    }
}

/// Parses a HID input report, preferring Windows' descriptor-driven `HidP_*`
/// parser and falling back to Sony's documented raw-byte layout when extended
/// Bluetooth reports (`0x31` / `0x11`) are declared as vendor bytes.
fn parse(model: Model, preparsed: PHIDP_PREPARSED_DATA, report: &[u8]) -> Option<Reading> {
    if report.len() < 2 || !input_report(model, report) {
        return None;
    }
    if let (Some(lx), Some(ly)) = (
        usage_value(preparsed, report, HID_USAGE_GENERIC_X),
        usage_value(preparsed, report, HID_USAGE_GENERIC_Y),
    ) {
        let rx = usage_value(preparsed, report, HID_USAGE_GENERIC_Z).unwrap_or(128);
        let ry = usage_value(preparsed, report, HID_USAGE_GENERIC_RZ).unwrap_or(128);
        let lt = usage_value(preparsed, report, HID_USAGE_GENERIC_RX);
        let rt = usage_value(preparsed, report, HID_USAGE_GENERIC_RY);
        let hat = usage_value(preparsed, report, HID_USAGE_GENERIC_HATSWITCH).unwrap_or(8);
        let buttons = usage_buttons(preparsed, report).unwrap_or_default();
        return Some(state([lx, ly, rx, ry], [lt, rt], hat, &buttons));
    }
    parse_raw(model, report)
}

/// Raw-byte fallback parser for Sony USB (`0x01`) and Bluetooth extended
/// (`0x31` DualSense, `0x11` DualShock 4) input reports.
fn parse_raw(model: Model, report: &[u8]) -> Option<Reading> {
    let (sticks, triggers, b0, b1, b2) = match (model, *report.first()?) {
        (Model::DualSense, 0x01) if report.len() >= 11 => (
            [report[1], report[2], report[3], report[4]],
            [report[5], report[6]],
            report[8],
            report[9],
            report[10],
        ),
        (Model::DualSense, 0x31) if report.len() >= 12 => (
            [report[2], report[3], report[4], report[5]],
            [report[6], report[7]],
            report[9],
            report[10],
            report[11],
        ),
        (Model::DualShock4, 0x01) if report.len() >= 10 => (
            [report[1], report[2], report[3], report[4]],
            [report[8], report[9]],
            report[5],
            report[6],
            report[7],
        ),
        (Model::DualShock4, 0x11) if report.len() >= 12 => (
            [report[3], report[4], report[5], report[6]],
            [report[10], report[11]],
            report[7],
            report[8],
            report[9],
        ),
        _ => return None,
    };
    let hat = u32::from(b0 & 0x0f);
    let mut usages = [0u16; 14];
    let mut n = 0usize;
    let mut push = |cond: bool, usage: u16| {
        if cond {
            usages[n] = usage;
            n += 1;
        }
    };
    push(b0 & 0x10 != 0, 1);  // Square
    push(b0 & 0x20 != 0, 2);  // Cross
    push(b0 & 0x40 != 0, 3);  // Circle
    push(b0 & 0x80 != 0, 4);  // Triangle
    push(b1 & 0x01 != 0, 5);  // L1
    push(b1 & 0x02 != 0, 6);  // R1
    push(b1 & 0x04 != 0, 7);  // L2 digital
    push(b1 & 0x08 != 0, 8);  // R2 digital
    push(b1 & 0x10 != 0, 9);  // Create / Share
    push(b1 & 0x20 != 0, 10); // Options
    push(b1 & 0x40 != 0, 11); // L3
    push(b1 & 0x80 != 0, 12); // R3
    push(b2 & 0x01 != 0, 13); // PS
    push(b2 & 0x02 != 0, 14); // Touchpad Click
    Some(state(
        sticks.map(u32::from),
        triggers.map(|v| Some(u32::from(v))),
        hat,
        &usages[..n],
    ))
}

/// Turns the decoded fields into the title's pad state.
///
/// Sony button usage order: 1 Square -> X, 2 Cross -> A, 3 Circle -> B,
/// 4 Triangle -> Y, 5 L1 -> LB, 6 R1 -> RB, 7 L2 (digital fallback),
/// 8 R2 (digital fallback), 9 Create/Share -> View, 10 Options -> Menu,
/// 11 L3 -> LS, 12 R3 -> RS, 13 PS -> Menu, 14 Touchpad Click -> View.
fn state(sticks: [u32; 4], triggers: [Option<u32>; 2], hat: u32, usages: &[u16]) -> Reading {
    let centered = |v: u32| ((f32::from(v as u8) - 127.5) / 127.5).clamp(-1.0, 1.0);
    let mut buttons = 0u32;
    let mut l2_digital = false;
    let mut r2_digital = false;
    for &usage in usages {
        match usage {
            1 => buttons |= X,              // Square
            2 => buttons |= A,              // Cross
            3 => buttons |= B,              // Circle
            4 => buttons |= Y,              // Triangle
            5 => buttons |= LEFT_SHOULDER,  // L1
            6 => buttons |= RIGHT_SHOULDER, // R1
            7 => l2_digital = true,         // L2 digital
            8 => r2_digital = true,         // R2 digital
            9 => buttons |= VIEW,           // Create / Share
            10 => buttons |= MENU,          // Options
            11 => buttons |= LEFT_STICK,    // L3
            12 => buttons |= RIGHT_STICK,   // R3
            13 => buttons |= MENU,          // PS
            14 => buttons |= VIEW,          // Touchpad Click (GTA camera/menu)
            _ => {}
        }
    }
    // 0 is up and the directions run clockwise; 8..=15 is released.
    buttons |= match hat {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => DOWN | RIGHT,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => UP | LEFT,
        _ => 0,
    };
    let trigger = |analog: Option<u32>, digital: bool| match analog {
        Some(v) if v > 0 => f32::from(v as u8) / 255.0,
        _ if digital => 1.0,
        _ => 0.0,
    };
    Reading {
        buttons,
        left_trigger: trigger(triggers[0], l2_digital),
        right_trigger: trigger(triggers[1], r2_digital),
        left_x: centered(sticks[0]),
        // HID Y axes grow downwards; Xbox GameInput sticks grow upwards.
        left_y: -centered(sticks[1]),
        right_x: centered(sticks[2]),
        right_y: -centered(sticks[3]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTER: [u32; 4] = [128, 128, 128, 128];
    const UP_NEUTRAL: u32 = 8;

    fn pad(usages: &[u16], hat: u32) -> Reading {
        state(CENTER, [Some(0), Some(0)], hat, usages)
    }

    #[test]
    fn sony_product_ids_cover_ps4_and_ps5() {
        assert_eq!(model_for_product(SONY, DUALSENSE).map(|m| m.0), Some(Model::DualSense));
        assert_eq!(model_for_product(SONY, DUALSENSE_EDGE).map(|m| m.0), Some(Model::DualSense));
        assert_eq!(model_for_product(SONY, DUALSHOCK4_V1).map(|m| m.0), Some(Model::DualShock4));
        assert_eq!(model_for_product(SONY, DUALSHOCK4_V2).map(|m| m.0), Some(Model::DualShock4));
        assert_eq!(model_for_product(SONY, DUALSHOCK4_DONGLE).map(|m| m.0), Some(Model::DualShock4));
        assert_eq!(model_for_product(0x045e, DUALSENSE), None);
        assert_eq!(model_for_product(SONY, 0x9999), None);
    }

    #[test]
    fn cross_circle_square_and_triangle_map() {
        assert_eq!(pad(&[2], UP_NEUTRAL).buttons, A);
        assert_eq!(pad(&[3], UP_NEUTRAL).buttons, B);
        assert_eq!(pad(&[1], UP_NEUTRAL).buttons, X);
        assert_eq!(pad(&[4], UP_NEUTRAL).buttons, Y);
    }

    #[test]
    fn shoulders_system_touchpad_and_stick_clicks_map() {
        assert_eq!(
            pad(&[5, 6, 9, 10, 11, 12, 13], UP_NEUTRAL).buttons,
            LEFT_SHOULDER | RIGHT_SHOULDER | VIEW | MENU | LEFT_STICK | RIGHT_STICK
        );
        // Touchpad click maps to VIEW (Xbox View / GTA camera & interaction menu).
        assert_eq!(pad(&[14], UP_NEUTRAL).buttons, VIEW);
    }

    #[test]
    fn hat_directions_run_clockwise_from_up() {
        assert_eq!(pad(&[], 0).buttons, UP);
        assert_eq!(pad(&[], 1).buttons, UP | RIGHT);
        assert_eq!(pad(&[], 2).buttons, RIGHT);
        assert_eq!(pad(&[], 3).buttons, DOWN | RIGHT);
        assert_eq!(pad(&[], 4).buttons, DOWN);
        assert_eq!(pad(&[], 5).buttons, DOWN | LEFT);
        assert_eq!(pad(&[], 6).buttons, LEFT);
        assert_eq!(pad(&[], 7).buttons, UP | LEFT);
        assert_eq!(pad(&[], 8).buttons, 0);
    }

    #[test]
    fn sticks_are_centered_and_signed() {
        let r = state(CENTER, [Some(0), Some(0)], UP_NEUTRAL, &[]);
        assert!(r.left_x.abs() < 0.01 && r.left_y.abs() < 0.01);
        assert!(r.right_x.abs() < 0.01 && r.right_y.abs() < 0.01);
        let r = state([255, 0, 0, 255], [Some(0), Some(0)], UP_NEUTRAL, &[]);
        assert_eq!((r.left_x, r.left_y), (1.0, 1.0));
        assert_eq!((r.right_x, r.right_y), (-1.0, -1.0));
    }

    #[test]
    fn triggers_support_analog_and_digital_fallback() {
        let r = state(CENTER, [Some(255), Some(0)], UP_NEUTRAL, &[]);
        assert_eq!((r.left_trigger, r.right_trigger), (1.0, 0.0));
        let r = state(CENTER, [None, Some(0)], UP_NEUTRAL, &[7, 8]);
        assert_eq!((r.left_trigger, r.right_trigger), (1.0, 1.0));
    }

    #[test]
    fn usb_and_bluetooth_input_reports_are_accepted() {
        assert!(input_report(Model::DualSense, &[0x01, 0]));
        assert!(input_report(Model::DualSense, &[0x31, 0]));
        assert!(!input_report(Model::DualSense, &[0x11, 0]));
        assert!(input_report(Model::DualShock4, &[0x01, 0]));
        assert!(input_report(Model::DualShock4, &[0x11, 0]));
        assert!(!input_report(Model::DualShock4, &[0x31, 0]));
        assert!(!input_report(Model::DualSense, &[]));
    }

    #[test]
    fn raw_fallback_parses_dualsense_bt_and_dualshock4_bt_and_usb() {
        // DualSense BT extended report (0x31): LX=255, LY=0, RX=128, RY=128, L2=255, R2=0,
        // hat=2 (Right) + Cross (0x20), L1 (0x01) + Options (0x20), Touchpad (0x02).
        let mut ds_bt = [0u8; 78];
        ds_bt[0] = 0x31;
        ds_bt[2] = 255;
        ds_bt[3] = 0;
        ds_bt[4] = 128;
        ds_bt[5] = 128;
        ds_bt[6] = 255;
        ds_bt[7] = 0;
        ds_bt[9] = 0x20 | 2;
        ds_bt[10] = 0x01 | 0x20;
        ds_bt[11] = 0x02;
        let r = parse_raw(Model::DualSense, &ds_bt).unwrap();
        assert_eq!(r.buttons, A | RIGHT | LEFT_SHOULDER | MENU | VIEW);
        assert_eq!((r.left_x, r.left_y, r.left_trigger, r.right_trigger), (1.0, 1.0, 1.0, 0.0));

        // DualShock 4 BT extended report (0x11): sticks at 3..7, buttons at 7..10, triggers at 10..12.
        let mut ds4_bt = [0u8; 78];
        ds4_bt[0] = 0x11;
        ds4_bt[3] = 0;
        ds4_bt[4] = 255;
        ds4_bt[5] = 128;
        ds4_bt[6] = 128;
        ds4_bt[7] = 0x40 | 0; // Circle + Up
        ds4_bt[8] = 0x02 | 0x40; // R1 + L3
        ds4_bt[9] = 0x02; // Touchpad
        ds4_bt[10] = 0;
        ds4_bt[11] = 255;
        let r = parse_raw(Model::DualShock4, &ds4_bt).unwrap();
        assert_eq!(r.buttons, B | UP | RIGHT_SHOULDER | LEFT_STICK | VIEW);
        assert_eq!((r.left_x, r.left_y, r.left_trigger, r.right_trigger), (-1.0, -1.0, 0.0, 1.0));

        // DualShock 4 USB report (0x01): sticks at 1..5, buttons at 5..8, triggers at 8..10.
        let mut ds4_usb = [0u8; 64];
        ds4_usb[0] = 0x01;
        ds4_usb[1] = 128;
        ds4_usb[2] = 128;
        ds4_usb[3] = 255;
        ds4_usb[4] = 0;
        ds4_usb[5] = 0x80 | 8; // Triangle + neutral hat
        ds4_usb[6] = 0x10; // Share
        ds4_usb[8] = 128;
        ds4_usb[9] = 255;
        let r = parse_raw(Model::DualShock4, &ds4_usb).unwrap();
        assert_eq!(r.buttons, Y | VIEW);
        assert_eq!((r.right_x, r.right_y, r.right_trigger), (1.0, 1.0, 1.0));
        assert!((r.left_trigger - 128.0 / 255.0).abs() < 1e-4);
    }

    #[test]
    fn usb_rumble_reports_match_sony_wire_format() {
        let ds = usb_rumble_report(Model::DualSense, 0xab00, 0x3400, 48).unwrap();
        assert_eq!(ds.len(), 48);
        assert_eq!(&ds[..5], &[0x02, 0x03, 0x00, 0x34, 0xab]);

        let ds4 = usb_rumble_report(Model::DualShock4, 0xcd00, 0x1200, 32).unwrap();
        assert_eq!(ds4.len(), 32);
        assert_eq!(&ds4[..6], &[0x05, 0x01, 0x00, 0x00, 0x12, 0xcd]);

        // Bluetooth output report lengths (e.g. 78) do not emit raw USB packets.
        assert!(usb_rumble_report(Model::DualSense, 0xffff, 0xffff, 78).is_none());
        assert!(usb_rumble_report(Model::DualShock4, 0xffff, 0xffff, 78).is_none());
    }

    /// Diagnostic scan: lists HID interfaces and tests opening a PlayStation pad.
    /// `cargo test -p victory-hle --lib dualsense -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn lists_and_opens_hid_devices() {
        let paths = device_paths();
        println!("hid interfaces: {}", paths.len());
        for path in &paths {
            println!("  {}", String::from_utf16_lossy(path));
        }
        match open_pad() {
            Some(pad) => println!(
                "opened {}: input={} output={} writable={}",
                pad.name, pad.input_len, pad.output_len, pad.writable
            ),
            None => println!("no PlayStation controller opened"),
        }
    }
}
