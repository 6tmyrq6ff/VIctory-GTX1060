//! GDI anti-aliased canvas, theme palette, scaling helpers, and swapchain pixel
//! encoders for the on-screen Stats Panel (ported from `tyr0nsur/Darner`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Dxgi::Common::*;

/// An sRGB colour (0 to 255 each).
pub(super) type Rgb = (u8, u8, u8);

/// Font families: headings and monospaced aligned columns.
#[allow(dead_code)]
pub(super) const HEAD: &str = "Segoe UI";
pub(super) const MONO: &str = "Consolas";

/// Darner's Stats Panel theme palette.
pub(super) mod theme {
    use super::Rgb;
    pub const BG: Rgb = (17, 13, 28);
    pub const BORDER: Rgb = (58, 43, 82);
    pub const DIVIDER: Rgb = (42, 32, 61);
    #[allow(dead_code)]
    pub const ROW_HI: Rgb = (35, 26, 56);
    pub const GRAPH_BG: Rgb = (24, 18, 40);
    pub const PINK: Rgb = (255, 79, 163);
    pub const CYAN: Rgb = (92, 235, 255);
    pub const MINT: Rgb = (92, 255, 184);
    pub const AMBER: Rgb = (255, 184, 92);
    pub const CORAL: Rgb = (255, 110, 140);
    pub const TEXT: Rgb = (232, 226, 244);
    pub const LABEL: Rgb = (198, 190, 218);
    pub const MUTED: Rgb = (146, 136, 172);
    pub const SHADOW: Rgb = (5, 3, 10);
}

/// UI scale in percent for a frame `height` lines high: ~117% at 1080p, clamped
/// between 95% and 275%. Override with `VICTORY_UI_PCT` (>= 50).
pub(super) fn scale_for(height: u32, over: Option<u32>) -> u32 {
    over.filter(|&pct| pct >= 50)
        .map_or_else(|| (height * 117 / 1080).clamp(95, 275), |pct| pct.min(400))
}

pub(super) fn ui_scale(height: u32) -> u32 {
    static OVER: OnceLock<Option<u32>> = OnceLock::new();
    scale_for(
        height,
        *OVER.get_or_init(|| {
            std::env::var("VICTORY_UI_PCT")
                .ok()
                .and_then(|v| v.trim().parse().ok())
        }),
    )
}

pub(super) const fn s(base: u32, pct: u32) -> u32 {
    (base * pct + 50) / 100
}

pub(super) const fn text_px(base: u32, pct: u32) -> u32 {
    let px = s(base, pct);
    if px < SMALLEST { SMALLEST } else { px }
}

pub(super) const fn layout_scale(pct: u32) -> u32 {
    if pct < LEAST_LAYOUT { LEAST_LAYOUT } else { pct }
}

const LEAST_LAYOUT: u32 = 73;

pub(super) const fn border(pct: u32) -> u32 {
    if pct < 200 { 1 } else { pct / 100 }
}

pub(super) const fn shadow(pct: u32) -> i32 {
    if pct < 220 { 1 } else { (pct / 110) as i32 }
}

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_pels_per_meter: i32,
    y_pels_per_meter: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    header: BitmapInfoHeader,
    colors: [u32; 1],
}

#[repr(C)]
struct GdiSize {
    cx: i32,
    cy: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
    fn DeleteDC(hdc: *mut c_void) -> i32;
    fn CreateDIBSection(
        hdc: *mut c_void,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> *mut c_void;
    fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn DeleteObject(object: *mut c_void) -> i32;
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> *mut c_void;
    fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
    fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
    fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
    fn GetTextExtentPoint32W(hdc: *mut c_void, text: *const u16, count: i32, size: *mut GdiSize) -> i32;
    fn GdiFlush() -> i32;
}

const TRANSPARENT: i32 = 1;
const ANTIALIASED_QUALITY: u32 = 4;
const FW_NORMAL: i32 = 400;
const FW_BOLD: i32 = 700;
const SMALLEST: u32 = 8;

fn colorref((r, g, b): Rgb) -> u32 {
    u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Face {
    pub(super) name: &'static str,
    pub(super) px: u32,
    pub(super) bold: bool,
}

impl Face {
    pub(super) const fn mono(px: u32, bold: bool) -> Face {
        Face { name: MONO, px, bold }
    }

    #[allow(dead_code)]
    pub(super) const fn head(px: u32) -> Face {
        Face { name: HEAD, px, bold: true }
    }
}

/// Top-down 32-bpp GDI DIB canvas (BGRA memory order).
pub(super) struct Canvas {
    hdc: *mut c_void,
    bitmap: *mut c_void,
    old_bitmap: *mut c_void,
    bits: *mut u8,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl Canvas {
    pub(super) fn new(width: u32, height: u32) -> Option<Canvas> {
        if width == 0 || height == 0 {
            return None;
        }
        // SAFETY: allocates a private memory DC and top-down 32-bpp DIB freed in `Drop`.
        unsafe {
            let hdc = CreateCompatibleDC(std::ptr::null_mut());
            if hdc.is_null() {
                return None;
            }
            let info = BitmapInfo {
                header: BitmapInfoHeader {
                    size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    width: width as i32,
                    height: -(height as i32),
                    planes: 1,
                    bit_count: 32,
                    compression: 0,
                    size_image: 0,
                    x_pels_per_meter: 0,
                    y_pels_per_meter: 0,
                    clr_used: 0,
                    clr_important: 0,
                },
                colors: [0],
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(hdc, &info, 0, &mut bits, std::ptr::null_mut(), 0);
            if bitmap.is_null() || bits.is_null() {
                DeleteDC(hdc);
                return None;
            }
            let old_bitmap = SelectObject(hdc, bitmap);
            SetBkMode(hdc, TRANSPARENT);
            Some(Canvas {
                hdc,
                bitmap,
                old_bitmap,
                bits: bits.cast::<u8>(),
                width,
                height,
            })
        }
    }

    fn pixels(&self) -> &[u8] {
        // SAFETY: DIB section covers `width * height * 4` bytes; flushed before read.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts(self.bits, self.width as usize * self.height as usize * 4)
        }
    }

    fn pixels_mut(&mut self) -> &mut [u8] {
        // SAFETY: exclusive mutable access to our private DIB section.
        unsafe {
            GdiFlush();
            std::slice::from_raw_parts_mut(self.bits, self.width as usize * self.height as usize * 4)
        }
    }

    pub(super) fn clear(&mut self, (r, g, b): Rgb) {
        let px = [b, g, r, 0xFF];
        for chunk in self.pixels_mut().chunks_exact_mut(4) {
            chunk.copy_from_slice(&px);
        }
    }

    pub(super) fn fill_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32, (r, g, b): Rgb) {
        let (x0, x1) = (x0.min(self.width), x1.min(self.width));
        let (y0, y1) = (y0.min(self.height), y1.min(self.height));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let w = self.width as usize;
        let px = [b, g, r, 0xFF];
        let buf = self.pixels_mut();
        for y in y0..y1 {
            let row = y as usize * w * 4;
            for chunk in buf[row + x0 as usize * 4..row + x1 as usize * 4].chunks_exact_mut(4) {
                chunk.copy_from_slice(&px);
            }
        }
    }

    pub(super) fn stroke_border(&mut self, thickness: u32, height: u32, col: Rgb) {
        let t = thickness.max(1);
        let (w, h) = (self.width, height.min(self.height));
        self.fill_rect(0, 0, w, t, col);
        self.fill_rect(0, h.saturating_sub(t), w, h, col);
        self.fill_rect(0, 0, t, h, col);
        self.fill_rect(w.saturating_sub(t), 0, w, h, col);
    }

    pub(super) fn top_gradient_bar(&mut self, width: u32, bar_h: u32, left: Rgb, right: Rgb) {
        let w = width.min(self.width);
        let span = w.saturating_sub(1).max(1) as f32;
        let mix = |a: u8, b: u8, t: f32| (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round() as u8;
        for x in 0..w {
            let t = x as f32 / span;
            self.fill_rect(
                x,
                0,
                x + 1,
                bar_h,
                (mix(left.0, right.0, t), mix(left.1, right.1, t), mix(left.2, right.2, t)),
            );
        }
    }

    fn with_face<R>(&mut self, face: Face, drawn: impl FnOnce(*mut c_void) -> R) -> R {
        let name: Vec<u16> = face.name.encode_utf16().chain(Some(0)).collect();
        // SAFETY: temporary HFONT selected and deleted around `drawn`.
        unsafe {
            let font = CreateFontW(
                -(face.px.max(SMALLEST) as i32),
                0,
                0,
                0,
                if face.bold { FW_BOLD } else { FW_NORMAL },
                0,
                0,
                0,
                0,
                0,
                0,
                ANTIALIASED_QUALITY,
                0,
                name.as_ptr(),
            );
            let old = if font.is_null() {
                std::ptr::null_mut()
            } else {
                SelectObject(self.hdc, font)
            };
            let out = drawn(self.hdc);
            if !font.is_null() {
                SelectObject(self.hdc, old);
                DeleteObject(font);
            }
            out
        }
    }

    pub(super) fn text_width(&mut self, text: &str, face: Face) -> i32 {
        let utf16: Vec<u16> = text.encode_utf16().collect();
        if utf16.is_empty() {
            return 0;
        }
        self.with_face(face, |hdc| {
            let mut size = GdiSize { cx: 0, cy: 0 };
            // SAFETY: valid UTF-16 slice and output size struct.
            unsafe { GetTextExtentPoint32W(hdc, utf16.as_ptr(), utf16.len() as i32, &mut size) };
            size.cx
        })
    }

    pub(super) fn fitted<'a>(&mut self, text: &'a str, face: Face, room: i32) -> &'a str {
        let mut end = text.len();
        while end > 0 && self.text_width(&text[..end], face) > room {
            end = text[..end].char_indices().next_back().map_or(0, |(at, _)| at);
        }
        &text[..end]
    }

    pub(super) fn text(&mut self, x: i32, y: i32, text: &str, face: Face, color: Rgb, shadow: i32) {
        self.text_from(x, y, text, face, color, shadow, false);
    }

    pub(super) fn text_right(&mut self, right: i32, y: i32, text: &str, face: Face, color: Rgb, shadow: i32) {
        self.text_from(right, y, text, face, color, shadow, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn text_from(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        face: Face,
        color: Rgb,
        shadow: i32,
        from_right: bool,
    ) {
        let utf16: Vec<u16> = text.encode_utf16().collect();
        if utf16.is_empty() {
            return;
        }
        self.with_face(face, |hdc| {
            let count = utf16.len() as i32;
            // SAFETY: valid UTF-16 slice; GDI clips automatically to the bitmap bounds.
            unsafe {
                let x = if from_right {
                    let mut size = GdiSize { cx: 0, cy: 0 };
                    GetTextExtentPoint32W(hdc, utf16.as_ptr(), count, &mut size);
                    x - size.cx
                } else {
                    x
                };
                if shadow > 0 {
                    SetTextColor(hdc, colorref(theme::SHADOW));
                    TextOutW(hdc, x + shadow, y + shadow, utf16.as_ptr(), count);
                }
                SetTextColor(hdc, colorref(color));
                TextOutW(hdc, x, y, utf16.as_ptr(), count);
            }
        });
    }

    #[cfg(test)]
    pub(super) fn pixel(&self, x: u32, y: u32) -> Rgb {
        let at = (y as usize * self.width as usize + x as usize) * 4;
        let px = &self.pixels()[at..at + 4];
        (px[2], px[1], px[0])
    }

    pub(super) fn pack(&self, format: DXGI_FORMAT, pitch: usize) -> Option<Vec<u8>> {
        let each = bpp(format)? as usize;
        let (w, h) = (self.width as usize, self.height as usize);
        if pitch < w * each {
            return None;
        }
        let src = self.pixels();
        let mut out = vec![0u8; pitch * h];
        let halves: Vec<u16> = if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
            (0..=255).map(|c| half(linear(c))).collect()
        } else {
            Vec::new()
        };
        for y in 0..h {
            let from = &src[y * w * 4..(y + 1) * w * 4];
            let to = &mut out[y * pitch..y * pitch + w * each];
            for (s, d) in from.chunks_exact(4).zip(to.chunks_exact_mut(each)) {
                let (b, g, r) = (s[0], s[1], s[2]);
                match format {
                    DXGI_FORMAT_B8G8R8A8_UNORM => d.copy_from_slice(&[b, g, r, 0xFF]),
                    DXGI_FORMAT_R8G8B8A8_UNORM => d.copy_from_slice(&[r, g, b, 0xFF]),
                    DXGI_FORMAT_R10G10B10A2_UNORM => {
                        let word = ten(r) | (ten(g) << 10) | (ten(b) << 20) | (3 << 30);
                        d.copy_from_slice(&word.to_le_bytes());
                    }
                    _ => {
                        for (i, v) in [halves[r as usize], halves[g as usize], halves[b as usize], 0x3C00]
                            .into_iter()
                            .enumerate()
                        {
                            d[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
        }
        Some(out)
    }

    /// Packs 8-bit RGBA (sRGB) for see-through blending (`overlay.rs`):
    /// alpha 0 where the pixel equals `clear` (background), 255 everywhere else.
    pub(super) fn pack_see(&self, pitch: usize, clear: Rgb) -> Option<Vec<u8>> {
        let (w, h) = (self.width as usize, self.height as usize);
        if pitch < w * 4 {
            return None;
        }
        let src = self.pixels();
        let mut out = vec![0u8; pitch * h];
        for y in 0..h {
            let from = &src[y * w * 4..(y + 1) * w * 4];
            let to = &mut out[y * pitch..y * pitch + w * 4];
            for (s, d) in from.chunks_exact(4).zip(to.chunks_exact_mut(4)) {
                let rgb = (s[2], s[1], s[0]);
                d.copy_from_slice(&[rgb.0, rgb.1, rgb.2, if rgb == clear { 0 } else { 0xFF }]);
            }
        }
        Some(out)
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        // SAFETY: releases the GDI objects owned by this canvas in reverse order.
        unsafe {
            SelectObject(self.hdc, self.old_bitmap);
            DeleteObject(self.bitmap);
            DeleteDC(self.hdc);
        }
    }
}

fn ten(c: u8) -> u32 {
    u32::from(c) * 1023 / 255
}

fn linear(c: u8) -> f32 {
    let c = f32::from(c) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn half(v: f32) -> u16 {
    let v = v.clamp(0.0, 1.0);
    if v < 6.1e-5 {
        return (v / 5.96e-8).round() as u16;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x3FF;
    ((exp as u32) << 10 | mant) as u16
}

pub(super) fn bpp(format: DXGI_FORMAT) -> Option<u32> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => {
            Some(4)
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_and_canvas_text_pack_cleanly() {
        assert_eq!(scale_for(720, None), 95);
        assert_eq!(scale_for(1080, None), 117);
        assert_eq!(scale_for(1440, None), 156);
        let mut c = Canvas::new(160, 32).expect("canvas");
        c.clear(theme::BG);
        let face = Face::mono(14, false);
        let w = c.text_width("FPS 60.0", face);
        assert!(w > 20);
        c.text(8, 6, "FPS 60.0", face, theme::CYAN, 1);
        let packed = c.pack_see(1024, theme::BG).expect("pack_see");
        assert_eq!(packed.len(), 1024 * 32);
        assert_eq!(packed[3], 0);
        assert!((0..32usize).any(|y| (0..160usize).any(|x| packed[y * 1024 + x * 4 + 3] == 0xFF)));
    }
}
