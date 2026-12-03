//! Translucent overlay blend pass for the Stats Panel (`VICTORY_PANEL_SEE`:
//! 0–100 percent see-through background while keeping text & bars 100% solid).
//! Ported from `tyr0nsur/Darner` including PR #304 (`2310b05`) clamped pixel
//! reads to prevent OOB root-SRV faults on odd-x top-right helper lanes.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use super::{Host, HostList, transition};

pub(super) const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0)"
cbuffer Set : register(b0) { uint left; uint top; uint pitch; uint linear_light; float solid; uint wide; uint high; uint pad0; };
ByteAddressBuffer picture : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target {
    // Clamp pixel coordinate inside box bounds so 2x2 quad helper lanes on odd-x
    // top-right edges never underflow unsigned offsets on a root SRV (#277 / PR #304).
    uint2 p = uint2(clamp(int2(at.xy) - int2(left, top), int2(0, 0), int2(wide, high) - 1));
    uint word = picture.Load(p.y * pitch + p.x * 4);
    float4 c = float4(word & 255, (word >> 8) & 255, (word >> 16) & 255, word >> 24) / 255.0;
    if (linear_light != 0) {
        float3 lo = c.rgb / 12.92;
        float3 hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        c.rgb = lerp(hi, lo, step(c.rgb, 0.04045));
    }
    return float4(c.rgb, c.a > 0.5 ? 1.0 : solid);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    ps: Vec<u8>,
    made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 root signatures, bytecode, and PSOs are free-threaded.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let made = || -> windows::core::Result<Pass> {
            let vs = super::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
            let ps = super::compile(SOURCE, s!("shade"), s!("ps_5_1"))?;
            // SAFETY: embedded `[RootSignature]` in compiled pixel shader blob.
            let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
            Ok(Pass { root, vs, ps, made: Mutex::default() })
        };
        made()
            .inspect_err(|e| tracing::warn!(error = %e, "no see-through draw for the stats panel: drawing solid"))
            .ok()
    })
    .as_ref()
}

impl Pass {
    fn pipeline(&self, host: &Host, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pipeline)) = made.iter().find(|m| m.0 == format.0) {
            return pipeline.clone();
        }
        let pipeline = self
            .make(host, format)
            .inspect_err(|e| tracing::warn!(error = %e, format = format.0, "no see-through pipeline for this back buffer format"))
            .ok();
        made.push((format.0, pipeline.clone()));
        pipeline
    }

    fn make(&self, host: &Host, format: DXGI_FORMAT) -> windows::core::Result<ID3D12PipelineState> {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0x7,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        // SAFETY: live root signature and shader bytecode slices.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&self.vs[..]),
                PS: code(&self.ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Background opacity (0.0..=1.0) from `VICTORY_PANEL_SEE` (percent see-through,
/// e.g. `50` -> 50% translucent background; `0` -> opaque CopyTextureRegion).
/// Defaults to 50% translucent (`Some(0.50)`) when unset.
pub(super) fn solid() -> Option<f32> {
    static VAL: OnceLock<Option<f32>> = OnceLock::new();
    *VAL.get_or_init(|| match std::env::var("VICTORY_PANEL_SEE") {
        Ok(raw) => {
            let see: f32 = raw.trim().parse().ok()?;
            (see > 0.0).then(|| 1.0 - see.clamp(0.0, 100.0) / 100.0)
        }
        Err(_) => Some(0.50),
    })
}

pub(super) fn takes(format: DXGI_FORMAT) -> bool {
    [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    ]
    .contains(&format)
}

/// Blends `picture` (RGBA8 rows of `pitch` bytes in `PIXEL_SHADER_RESOURCE`)
/// over `back` (entering and leaving in `COPY_DEST`) at `at` with background
/// opacity `solid`.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    host: &Host,
    list: &HostList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    (width, height): (u32, u32),
    picture: &ID3D12Resource,
    pitch: u32,
    at: (u32, u32),
    size: (u32, u32),
    solid: f32,
) -> bool {
    if !takes(format) || at.0 >= width || at.1 >= height {
        return false;
    }
    let Some(pass) = pass(host) else { return false };
    let Some(pipeline) = pass.pipeline(host, format) else { return false };
    let rtv = host.rtv(Some(back), None);
    let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
    let words = [
        at.0,
        at.1,
        pitch,
        linear,
        solid.to_bits(),
        size.0.max(1),
        size.1.max(1),
        0,
    ];
    let rect = RECT {
        left: at.0 as i32,
        top: at.1 as i32,
        right: (at.0 + size.0).min(width) as i32,
        bottom: (at.1 + size.1).min(height) as i32,
    };
    list.keep(&pipeline);
    let l = &list.list;
    // SAFETY: open command list, live resources, process-lifetime PSO/root.
    unsafe {
        l.ResourceBarrier(&[transition(
            back,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )]);
        l.SetGraphicsRootSignature(&pass.root);
        l.SetPipelineState(&pipeline);
        l.SetGraphicsRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        l.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[rect]);
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        l.DrawInstanced(3, 1, 0, 0);
        l.ResourceBarrier(&[transition(
            back,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn see_through_shader_compiles() {
        super::super::compile(SOURCE, s!("corner"), s!("vs_5_1")).expect("vertex shader");
        super::super::compile(SOURCE, s!("shade"), s!("ps_5_1")).expect("pixel shader");
    }
}
