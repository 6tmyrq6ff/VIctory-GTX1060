# VIctory-GTX 1080 Ti

VIctory runs an Xbox Series title on Windows using Direct3D 12 and game files you supply. This edition brings together work from several projects and is currently optimized for the **NVIDIA GeForce GTX 1080 Ti**. Its launcher and graphics settings reflect the results of running each project and bringing those results into one configuration for the 11 GB Pascal GPU.

## Current Status on the GTX 1080 Ti

**Test machine:** Windows 11, Intel Core i5-12400 (6C/12T), NVIDIA GeForce GTX 1080 Ti 11 GB (Pascal GP102, PCIe 3.0), 16 GB DDR5-4800.

### What works well right now
- **Native 1080p + 3x Multi-Frame Generation:** The default Series S profile renders at native **1920 × 1080** with **HelixSR HLX FSR 4 Native AA** (RCAS `0.25`) and **HelixSR-FG 3x** (`nvngx_dlssg.dll`, 2 interpolated frames at `t = 1/3, 2/3` + 1 real frame via an async triple-buffered pacer). In the open-water boat scene facing the bridge, base rendering holds around **9–11 FPS** while displayed output reaches **~26–30 FPS**, with the Series S UI overlay (minimap, subtitles, HUD) composited crisply on every frame.
- **Pascal GPU visual & stability fixes:** Software Mesh Shader emulation (`CS+VS` + batched indirect args) and `SV_Barycentrics` run cleanly with `VICTORY_CARD_AWAKE=0` (required on Pascal to avoid compute queue stalls). Lighting, shadows, water reflections, and character/world texture stability incorporate fixes from `ProjectLeonida/mandy` and `tyr0nsur/Darner` (PR #302 thin-list upload & heap ordering).
- **Release-mode Stats Panel (`F3`):** Ported Darner's translucent on-screen Stats Panel (`F3` to toggle, top-right, 50% opacity) showing rendered & 3x shown FPS, 1% low (`LONGEST`), scene/output resolution, GPU busy/draws/dropped, RAM/VRAM/Shared/Commit telemetry, 4 scrolling graphs, and `SUBMIT` (`CPY`/`TEX`/`CRD`/`HPS`/`WCH`/`HST`/`PRP`/`BCK`) + `VRAM` breakdown bars.
- **16 GB RAM & latency optimizations:** File-backed zero-commit CPU mirrors (`VICTORY_CARD_CPU_FILE=1`) plus zero-I/O soft working-set trimming (`VICTORY_RAM_TRIM=soft`, `VICTORY_RAM_TRIM_SKIP_OWN=1`) reduced game RAM commit from ~18.4 GB down to ~14.2 GB (raising free commit from ~2.8 GB to ~6.9 GB). Low-latency pacing (`VICTORY_LOW_LATENCY=1` with DXGI `FRAME_LATENCY_WAITABLE_OBJECT`, Reflex-style present-fence backpressure, Pacer stale-frame shedding, and `VICTORY_SUBMIT_FRAMES=0`), batched dynamic descriptor slot release, Darner PR #148 forced fence unblocking, and 6C/12T thread right-sizing improve responsiveness and 1% lows.
- **Window resizing & fullscreen:** Fixed `DXGI_ERROR_INVALID_CALL (0x887A0001)` during window resize/drag by releasing all Pacer & Presenter back-buffer references and idling the direct queue before `ResizeBuffers`. Press `F11` or `Alt+Enter` anytime for 16:9 borderless fullscreen.

### Known limitations
- **Base FPS ceiling on Pascal + 6C/12T:** Base render rate (~9–11 FPS at native 1080p) is still bounded by CPU submission/write-watch overhead (`WCH`) and Pascal software Mesh Shader emulation; use the `900p` or `720p` launcher presets for higher base FPS.
- **Do not cap FidelityFX `max_render` below output:** Keeping `VICTORY_FFX_MAX_SCALED=0` is required—patching the title's FidelityFX maximum render size (`+0x28ef6f0`) below output causes the title to abort lighting/post-processing and display only HUD/subtitles over a black 3D world.
- **Optional 4K UI overlay tip:** On Series S, the title's `settings.xml` defaults `<uiResolution>` to `3840x2160`. Lowering it to `1920x1080` saves ~100 MB VRAM and per-subframe UI copy/sampling bandwidth at 1080p.

![Gameplay on a GTX 1080 Ti showing a boat facing a bridge, sunlight reflected on the water, and the minimap in the lower left](docs/gtx-1080-ti-boat.png)

## Reference projects

| Repository | Role in this configuration |
| --- | --- |
| [DoubleGhosty/cool_fox](https://github.com/DoubleGhosty/cool_fox) | Base runtime and pareto GPU residency architecture. |
| [tyr0nsur/Darner](https://github.com/tyr0nsur/Darner) | Release-mode Stats Panel (`F3`), file-backed zero-commit CPU mirrors (`fileback.rs`), incremental soft working-set trim (`ramtrim.rs`), thin-list submission-order upload/heap hoisting (PR #302), forced async queue fence unblocking (PR #148), O(1) `table_same` (PR #311), write-watch cost tuning (`askcost`), shape cache, and dynamic descriptor batch release ideas. |
| [ProjectLeonida/mandy](https://github.com/ProjectLeonida/mandy) | Visual detail & lighting improvements (`CS_SpatialFilterAlpha`, indirect `CS_UpdateHistory`, depth-companion Resolve, near-surface ambient shading, specular/reflection guards, motion-blur downsample filtering), Series S enlarged render-target/transient memory budgets (PR #2900), simulation max-step ceiling (`VICTORY_SIM_MAX_STEP_MS`, after `kylepelham/El1xr`), and `FSR_MAX_SCALED` black-world findings. |
| [lonewolf0622/HelixSR](https://github.com/lonewolf0622/HelixSR) | Supplies HLX FSR 4 upscaling (`amd_fidelityfx_upscaler_dx12.dll`) and Pascal-compatible HelixSR-FG 3x (2x–6x) multi-frame generation (`nvngx_dlssg.dll`). |
| [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) | NVIDIA frame pacing, buffer prefetch (`VICTORY_BUFFERS_AHEAD`), in-place/fine heap sync, dark-interior ambient floor (PR #475), and AMD FSR 3.1 frame generation reference. |
| [Coldtrain/VIctory-RDNA2-Relay2](https://github.com/Coldtrain/VIctory-RDNA2-Relay2) | Reference for Relay2 submission handling and allocator exhaustion under sustained rendering. |
| **ReVIctory** (referenced upstream) | Streaming and cutscene-to-gameplay hitch fixes (`VICTORY_BAKE_PICKS`, `VICTORY_TABLE_PARTS`, `VICTORY_PLACED_THROUGH`, `VICTORY_PRESENT_ALONE`, `VICTORY_ASK_NEAR`, `VICTORY_SWEEP_FIRST`, `VICTORY_VRAM_RESERVE`). |
| **skornuta/victory-memory-stack** | Command allocator trimming (`VICTORY_ALLOCATOR_TRIM`) and indirect budget packing (`VICTORY_BUDGET_PACK`). |

## Run the GTX 1080 Ti profile

From PowerShell in the repository root, set the game directory to the folder containing your own `game_scarlett_master.exe`. Choose a writable cache directory outside the checkout. The launcher and shader pre-cache script both use these paths.

```powershell
$env:VICTORY_GAME_DIR = 'D:\Games\MyDump'
$env:VICTORY_CACHE_DIR = 'D:\Caches\VIctory'
# On Windows 11, build the standard runner first. On Windows 10, skip this line.
cargo build --release --locked -p victory
.\Play-VIctory-1080Ti.cmd
```

The default Series S profile (`1080p` / `native`) outputs native **1920 × 1080** with HLX FSR 4 Native AA, **HelixSR-FG 3x** multi-frame generation, low-latency pacing, and the **Darner Stats Panel (`F3`)**, reserving 1,792 MB for render targets. Additional presets: `900p` (1664 × 936), `720p` (1280 × 720), `seriesx` (Series X 1080p at 0.75 scale), `warm` (pre-compile cached pipelines), `safe` (conservative stability mode, FG & Panel off), and `debug` (D3D12 Debug Layer). Press `F3` to toggle the Stats Panel and `F11` or `Alt+Enter` for 16:9 borderless fullscreen.

On an updated Windows 10 x64 installation, run the launcher directly. On first use it downloads Microsoft's DirectX 12 Agility SDK 1.615.1 and builds the Windows 10 runner with the project's Rust/MSVC toolchain. The runtime supports the Shader Model 6.6 descriptor-heap flags (`0xC00`) used by the renderer.

To prepare the files on another Windows PC or rebuild after source changes, run the following command from the repository root. For offline use, copy `victory.exe` and its adjacent `D3D12` folder together into `target\x86_64-pc-windows-msvc\win10\` under the launcher directory.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build-win10.ps1
```

To enable HelixSR from a custom installation, set `VICTORY_FIDELITYFX_DIR` to the folder containing `amd_fidelityfx_upscaler_dx12.dll` before launching. Without an external upscaler, the launcher falls back to the title's console DLL.

## Upstream acknowledgements

- **codec-d / CGBJ:** Original `cool_fox` runtime and pareto residency architecture.
- **AvatarManz (VIctory-7900XTX):** Multi-threaded command list recording, framerate unlocking, and renderer ports.
- **DexNom:** Wave64 lowering, scalar recovery, and shader structure passes.
- **Belobug:** Ambient lighting and integer target blend protections.
- **Marvisak & fxceless:** Foundational VIctory compatibility layer.

## Diagnostic build

For the diagnostic launcher, copy the example configuration and edit `victory.toml` to point to your external game and cache directories.

```powershell
copy victory.example.toml victory.toml      # then set your paths, outside this folder
cargo build --locked --profile diag -p victory --features diagnostics
scripts\play.ps1 -Exe <path of your copy's executable>
```

`scripts\play.ps1 -Safe` leaves out the newest, faster ways; try it first when
something is wrong. `-RayTracing` turns the title's ray-traced indirect light on.

Before the first run, ahead of time (both can be stopped and go on later):

```powershell
target\diag\victory.exe shaders <the shader archives>   # every shader translated, minutes
target\diag\victory.exe warm --used                     # pipelines earlier runs drew with, for a new driver or build
```

Commands, debugging switches and upstream's own description:
[docs/README-fxceless.md](docs/README-fxceless.md). Every `VICTORY_...` switch is
described in a comment where it is read.

## What is different here

The runtime changes below are documented with timings from a Radeon RX 7900 XTX running the Series X profile at 1440p. [Read the measurements and test setup](docs/findings.md).

- **List calls are written down, not carried out, on the title's threads**
  (`VICTORY_THIN`): eight threads of ours translate them.
- **Submissions are prepared by a thread of ours and joined**
  (`VICTORY_ASYNC_SUBMIT`, `VICTORY_JOIN_PARTS`), with what can be spread over
  threads spread: refreshes, compares (AVX2), descriptor records, landings.
- **What shaders wrote comes back beside the write guards**, by the dwords that
  changed, on a thread of its own (`VICTORY_RELAY`, `VICTORY_LAND`).
- **Buffer fills that need bytes still on the card are done on the card**
  (`VICTORY_CARD_STEPS`) instead of waiting for it.
- **The title's writes are caught more cheaply**: one view opened at a fault,
  blocks that rest, places in the title's code that look before they write.
- **Textures go up on a copy queue of their own** and a slot shows one only after
  its upload ran, which also ended a device loss that came every 15 minutes or so.
- **Boats float**: textures that shaders write and the title's CPU reads go back
  to title memory (from fxceless and Geckomacabre, on by default here).
- **Frame record and replay** with per-pass times and shader variants compared
  turn by turn ([docs/replay.md](docs/replay.md)).

## Credits

Co-Authored-By: gemini4 neon

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors: the loader, the runtime services, the Direct3D 12 back end and
  the shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**: the fork
  this one started from, and the people whose pull requests it carries.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**: ray tracing fixes,
  cube gradients, sparse textures.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**:
  the ambient light idea, pipeline workers, and work by romainhedouin.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)**: the guard over
  every view of a page (with Spexivus, joroyt and tightfall), and Joshua Odom's
  reads into title memory.
- **Geckomacabre** and **cxy0072019-sketch**: the texture read-back.
- **[XCL](https://github.com/ivall/xcl)** (GPL-2.0-only) was read for how the same
  title behaves under another layer; no code of it is here.
- This fork's changes were made with [Claude Code](https://claude.com/claude-code).

## License

The project code uses [GPL-3.0-or-later](LICENSE). The [asset policy](docs/asset-policy.md) identifies the BCPack tables and gameplay screenshot separately.
