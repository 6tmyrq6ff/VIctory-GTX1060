# VIctory-GTX 1080 Ti

VIctory runs an Xbox Series title on Windows using Direct3D 12 and game files you supply. This edition brings together work from several projects and is currently optimized for the **NVIDIA GeForce GTX 1080 Ti**. Its launcher and graphics settings reflect the results of running each project and bringing those results into one configuration for the 11 GB Pascal GPU.

## Gameplay on the GTX 1080 Ti

In this open-water scene facing the bridge, the frame rate held steady at around **10 FPS** on the GTX 1080 Ti with HLX FSR 4 enabled.

**Test machine:** Windows 11, Intel Core i5-12400, GTX 1080 Ti 11 GB, 16 GB DDR5.
![Gameplay on a GTX 1080 Ti showing a boat facing a bridge, sunlight reflected on the water, and the minimap in the lower left](docs/gtx-1080-ti-boat.png)
## Reference projects

| Repository | Role in this configuration |
| --- | --- |
| [DoubleGhosty/cool_fox](https://github.com/DoubleGhosty/cool_fox) | The base runtime, including the code that decides which graphics resources stay in GPU memory. |
| [Coldtrain/VIctory-RDNA2-Relay2](https://github.com/Coldtrain/VIctory-RDNA2-Relay2) | Reference for allocator exhaustion under sustained rendering. The GTX preset enables allocator trimming. |
| [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) | Reference for NVIDIA frame pacing and preparing buffers ahead of use. The GTX preset leaves the frame interval unlocked. |
| [lonewolf0622/HelixSR](https://github.com/lonewolf0622/HelixSR) | Supplies the optional HLX FSR 4 upscaler used by the launcher when configured. Frame generation is off by default. |

## Run the GTX 1080 Ti profile

From PowerShell in the repository root, set the game directory to the folder containing your own `game_scarlett_master.exe`. Choose a writable cache directory outside the checkout. The launcher and shader pre-cache script both use these paths.

```powershell
$env:VICTORY_GAME_DIR = 'D:\Games\MyDump'
$env:VICTORY_CACHE_DIR = 'D:\Caches\VIctory'
cargo build --release --locked -p victory
.\Play-VIctory-1080Ti.cmd
```

The default Series S profile outputs 1920 × 1080 and reserves 1,536 MB for render targets. To reduce the output resolution, pass `900p` (1664 × 936) or `720p` (1280 × 720). Use `safe` to troubleshoot rendering with conservative settings.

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
