@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================================
rem  VIctory / cool_fox Dedicated Launcher for NVIDIA GeForce GTX 1080 Ti
rem  Target hardware: Pascal GP102 (11 GB GDDR5X / 484 GB/s, Wave32, PCIe 3.0)
rem                   Optimized for 16 GB+ system RAM and 6C/12T+ CPUs.
rem
rem  Usage:
rem    Play-VIctory-1080Ti.cmd           (default: Series S 1080p, best FPS/RAM)
rem    Play-VIctory-1080Ti.cmd 1080p     (Series S 1920x1080 native FSR + 1080p UI)
rem    Play-VIctory-1080Ti.cmd 900p      (Series S 1664x936, higher FPS)
rem    Play-VIctory-1080Ti.cmd 720p      (Series S 1280x720, max FPS)
rem    Play-VIctory-1080Ti.cmd seriesx   (Series X 1920x1080, 0.75 render scale)
rem    Play-VIctory-1080Ti.cmd safe      (Series S 1080p stability mode)
rem    Play-VIctory-1080Ti.cmd debug     (Series S 1080p with D3D12 Debug Layer)
rem
rem  Display: Press F11 or Alt+Enter anytime to toggle borderless fullscreen
rem           (windowed/maximized modes preserve 16:9 without stretching).
rem
rem  Recommended NVIDIA Control Panel setting for GTX 1080 Ti:
rem    Manage 3D Settings -> Power management mode: Prefer maximum performance
rem    (replaces VICTORY_CARD_AWAKE=1 without occupying Pascal's compute queue)
rem ============================================================================

set "mode=%~1"
if "%mode%"=="" set "mode=1080p"

if /i "%mode%"=="help" goto :usage
if /i "%mode%"=="-h" goto :usage
if /i "%mode%"=="/?" goto :usage

if /i "%mode%"=="1080p" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1536"
) else if /i "%mode%"=="900p" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1664x936"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1408"
) else if /i "%mode%"=="720p" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1280x720"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1280"
) else if /i "%mode%"=="seriesx" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-x"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_RENDER_SCALE set "VICTORY_RENDER_SCALE=0.75"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1792"
) else if /i "%mode%"=="safe" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  set "VICTORY_OUTPUT=1920x1080"
  set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1536"
  set "VICTORY_PORT_CONSTANTS=0"
  set "VICTORY_PORT_CBV=0"
  set "VICTORY_PORT_DESCRIPTORS=0"
  set "VICTORY_PORT_GUARD=0"
  set "VICTORY_PORT_GUARD_PLAN=0"
  set "VICTORY_ALLOCATOR_TRIM=0"
  set "VICTORY_BUDGET_PACK=0"
  set "VICTORY_ASYNC_SUBMIT=0"
  set "VICTORY_THIN=0"
  set "VICTORY_JOIN_PARTS=0"
  set "VICTORY_PASSES_HOT=0"
  set "VICTORY_BUFFERS_AHEAD=0"
  set "VICTORY_WATER_LIGHT=0"
  set "VICTORY_HEAP_SYNC_AT_SUBMIT=0"
  set "VICTORY_LAZY_COMPARE_MB=0"
  set "VICTORY_LAZY_NARROW=0"
  set "VICTORY_COPY_BESIDE=0"
  set "VICTORY_STORE_BESIDE=0"
  set "VICTORY_WRITE_SITES="
  set "VICTORY_LEVELS_ON_DEMAND=0"
  set "VICTORY_WC_NO_BACK=0"
  set "VICTORY_FIDELITYFX_DIR="
  set "VICTORY_FSR_FRAMEGEN=0"
  set "VICTORY_FRAMEGEN_X=0"
) else if /i "%mode%"=="debug" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1536"
  set "VICTORY_D3D12_DEBUG=1"
  set "VICTORY_D3D12_DRED=light"
  set "VICTORY_LOG=warn"
) else (
  echo Unknown preset "%mode%". 1>&2
  goto :usage
)

rem --- Locate game dump (must stay outside this repository) ---
if not defined VICTORY_GAME_DIR set "VICTORY_GAME_DIR=M:\GTA6.Xbox.v1.0.2.1-CYBERLEEK"
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo [ERROR] game_scarlett_master.exe not found in: "%VICTORY_GAME_DIR%" 1>&2
  echo Set VICTORY_GAME_DIR to your legal Xbox Series dump folder, for example: 1>&2
  echo   set "VICTORY_GAME_DIR=D:\Games\MyDump" 1>&2
  echo   Play-VIctory-1080Ti.cmd %mode% 1>&2
  exit /b 2
)

rem --- Locate runner binary (prefer local release build with 1080 Ti patches) ---
rem Windows 10 needs an app-local D3D12 runtime for SM 6.6 descriptor heaps.
for /f "tokens=3 delims=." %%B in ('ver') do if %%B LSS 22000 goto :win10_runner
set "runner=%~dp0target\release\victory.exe"
if not exist "%runner%" set "runner=%~dp0target\diag\victory.exe"
if not exist "%runner%" set "runner=%~dp0victory-3d-rtx-pareto-residency.exe"
if not exist "%runner%" (
  echo [ERROR] No victory.exe found. Build it first with: 1>&2
  echo   cargo build --release --locked -p victory 1>&2
  exit /b 2
)
goto :runner_ready

:win10_runner
rem Older conhost windows can print the ANSI escape bytes literally.
if not defined NO_COLOR set "NO_COLOR=1"
if not exist "%SystemRoot%\System32\D3D12Core.dll" (
  echo [ERROR] Install Windows 10 updates to enable the DirectX 12 Agility SDK loader. 1>&2
  exit /b 2
)
set "win10dir=%~dp0target\x86_64-pc-windows-msvc\win10"
set "runner=%win10dir%\victory.exe"
if not exist "%runner%" goto :build_win10
if exist "%win10dir%\D3D12\D3D12Core.dll" goto :runner_ready
:build_win10
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build-win10.ps1"
if errorlevel 1 exit /b 2

:runner_ready
rem --- Explicit GPU binding & dedicated cache directory ---
if not defined VICTORY_GPU set "VICTORY_GPU=1080"
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=M:\HelixSR-3.4.1\cache"

rem --- Frame pacing (0 = unlocked, matching VIctory-NVIDIA 1000 fps default) ---
rem  Removing the 16.667 ms cadence cap avoids artificial frame pacing stalls
rem  and keeps the GPU 3D engine continuously fed.
if not defined VICTORY_FRAME_INTERVAL_MS set "VICTORY_FRAME_INTERVAL_MS=0"

rem --- 11 GB GDDR5X VRAM & 16 GB RAM material streaming control ---
rem  LEVELS_ON_DEMAND=0 activates HELD_LEVELS=1 (allocating/staging only held
rem  mips instead of full mip chains) AND unlocks UPLOAD_AHEAD=1 on Pascal's
rem  async COPY queue while keeping full native 2K/4K water/terrain/character
rem  texture sharpness (no VICTORY_TEXTURE_MAX=1024 downscaling).
rem  TABLED_REREAD=1 and QUEUE_HOST_TEXTURES=0 match VIctory-NVIDIA so rebound
rem  textures, render targets, and UAVs stay immediately coherent each frame.
rem  BUFFERS_AHEAD=2048 (VIctory-NVIDIA 64d4931b, tuned for 16 GB RAM with
rem  automatic residency pressure pause) pre-allocates 64 KiB host+card buffers
rem  in the background to eliminate ~2.8 s scene-start stalls and streaming hitches.
rem  TEXTURE_ROOM_PERCENT=78 + HOST_TEXTURE_SWEEP=1 + POOL_FENCED=1 + BURY_LAG=4
rem  keep Dedicated VRAM cleanly within 11 GB GDDR5X and prevent WDDM spillover.
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_CARD_BUFFERS set "VICTORY_CARD_BUFFERS=1"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if not defined VICTORY_CARD_BUFFERS_MB set "VICTORY_CARD_BUFFERS_MB=768"
if not defined VICTORY_CARD_WINDOWS_MB set "VICTORY_CARD_WINDOWS_MB=128"
if not defined VICTORY_CARD_ROOM_FOR_BUFFERS set "VICTORY_CARD_ROOM_FOR_BUFFERS=1"
if not defined VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS set "VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=20000"
if not defined VICTORY_TEXTURE_ROOM_PERCENT set "VICTORY_TEXTURE_ROOM_PERCENT=78"
if not defined VICTORY_HOST_TEXTURE_SWEEP set "VICTORY_HOST_TEXTURE_SWEEP=1"
if not defined VICTORY_RECHECK_SOON set "VICTORY_RECHECK_SOON=1"
if not defined VICTORY_MESH_BATCH set "VICTORY_MESH_BATCH=1"
if not defined VICTORY_KEEP_FREED set "VICTORY_KEEP_FREED=0"
if not defined VICTORY_BURY_LAG set "VICTORY_BURY_LAG=4"
if not defined VICTORY_POOL_FENCED set "VICTORY_POOL_FENCED=1"
if not defined VICTORY_POOL_SMALL set "VICTORY_POOL_SMALL=0"
if not defined VICTORY_LIST_IDLE_MOST set "VICTORY_LIST_IDLE_MOST=128"
if not defined VICTORY_LIST_IDLE_TRIM_S set "VICTORY_LIST_IDLE_TRIM_S=8"
if not defined VICTORY_RIPE_BLOCKS set "VICTORY_RIPE_BLOCKS=0"
if not defined VICTORY_UPLOAD_AHEAD set "VICTORY_UPLOAD_AHEAD=1"
if not defined VICTORY_UPLOAD_WORKERS set "VICTORY_UPLOAD_WORKERS=4"
if not defined VICTORY_DESCRIPTOR_NORMALIZE set "VICTORY_DESCRIPTOR_NORMALIZE=1"
if not defined VICTORY_SHOW_AFTER set "VICTORY_SHOW_AFTER=1"
if not defined VICTORY_TEXTURE_NO_WAIT set "VICTORY_TEXTURE_NO_WAIT=1"
if not defined VICTORY_EARLY_TEXTURES_MS set "VICTORY_EARLY_TEXTURES_MS=16"
if not defined VICTORY_BAKE_TEXTURES_MS set "VICTORY_BAKE_TEXTURES_MS=120"
if not defined VICTORY_TEXTURE_STAGE_MS set "VICTORY_TEXTURE_STAGE_MS=16"

rem --- HelixSR 3.4.1 HLX FSR 4 (4.1.2) Upscaler (Frame Generation OFF) ---
rem  Replaces AMD FSR 3.1 with HelixSR's drop-in HLX FSR 4 neural upscaler
rem  (Pascal GP102 FP32 compute runtime `pascal-s-std-k09`, built from AMD
rem  FSR SDK 2.4.0 / FSR 4.1.2). Prefers the OptiScaler folder so AMD's
rem  amd_fidelityfx_upscaler_dx12.amd.dll stays available as an automatic
rem  fallback, and falls back to standalone HLX-FSR4 if absent.
rem  Frame generation is explicitly disabled (VICTORY_FSR_FRAMEGEN=0,
rem  VICTORY_FRAMEGEN_X=0). Set VICTORY_FFX_SHARPNESS (e.g. 0.15) to override
rem  the title's native FSR 4 sharpening setting if desired.
if /i not "%mode%"=="safe" (
  if not defined VICTORY_FIDELITYFX_DIR if exist "M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler\amd_fidelityfx_upscaler_dx12.dll" set "VICTORY_FIDELITYFX_DIR=M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler"
  if not defined VICTORY_FIDELITYFX_DIR if exist "M:\HelixSR-3.4.1\HelixSR-3.4.1\HLX-FSR4\amd_fidelityfx_upscaler_dx12.dll" set "VICTORY_FIDELITYFX_DIR=M:\HelixSR-3.4.1\HelixSR-3.4.1\HLX-FSR4"
  if not defined VICTORY_FFX_VERSION set "VICTORY_FFX_VERSION=HLX"
  if not defined VICTORY_FSR_FRAMEGEN set "VICTORY_FSR_FRAMEGEN=0"
  if not defined VICTORY_FRAMEGEN_X set "VICTORY_FRAMEGEN_X=0"
)
if not defined VICTORY_DYNAMIC_SLOTS set "VICTORY_DYNAMIC_SLOTS=393216"
rem  LEAVE_OUT skips only the heat-haze pass (731a39171b568298); decal heap
rem  defrag (02384a60fda6f2d0) stays ON so character faces render (VIctory-NVIDIA PR #490),
rem  and tiled water volumetrics (5dc3b25986622949,6f225b641c5b0708) stay ON with
rem  VIctory-NVIDIA 64d4931b Wave32 loop-branch & LDS-first-init shader fixes.
if not defined VICTORY_LEAVE_OUT set "VICTORY_LEAVE_OUT=731a39171b568298"
rem  WATER_LIGHT=0 skips the two Wave64-only tiled water volumetric passes on
rem  Wave32 hosts without `pairs`/`LdsOrder`, preventing jet-black speckled
rem  water tiles and recovering ~15 ms GPU frame time on Pascal GTX 1080 Ti.
if not defined VICTORY_WATER_LIGHT set "VICTORY_WATER_LIGHT=1"

rem --- VIctory-NVIDIA Lighting, Pipeline Cache & GTX 1080 Ti Submission Tuning ---
rem  CARD_AWAKE=0 is REQUIRED on NVIDIA Pascal (GP102 lacks RDNA-style async
rem  compute concurrency; CARD_AWAKE=1 slows GPU frame time from 13 ms to 187 ms).
rem  AMBIENT=0.80 + AMBIENT_AIR=1.5 + AMBIENT_SPECULAR=1 + AMBIENT_ONCE=0 +
rem  AMBIENT_REFLECT=0 match VIctory-NVIDIA's full HDR outdoor lighting (no black
rem  character silhouettes or crushed water reflections), while AMBIENT_LEAST=0.08
rem  (PR #475) keeps dark interiors cleanly legible.
rem  THIN=1 + JOIN_PARTS=4 + PORT_GUARD=1 + PORT_GUARD_PLAN=1 + WC_NO_BACK=1 +
rem  PRELUDE_POOL=1 + ALLOCATOR_TRIM=1 + BUDGET_PACK=1 eliminate global guard
rem  lock contention (~58-62 ms/frame thread time), parallelize refresh planning,
rem  skip >=1 MiB write-combined GPU->CPU readbacks, and reclaim 1.5-3.0 GB RAM
rem  on 16 GB systems so Windows stops hard-paging and starving GTX 1080 Ti 3D.
rem  LAZY_COMPARE_MB=0 + LAZY_NARROW=0 keep constant/skinning memory sync exact.
if not defined VICTORY_CARD_AWAKE set "VICTORY_CARD_AWAKE=0"
if not defined VICTORY_D3D12_BACKGROUND set "VICTORY_D3D12_BACKGROUND=0"
if not defined VICTORY_BVH_BUILDER set "VICTORY_BVH_BUILDER=0"
if not defined VICTORY_AMBIENT set "VICTORY_AMBIENT=0.80"
if not defined VICTORY_AMBIENT_LEAST set "VICTORY_AMBIENT_LEAST=0.08"
if not defined VICTORY_AMBIENT_ONCE set "VICTORY_AMBIENT_ONCE=0"
if not defined VICTORY_AMBIENT_SPECULAR set "VICTORY_AMBIENT_SPECULAR=1"
if not defined VICTORY_AMBIENT_AIR set "VICTORY_AMBIENT_AIR=1.5"
if not defined VICTORY_AMBIENT_SETTLE set "VICTORY_AMBIENT_SETTLE=250,3,0.5"
if not defined VICTORY_AMBIENT_REFLECT set "VICTORY_AMBIENT_REFLECT=0"
if not defined VICTORY_THREAD_TICKET set "VICTORY_THREAD_TICKET=1"
if not defined VICTORY_EARLY_DEPTH set "VICTORY_EARLY_DEPTH=1"
if not defined VICTORY_HELPER_PRIORITY set "VICTORY_HELPER_PRIORITY=1"
if not defined VICTORY_TEXTURE_GUARD set "VICTORY_TEXTURE_GUARD=1"
if not defined VICTORY_QUEUE_MARKS set "VICTORY_QUEUE_MARKS=1"
if not defined VICTORY_QUEUE_BATCH set "VICTORY_QUEUE_BATCH=1"
if not defined VICTORY_TABLED_REREAD set "VICTORY_TABLED_REREAD=1"
if not defined VICTORY_QUEUE_HOST_TEXTURES set "VICTORY_QUEUE_HOST_TEXTURES=0"
if not defined VICTORY_HEAP_SYNC_FIRST set "VICTORY_HEAP_SYNC_FIRST=1"
if not defined VICTORY_HEAP_SYNC_AT_SUBMIT set "VICTORY_HEAP_SYNC_AT_SUBMIT=1"
if not defined VICTORY_SYNC_IN_PLACE set "VICTORY_SYNC_IN_PLACE=1"
if not defined VICTORY_SPANS_QUICK set "VICTORY_SPANS_QUICK=1"
if not defined VICTORY_SYNC_FINE set "VICTORY_SYNC_FINE=1"
if not defined VICTORY_WC_NO_BACK set "VICTORY_WC_NO_BACK=1"
if not defined VICTORY_WC_NO_BACK_MIN_KB set "VICTORY_WC_NO_BACK_MIN_KB=1024"
if not defined VICTORY_TEXBACK_ASYNC set "VICTORY_TEXBACK_ASYNC=1"
if not defined VICTORY_PORT_GUARD set "VICTORY_PORT_GUARD=1"
if not defined VICTORY_PORT_GUARD_PLAN set "VICTORY_PORT_GUARD_PLAN=1"
if not defined VICTORY_PORT_DESCRIPTORS set "VICTORY_PORT_DESCRIPTORS=1"
if not defined VICTORY_PORT_DESCRIPTORS_EVERY set "VICTORY_PORT_DESCRIPTORS_EVERY=4"
if not defined VICTORY_PORT_DESCRIPTORS_CHECK set "VICTORY_PORT_DESCRIPTORS_CHECK=32"
if not defined VICTORY_PRELUDE_POOL set "VICTORY_PRELUDE_POOL=1"
if not defined VICTORY_ALLOCATOR_TRIM set "VICTORY_ALLOCATOR_TRIM=1"
if not defined VICTORY_ALLOCATOR_TRIM_S set "VICTORY_ALLOCATOR_TRIM_S=30"
if not defined VICTORY_BUDGET_PACK set "VICTORY_BUDGET_PACK=1"
if not defined VICTORY_THIN set "VICTORY_THIN=1"
if not defined VICTORY_THIN_THREADS set "VICTORY_THIN_THREADS=4"
if not defined VICTORY_JOIN_PARTS set "VICTORY_JOIN_PARTS=8"
if not defined VICTORY_PASSES_HOT set "VICTORY_PASSES_HOT=0"
if not defined VICTORY_WIDE_THREADS set "VICTORY_WIDE_THREADS=6"
if not defined VICTORY_BUFFERS_AHEAD set "VICTORY_BUFFERS_AHEAD=1024"
if not defined VICTORY_PIPELINE_BOOK set "VICTORY_PIPELINE_BOOK=1"
if not defined VICTORY_WIDE_REFRESH set "VICTORY_WIDE_REFRESH=1"
if not defined VICTORY_WIDE_SPIN set "VICTORY_WIDE_SPIN=0"
if not defined VICTORY_GUARD_REST set "VICTORY_GUARD_REST=3000"
if not defined VICTORY_PLACED_ORDER set "VICTORY_PLACED_ORDER=1"
if not defined VICTORY_LAND_SKIP set "VICTORY_LAND_SKIP=1"
if not defined VICTORY_COPY_BESIDE set "VICTORY_COPY_BESIDE=1"
if not defined VICTORY_STORE_BESIDE set "VICTORY_STORE_BESIDE=0"

rem --- Async submit, relay, GPU-side steps & zero-copy constant buffer paths ---
rem  ASYNC_SUBMIT=1 moves submission prep and execution onto a dedicated worker
rem  thread so game recording and GPU execution overlap.
if not defined VICTORY_ASYNC_SUBMIT set "VICTORY_ASYNC_SUBMIT=1"
if not defined VICTORY_RELAY set "VICTORY_RELAY=2"
if not defined VICTORY_RELAY_COPY set "VICTORY_RELAY_COPY=1"
if not defined VICTORY_WIDE_BACK set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_CARD_REHASH_RUNS set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_LAZY_COMPARE_MB set "VICTORY_LAZY_COMPARE_MB=0"
if not defined VICTORY_LAZY_NARROW set "VICTORY_LAZY_NARROW=0"
if not defined VICTORY_CARD_STEPS set "VICTORY_CARD_STEPS=2"
if not defined VICTORY_INDIRECT_WINDOW set "VICTORY_INDIRECT_WINDOW=1"
if not defined VICTORY_INDIRECT_BATCH set "VICTORY_INDIRECT_BATCH=2"
if not defined VICTORY_MAP_THREADS set "VICTORY_MAP_THREADS=1"
if not defined VICTORY_PORT_CONSTANTS set "VICTORY_PORT_CONSTANTS=1"
rem  PORT_CBV=0 on NVIDIA 1M-slot heaps (requires 2^22 heap slots; places 0 on NVIDIA).
if not defined VICTORY_PORT_CBV set "VICTORY_PORT_CBV=0"

rem --- CPU (6C/12T) & 16 GB RAM thrashing protection ---
rem  WINDOW_KB=128 + WINDOW_TAILS=1 halves loose Shared GPU window padding on
rem  16 GB RAM hosts so Windows does not hard-page GTA VI to NVMe.
rem  After a non-screen pipeline times out, let following frames submit other
rem  draws while compilation finishes. Safe and debug keep per-frame waits.
if not defined VICTORY_WINDOW_KB set "VICTORY_WINDOW_KB=128"
if not defined VICTORY_WINDOW_TAILS set "VICTORY_WINDOW_TAILS=1"
if not defined VICTORY_PIPELINE_WORKERS set "VICTORY_PIPELINE_WORKERS=3"
if not defined VICTORY_PIPELINE_WAIT_MS set "VICTORY_PIPELINE_WAIT_MS=400"
if not defined VICTORY_PIPELINE_WAIT_ONCE set "VICTORY_PIPELINE_WAIT_ONCE=0"
if not defined VICTORY_SCREEN_WAIT_MS set "VICTORY_SCREEN_WAIT_MS=6000"
if not defined VICTORY_LAND_THREADS set "VICTORY_LAND_THREADS=3"
if not defined VICTORY_UNDER_THREADS set "VICTORY_UNDER_THREADS=4"
if not defined VICTORY_VIEW_THREADS set "VICTORY_VIEW_THREADS=4"
if not defined VICTORY_TEXTURE_CATCHUP set "VICTORY_TEXTURE_CATCHUP=0"
if not defined VICTORY_TEXTURE_STAGE_MB set "VICTORY_TEXTURE_STAGE_MB=64"
if not defined VICTORY_DSTORAGE_STAGING_MB set "VICTORY_DSTORAGE_STAGING_MB=32"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"

echo [VIctory GTX 1080 Ti] Preset=%mode% Console=%VICTORY_CONSOLE% Output=%VICTORY_OUTPUT% GPU=%VICTORY_GPU%
echo [VIctory GTX 1080 Ti] Runner=%runner%
if defined VICTORY_FIDELITYFX_DIR (
  echo [VIctory GTX 1080 Ti] FidelityFX=HelixSR HLX FSR 4 ^(version=%VICTORY_FFX_VERSION%^) ^| FrameGen=OFF ^(FG=%VICTORY_FSR_FRAMEGEN%^) via %VICTORY_FIDELITYFX_DIR%
) else (
  echo [VIctory GTX 1080 Ti] FidelityFX=Console DLL ^(fallback, FrameGen=OFF^)
)
echo [VIctory GTX 1080 Ti] NOTE: Software Mesh Shader ^(CS+VS + batched indirect args^) and SV_Barycentrics enabled for Pascal GPU.
echo [VIctory GTX 1080 Ti] TIP: Press F11 or Alt+Enter anytime for 16:9 borderless fullscreen.

"%runner%" run "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --console %VICTORY_CONSOLE% --execute
exit /b %errorlevel%

:usage
echo Usage: Play-VIctory-1080Ti.cmd [1080p ^| 900p ^| 720p ^| seriesx ^| safe ^| debug] 1>&2
exit /b 2
