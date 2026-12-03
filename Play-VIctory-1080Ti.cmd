@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================================
rem  VIctory / cool_fox Dedicated Launcher for NVIDIA GeForce GTX 1080 Ti
rem  Target hardware: Pascal GP102 (11 GB GDDR5X / 484 GB/s, Wave32, PCIe 3.0)
rem                   Optimized for 16 GB+ system RAM and 6C/12T+ CPUs.
rem
rem  Usage:
rem    Play-VIctory-1080Ti.cmd           (default: Series S Native 1080p + 3x FG + Stats Panel)
rem    Play-VIctory-1080Ti.cmd 1080p     (Series S Native 1920x1080, HLX FSR 4 Native AA + 3x FG)
rem    Play-VIctory-1080Ti.cmd native    (Series S Native 1920x1080, HLX FSR 4 Native AA + 3x FG)
rem    Play-VIctory-1080Ti.cmd 900p      (Series S 1664x936, HLX FSR 4 + 3x FG)
rem    Play-VIctory-1080Ti.cmd 720p      (Series S 1280x720, HLX FSR 4 + 3x FG)
rem    Play-VIctory-1080Ti.cmd seriesx   (Series X 1920x1080, 0.75 render scale)
rem    Play-VIctory-1080Ti.cmd warm      (Pre-compile cached pipelines before playing)
rem    Play-VIctory-1080Ti.cmd safe      (Series S 1080p stability mode, FG OFF, Panel OFF)
rem    Play-VIctory-1080Ti.cmd debug     (Series S Native 1080p with D3D12 Debug Layer)
rem
rem  Hotkeys:
rem    F3             Toggle Darner Stats Panel (translucent 50%, top-right)
rem    F11 / Alt+Ent  Toggle 16:9 borderless fullscreen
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
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1792"
) else if /i "%mode%"=="native" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1792"
) else if /i "%mode%"=="900p" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1664x936"
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1408"
) else if /i "%mode%"=="720p" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1280x720"
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1280"
) else if /i "%mode%"=="seriesx" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-x"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_RENDER_SCALE set "VICTORY_RENDER_SCALE=0.75"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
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
  set "VICTORY_THIN_UPLOAD_ORDER=0"
  set "VICTORY_THIN_HEAP_ORDER=0"
  set "VICTORY_CARD_CPU_FILE=0"
  set "VICTORY_RAM_TRIM=0"
  set "VICTORY_SHARED_PRESSURE=0"
  set "VICTORY_STATIC_SAMPLERS_LINEAR=0"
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
  set "VICTORY_WC_SUBRANGE_NO_BACK=0"
  set "VICTORY_GPU_READ_ONLY_NO_BACK=0"
  set "VICTORY_NONCOHERENT_NO_BACK=0"
  set "VICTORY_CARD_ALL=0"
  set "VICTORY_WAIT_SHARE=0"
  set "VICTORY_QUIET_WAITS=0"
  set "VICTORY_TABLE_SAME=0"
  set "VICTORY_ROOT_ARG_SKIP=0"
  set "VICTORY_TEXSPK_PASS_MS=0"
  set "VICTORY_ASK_JOIN_COST=0"
  set "VICTORY_SHAPE_CACHE=0"
  set "VICTORY_BVH_MISS=0"
  set "VICTORY_TEARING=0"
  set "VICTORY_TITLE_PRIORITY_MAX="
  set "VICTORY_TITLE_AFFINITY=keep"
  set "VICTORY_INDIRECT_BATCH=1"
  set "VICTORY_PAIRED_LANES=0"
  set "VICTORY_PAIRED_FOR="
  set "VICTORY_HOST_FLOAT=0"
  set "VICTORY_SECTION_MB=0"
  set "VICTORY_REMAP_SPANS=0"
  set "VICTORY_ALIAS_LATER=0"
  set "VICTORY_PIPELINE_WAIT_DEADLINE=0"
  set "VICTORY_PRESENT_ALONE=0"
  set "VICTORY_PLACED_THROUGH=0"
  set "VICTORY_ASK_NEAR=0"
  set "VICTORY_TABLE_PARTS=0"
  set "VICTORY_BAKE_PICKS=0"
  set "VICTORY_SWEEP_FIRST=0"
  set "VICTORY_TRIM_IDLE=0"
  set "VICTORY_VRAM_RESERVE=0"
  set "VICTORY_FIDELITYFX_DIR="
  set "VICTORY_FFX_SCALE="
  set "VICTORY_FFX_MAX_SCALED=0"
  set "VICTORY_SIM_MAX_STEP_MS=0"
  set "VICTORY_LOW_LATENCY=0"
  set "VICTORY_RAM_TRIM_SKIP_OWN=0"
  set "VICTORY_FSR_FRAMEGEN=0"
  set "VICTORY_HELIXSR_FG=0"
  set "VICTORY_FRAMEGEN_X=0"
  set "VICTORY_PANEL=0"
) else if /i "%mode%"=="warm" (
  set "VICTORY_WARM_ONLY=1"
) else if /i "%mode%"=="debug" (
  if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"
  if not defined VICTORY_OUTPUT set "VICTORY_OUTPUT=1920x1080"
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_MAX_SCALED set "VICTORY_FFX_MAX_SCALED=0"
  if not defined VICTORY_CARD_ROOM_FOR_TARGETS_MB set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1792"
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

rem --- 16 GB System RAM, Zero-Commit Mirrors & 11 GB GDDR5X Streaming Control ---
rem  CARD_CPU_FILE=1 backs card-buffer CPU mirrors with delete-on-close temp files
rem  under %VICTORY_CACHE_DIR%\mirrors (zero private Windows commit charge).
rem  RAM_TRIM=soft incrementally trims 8 MiB/frame (max 2 ms) of cold NVIDIA shader
rem  cache (*.nvph/DXCache), read-only mapped files, and idle CPU mirrors without
rem  ever running during pipeline compilation or causing working-set hitches.
rem  SHARED_PRESSURE=1 + WINDOW_IDLE_S=15 + CARD_WINDOWS_MB=256 reclaim idle memory
rem  windows before WDDM Shared GPU Memory balloons on 16 GB RAM PCs.
rem  MIMALLOC_PURGE_DELAY=10 + MIMALLOC_PURGE_DECOMMITS=1 return freed Rust heap
rem  pages promptly to Windows OS commit instead of hoarding them.
if not defined MIMALLOC_PURGE_DELAY set "MIMALLOC_PURGE_DELAY=10"
if not defined MIMALLOC_PURGE_DECOMMITS set "MIMALLOC_PURGE_DECOMMITS=1"
if not defined VICTORY_CARD_CPU_FILE set "VICTORY_CARD_CPU_FILE=1"
if not defined VICTORY_RAM_TRIM set "VICTORY_RAM_TRIM=soft"
if not defined VICTORY_RAM_TRIM_SLICE_MB set "VICTORY_RAM_TRIM_SLICE_MB=4"
if not defined VICTORY_RAM_TRIM_SKIP_OWN set "VICTORY_RAM_TRIM_SKIP_OWN=1"
if not defined VICTORY_SHARED_PRESSURE set "VICTORY_SHARED_PRESSURE=1"
if not defined VICTORY_LEVELS_ON_DEMAND set "VICTORY_LEVELS_ON_DEMAND=0"
if not defined VICTORY_CARD_BUFFERS set "VICTORY_CARD_BUFFERS=1"
if not defined VICTORY_CARD_BUFFERS_MIN_KB set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if not defined VICTORY_CARD_BUFFERS_MB set "VICTORY_CARD_BUFFERS_MB=512"
if not defined VICTORY_CARD_WINDOWS_MB set "VICTORY_CARD_WINDOWS_MB=256"
if not defined VICTORY_CARD_ROOM_FOR_BUFFERS set "VICTORY_CARD_ROOM_FOR_BUFFERS=1"
if not defined VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS set "VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=20000"
if not defined VICTORY_TEXTURE_ROOM_PERCENT set "VICTORY_TEXTURE_ROOM_PERCENT=75"
if not defined VICTORY_HOST_TEXTURE_SWEEP set "VICTORY_HOST_TEXTURE_SWEEP=1"
if not defined VICTORY_RECHECK_SOON set "VICTORY_RECHECK_SOON=1"
if not defined VICTORY_MESH_BATCH set "VICTORY_MESH_BATCH=1"
if not defined VICTORY_KEEP_FREED set "VICTORY_KEEP_FREED=0"
if not defined VICTORY_BURY_LAG set "VICTORY_BURY_LAG=4"
if not defined VICTORY_POOL_FENCED set "VICTORY_POOL_FENCED=1"
if not defined VICTORY_POOL_SMALL set "VICTORY_POOL_SMALL=0"
if not defined VICTORY_LIST_IDLE_MOST set "VICTORY_LIST_IDLE_MOST=24"
if not defined VICTORY_LIST_IDLE_TRIM_S set "VICTORY_LIST_IDLE_TRIM_S=4"
if not defined VICTORY_RIPE_BLOCKS set "VICTORY_RIPE_BLOCKS=0"
if not defined VICTORY_UPLOAD_AHEAD set "VICTORY_UPLOAD_AHEAD=1"
if not defined VICTORY_UPLOAD_WORKERS set "VICTORY_UPLOAD_WORKERS=2"
if not defined VICTORY_DESCRIPTOR_NORMALIZE set "VICTORY_DESCRIPTOR_NORMALIZE=1"
if not defined VICTORY_SHOW_AFTER set "VICTORY_SHOW_AFTER=1"
rem  TEXTURE_NO_WAIT=0 prevents textures loaded once at startup from staying
rem  blank, while tighter 8 ms texture budgets + REMAP_SPANS=1 + ALIAS_LATER=1
rem  prevent texture staging bursts from spiking 1% low frame times.
if not defined VICTORY_TEXTURE_NO_WAIT set "VICTORY_TEXTURE_NO_WAIT=0"
if not defined VICTORY_EARLY_TEXTURES_MS set "VICTORY_EARLY_TEXTURES_MS=8"
if not defined VICTORY_BAKE_TEXTURES_MS set "VICTORY_BAKE_TEXTURES_MS=80"
if not defined VICTORY_TEXTURE_STAGE_MS set "VICTORY_TEXTURE_STAGE_MS=8"

rem --- HelixSR 3.4.1 HLX FSR 4 (Native 1920x1080 AA) + 3x Multi-Frame Generation ---
rem  Renders at native 1920x1080 (VICTORY_FFX_SCALE=native, FFX_MAX_SCALED=0 to
rem  avoid GTA VI's black-world post-process abort when max_render < output) with
rem  HelixSR HLX FSR 4 Native AA + gentle RCAS sharpening (0.25), paired with
rem  HelixSR-FG 3x Multi-Frame Generation (VICTORY_FRAMEGEN_X=3, 2 interpolated
rem  frames at t=1/3 and t=2/3 + 1 real frame via async triple-buffered pacer,
rem  keeping Series S UI overlay and Darner Stats Panel crisp on every frame).
if /i not "%mode%"=="safe" (
  if not defined VICTORY_FIDELITYFX_DIR if exist "M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler\amd_fidelityfx_upscaler_dx12.dll" set "VICTORY_FIDELITYFX_DIR=M:\HelixSR-3.4.1\HelixSR-3.4.1\helixsr-scaler\OptiScaler"
  if not defined VICTORY_FIDELITYFX_DIR if exist "M:\HelixSR-3.4.1\HelixSR-3.4.1\HLX-FSR4\amd_fidelityfx_upscaler_dx12.dll" set "VICTORY_FIDELITYFX_DIR=M:\HelixSR-3.4.1\HelixSR-3.4.1\HLX-FSR4"
  if not defined VICTORY_FFX_VERSION set "VICTORY_FFX_VERSION=HLX"
  if not defined VICTORY_FFX_SCALE set "VICTORY_FFX_SCALE=native"
  if not defined VICTORY_FFX_SHARPNESS set "VICTORY_FFX_SHARPNESS=0.25"
  if not defined VICTORY_FSR_FRAMEGEN set "VICTORY_FSR_FRAMEGEN=1"
  if not defined VICTORY_HELIXSR_FG set "VICTORY_HELIXSR_FG=1"
  if not defined VICTORY_FRAMEGEN_X set "VICTORY_FRAMEGEN_X=3"
  rem --- Darner Stats Panel (Release-enabled, translucent 50%, top-right, toggle F3) ---
  if not defined VICTORY_PANEL set "VICTORY_PANEL=1"
  if not defined VICTORY_PANEL_SEE set "VICTORY_PANEL_SEE=50"
  if not defined VICTORY_PANEL_RIGHT set "VICTORY_PANEL_RIGHT=1"
)
if not defined VICTORY_DYNAMIC_SLOTS set "VICTORY_DYNAMIC_SLOTS=262144"
rem  LEAVE_OUT skips heat-haze (731a39171b568298) and mandy's 4 motion-blur
rem  downsample shaders (51e19585b4753814,aaabcd7a8ec90db8,9f3ecb8d133084bf,2a00e6082220d9a5)
rem  to eliminate double-length turn smears, stale-tile ghosting, and dirty FG frames.
rem  Decal heap defrag (02384a60fda6f2d0) and water transmission stay ON in paired Wave64 form.
if not defined VICTORY_LEAVE_OUT set "VICTORY_LEAVE_OUT=731a39171b568298,51e19585b4753814,aaabcd7a8ec90db8,9f3ecb8d133084bf,2a00e6082220d9a5"
if not defined VICTORY_WATER_LIGHT set "VICTORY_WATER_LIGHT=1"
if not defined VICTORY_PAIRED_LANES set "VICTORY_PAIRED_LANES=1"
if not defined VICTORY_PAIRED_FOR set "VICTORY_PAIRED_FOR=ae0deeafe219c15c,407eca669212d400,18d957e62926ed3e,5e3dd99e0f067aee,57f1b81de55c2842,02384a60fda6f2d0,339d476c267c03c7,39998898c90889b2,c042a10ed3428758,c85cb6bc1cd8e2ad,c80d02ddc38ef279,be6ce5d849d51127,922e1d0ee1e19a85,1f1fbd86759b3da2,0ffd3b911e35e7d0,71883e40620a567a,3c9d23fa83d63d43,4031c6c05fa7ec48,bc76c37f9fa3672b,0a5ecfee6b79e13b,d3e5b737ea7cc150,55d2bce91ec9abcc,f8f712930c606707,40bc5fd052acfdf4,294e7cdd91ebd1f1,b7953a05b189dfc1,a53a7977fe762268,be14e72d86362031,0a5d4f9047b3dce4,8dd8d739047fe557,12b0005a30bc18a9,2620618869072a85,eb9a057a81d18c42,89ed0b981f99573c,b2711644ca5566cc,0903802745985664,ce2378e5e8711aad,136986812880cead,3c196d81eca7ff15,acf14a70f37fb012,f79824724d8e2daf,f0aa2b1e79275592,c4183d3cbee28e8e,2e92491c2ae5472b"
if not defined VICTORY_LOOPS_WAVE set "VICTORY_LOOPS_WAVE=1"
if not defined VICTORY_LDS_INIT_HOIST set "VICTORY_LDS_INIT_HOIST=1"
if not defined VICTORY_HOST_FLOAT set "VICTORY_HOST_FLOAT=23"
rem  Leave VICTORY_LDS_BOUNDS_EXEMPT unset so shader_cache uses the built-in 25
rem  FACE_PROGRAMS exemptions (setting it to "1" fails hex parsing and disables them).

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
rem  LAZY_COMPARE_MB=0 + LAZY_NARROW=0 keep constant/skinning memory sync exact
rem  on non-ReBAR GPUs (prevents un-synced skinning vertices from stretching/flickering).
rem  AMBIENT=0.80 + AMBIENT_FLOOR=0.28 + AMBIENT_MOST=2 + AMBIENT_AIR=1.5 +
rem  AMBIENT_SPECULAR=1 + AMBIENT_ONCE=0 + AMBIENT_REFLECT=0 pair ProjectLeonida/mandy
rem  depth-companion Resolve dispatch matching with warm crease-shaded shadow fill
rem  so bridge undersides, boats, and shaded faces are never crushed pitch black.
if not defined VICTORY_CARD_AWAKE set "VICTORY_CARD_AWAKE=0"
rem  D3D12_BACKGROUND=1 keeps NVIDIA driver pipeline/shader background threads
rem  active (+7.5 ms/frame faster on NVIDIA per ProjectLeonida/mandy b7d208f9).
if not defined VICTORY_D3D12_BACKGROUND set "VICTORY_D3D12_BACKGROUND=1"
if not defined VICTORY_BVH_BUILDER set "VICTORY_BVH_BUILDER=0"
if not defined VICTORY_BVH_MISS set "VICTORY_BVH_MISS=1"
if not defined VICTORY_NAN_EXACT set "VICTORY_NAN_EXACT=1"
if not defined VICTORY_STATIC_SAMPLERS_LINEAR set "VICTORY_STATIC_SAMPLERS_LINEAR=PS_Composite"
if not defined VICTORY_AMBIENT set "VICTORY_AMBIENT=0.80"
if not defined VICTORY_AMBIENT_FLOOR set "VICTORY_AMBIENT_FLOOR=0.28"
if not defined VICTORY_AMBIENT_MOST set "VICTORY_AMBIENT_MOST=2"
if not defined VICTORY_AMBIENT_LEAST set "VICTORY_AMBIENT_LEAST=0.08"
if not defined VICTORY_AMBIENT_ONCE set "VICTORY_AMBIENT_ONCE=0"
if not defined VICTORY_AMBIENT_SPECULAR set "VICTORY_AMBIENT_SPECULAR=1"
if not defined VICTORY_AMBIENT_AIR set "VICTORY_AMBIENT_AIR=1.5"
if not defined VICTORY_AMBIENT_ALPHA set "VICTORY_AMBIENT_ALPHA=4"
if not defined VICTORY_AMBIENT_NEAR set "VICTORY_AMBIENT_NEAR=1"
if not defined VICTORY_AMBIENT_SETTLE set "VICTORY_AMBIENT_SETTLE=250,3,0.5"
if not defined VICTORY_AMBIENT_REFLECT set "VICTORY_AMBIENT_REFLECT=0.5"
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
if not defined VICTORY_WC_SUBRANGE_NO_BACK set "VICTORY_WC_SUBRANGE_NO_BACK=1"
if not defined VICTORY_WC_NO_BACK_MIN_KB set "VICTORY_WC_NO_BACK_MIN_KB=1024"
if not defined VICTORY_GPU_READ_ONLY_NO_BACK set "VICTORY_GPU_READ_ONLY_NO_BACK=1"
if not defined VICTORY_TAKE_BLOCKS set "VICTORY_TAKE_BLOCKS=1"
if not defined VICTORY_CONSTANTS_ONCE set "VICTORY_CONSTANTS_ONCE=1"
if not defined VICTORY_CONSTANT_SLOT_INLINE set "VICTORY_CONSTANT_SLOT_INLINE=1"
if not defined VICTORY_PLACED_SHARDS set "VICTORY_PLACED_SHARDS=1"
if not defined VICTORY_TEXBACK_ASYNC set "VICTORY_TEXBACK_ASYNC=1"
if not defined VICTORY_PORT_GUARD set "VICTORY_PORT_GUARD=1"
if not defined VICTORY_PORT_GUARD_PLAN set "VICTORY_PORT_GUARD_PLAN=1"
if not defined VICTORY_PORT_DESCRIPTORS set "VICTORY_PORT_DESCRIPTORS=1"
if not defined VICTORY_PORT_DESCRIPTORS_EVERY set "VICTORY_PORT_DESCRIPTORS_EVERY=4"
if not defined VICTORY_PORT_DESCRIPTORS_CHECK set "VICTORY_PORT_DESCRIPTORS_CHECK=32"
if not defined VICTORY_PRELUDE_POOL set "VICTORY_PRELUDE_POOL=1"
if not defined VICTORY_ALLOCATOR_TRIM set "VICTORY_ALLOCATOR_TRIM=1"
if not defined VICTORY_ALLOCATOR_TRIM_S set "VICTORY_ALLOCATOR_TRIM_S=10"
if not defined VICTORY_BUDGET_PACK set "VICTORY_BUDGET_PACK=1"
if not defined VICTORY_THIN set "VICTORY_THIN=1"
if not defined VICTORY_THIN_THREADS set "VICTORY_THIN_THREADS=4"
if not defined VICTORY_THIN_UPLOAD_ORDER set "VICTORY_THIN_UPLOAD_ORDER=1"
if not defined VICTORY_THIN_HEAP_ORDER set "VICTORY_THIN_HEAP_ORDER=1"
if not defined VICTORY_THIN_UPLOAD_WAIT_US set "VICTORY_THIN_UPLOAD_WAIT_US=2000"
if not defined VICTORY_JOIN_PARTS set "VICTORY_JOIN_PARTS=8"
if not defined VICTORY_PASSES_HOT set "VICTORY_PASSES_HOT=1"
if not defined VICTORY_WIDE_THREADS set "VICTORY_WIDE_THREADS=4"
if not defined VICTORY_BUFFERS_AHEAD set "VICTORY_BUFFERS_AHEAD=128"
if not defined VICTORY_PIPELINE_BOOK set "VICTORY_PIPELINE_BOOK=1"
if not defined VICTORY_WIDE_REFRESH set "VICTORY_WIDE_REFRESH=1"
if not defined VICTORY_WIDE_SPIN set "VICTORY_WIDE_SPIN=0"
if not defined VICTORY_GUARD_REST set "VICTORY_GUARD_REST=3000"
if not defined VICTORY_PLACED_ORDER set "VICTORY_PLACED_ORDER=1"
if not defined VICTORY_LAND_SKIP set "VICTORY_LAND_SKIP=1"
if not defined VICTORY_COPY_BESIDE set "VICTORY_COPY_BESIDE=0"
if not defined VICTORY_STORE_BESIDE set "VICTORY_STORE_BESIDE=1"

rem --- Async submit, relay, GPU-side steps & zero-copy constant buffer paths ---
rem  ASYNC_SUBMIT=1 moves submission prep and execution onto a dedicated worker
rem  thread so game recording and GPU execution overlap.
rem  INDIRECT_BATCH=4 tracks per-range shader writes (fixing missing sea frames
rem  from =2 while cutting clamp passes ~80% with BATCH_HEAP_READS=1).
rem  PORT_CONSTANTS=0 keeps the 185 MiB constants heap in local GDDR5X VRAM
rem  instead of PCIe 3.0 reads (Darner measured 18.9 fps OFF vs 2.6-3.3 fps ON).
rem  NONCOHERENT_NO_BACK=0 + LAZY_COMPARE_MB=0 + LAZY_NARROW=0 + ROOT_ARG_SKIP=0
rem  + CARD_ALL=0 keep dynamic skinning/vertex buffers and Pascal indirect mesh
rem  root bindings 100% coherent (eliminates exploding/flickering polygons).
rem  Safe Darner FPS wins kept ON: WAIT_SHARE=1, QUIET_WAITS=1, TABLE_SAME=1,
rem  SHAPE_CACHE=1, FIND_INDEX=1, SCREEN_EARLY=1, TEARING=1, TEXSPK_PASS_MS=8,
rem  ASK_JOIN_COST=1, TITLE_PRIORITY_MAX=0, TITLE_AFFINITY=free, BVH_MISS=1.
if not defined VICTORY_ASYNC_SUBMIT set "VICTORY_ASYNC_SUBMIT=1"
if not defined VICTORY_LOW_LATENCY set "VICTORY_LOW_LATENCY=1"
if not defined VICTORY_SUBMIT_FRAMES set "VICTORY_SUBMIT_FRAMES=0"
if not defined VICTORY_SIM_MAX_STEP_MS set "VICTORY_SIM_MAX_STEP_MS=100"
if not defined VICTORY_RELAY set "VICTORY_RELAY=2"
if not defined VICTORY_RELAY_COPY set "VICTORY_RELAY_COPY=1"
if not defined VICTORY_WIDE_BACK set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_CARD_REHASH_RUNS set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_JOIN_COPIES set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_LAZY_COMPARE_MB set "VICTORY_LAZY_COMPARE_MB=0"
if not defined VICTORY_LAZY_NARROW set "VICTORY_LAZY_NARROW=0"
if not defined VICTORY_CARD_STEPS set "VICTORY_CARD_STEPS=2"
if not defined VICTORY_CARD_ALL set "VICTORY_CARD_ALL=0"
if not defined VICTORY_NONCOHERENT_NO_BACK set "VICTORY_NONCOHERENT_NO_BACK=0"
if not defined VICTORY_WAIT_SHARE set "VICTORY_WAIT_SHARE=1"
if not defined VICTORY_QUIET_WAITS set "VICTORY_QUIET_WAITS=1"
if not defined VICTORY_TABLE_SAME set "VICTORY_TABLE_SAME=1"
if not defined VICTORY_ROOT_ARG_SKIP set "VICTORY_ROOT_ARG_SKIP=0"
if not defined VICTORY_SHAPE_CACHE set "VICTORY_SHAPE_CACHE=1"
if not defined VICTORY_FIND_INDEX set "VICTORY_FIND_INDEX=1"
if not defined VICTORY_SCREEN_EARLY set "VICTORY_SCREEN_EARLY=1"
if not defined VICTORY_TEARING set "VICTORY_TEARING=1"
if not defined VICTORY_TEXSPK_PASS_MS set "VICTORY_TEXSPK_PASS_MS=8"
if not defined VICTORY_ASK_JOIN_COST set "VICTORY_ASK_JOIN_COST=1"
if not defined VICTORY_TITLE_PRIORITY_MAX set "VICTORY_TITLE_PRIORITY_MAX=0"
if not defined VICTORY_TITLE_AFFINITY set "VICTORY_TITLE_AFFINITY=free"
if not defined VICTORY_INDIRECT_WINDOW set "VICTORY_INDIRECT_WINDOW=1"
if not defined VICTORY_INDIRECT_BATCH set "VICTORY_INDIRECT_BATCH=4"
if not defined VICTORY_BATCH_HEAP_READS set "VICTORY_BATCH_HEAP_READS=1"
if not defined VICTORY_BATCH_TEXTURE_DISPATCHES set "VICTORY_BATCH_TEXTURE_DISPATCHES=1"
if not defined VICTORY_SECTION_MB set "VICTORY_SECTION_MB=16"
if not defined VICTORY_REMAP_SPANS set "VICTORY_REMAP_SPANS=1"
if not defined VICTORY_ALIAS_LATER set "VICTORY_ALIAS_LATER=1"
if not defined VICTORY_MAP_THREADS set "VICTORY_MAP_THREADS=1"
if not defined VICTORY_PORT_CONSTANTS set "VICTORY_PORT_CONSTANTS=0"
rem  PORT_CBV=0 on NVIDIA 1M-slot heaps (requires 2^22 heap slots; places 0 on NVIDIA).
if not defined VICTORY_PORT_CBV set "VICTORY_PORT_CBV=0"

rem --- CPU (6C/12T), 16 GB RAM, Streaming & Cutscene-to-Gameplay Hitch Tuning ---
rem  ReVIctory streaming/hitch fixes:
rem    BAKE_PICKS=1      - upload only textures a decoration bake samples (kills 10-150 ms hitches)
rem    TABLE_PARTS=1     - yield TEXTURES lock every 64 textures/100 us (kills 34-119 ms freezes)
rem    PLACED_THROUGH=1  - read constant fills from copy source instead of stalling on flights
rem    PRESENT_ALONE=1   - skip redundant heap-sync round on present copies
rem    ASK_NEAR=1        - narrow write-watch merge gap to 512 KiB (avoids 15-80 ms kernel scans)
rem    SWEEP_FIRST=1     - deliver heap buffer refreshes to first submitted list of each frame
rem    TRIM_IDLE=1 + WINDOW_IDLE_S=60 + VRAM_RESERVE=1 - trim idle cutscene buffers & reserve local VRAM
rem  Cutscene-to-gameplay transition tuning:
rem    PIPELINE_WAIT_MS=50 + PIPELINE_WORKERS=4 keep shader compile bursts from freezing gameplay entry
rem    DSTORAGE_PRIORITY=below + DSTORAGE_WORKERS=6 stop NVMe decompression starving render threads
if not defined VICTORY_PRESENT_ALONE set "VICTORY_PRESENT_ALONE=1"
if not defined VICTORY_PLACED_THROUGH set "VICTORY_PLACED_THROUGH=1"
if not defined VICTORY_ASK_NEAR set "VICTORY_ASK_NEAR=1"
if not defined VICTORY_TABLE_PARTS set "VICTORY_TABLE_PARTS=1"
if not defined VICTORY_BAKE_PICKS set "VICTORY_BAKE_PICKS=1"
if not defined VICTORY_SWEEP_FIRST set "VICTORY_SWEEP_FIRST=1"
if not defined VICTORY_TRIM_IDLE set "VICTORY_TRIM_IDLE=1"
if not defined VICTORY_WINDOW_IDLE_S set "VICTORY_WINDOW_IDLE_S=15"
if not defined VICTORY_VRAM_RESERVE set "VICTORY_VRAM_RESERVE=1"
if not defined VICTORY_WINDOW_KB set "VICTORY_WINDOW_KB=128"
if not defined VICTORY_WINDOW_TAILS set "VICTORY_WINDOW_TAILS=1"
if not defined VICTORY_PIPELINE_WORKERS set "VICTORY_PIPELINE_WORKERS=2"
if not defined VICTORY_PIPELINE_WAIT_MS set "VICTORY_PIPELINE_WAIT_MS=50"
if not defined VICTORY_PIPELINE_WAIT_ONCE set "VICTORY_PIPELINE_WAIT_ONCE=0"
if not defined VICTORY_PIPELINE_WAIT_DEADLINE set "VICTORY_PIPELINE_WAIT_DEADLINE=1"
if not defined VICTORY_SCREEN_WAIT_MS set "VICTORY_SCREEN_WAIT_MS=6000"
if not defined VICTORY_LAND_THREADS set "VICTORY_LAND_THREADS=1"
if not defined VICTORY_UNDER_THREADS set "VICTORY_UNDER_THREADS=2"
if not defined VICTORY_VIEW_THREADS set "VICTORY_VIEW_THREADS=2"
if not defined VICTORY_DSTORAGE_PRIORITY set "VICTORY_DSTORAGE_PRIORITY=below"
if not defined VICTORY_DSTORAGE_WORKERS set "VICTORY_DSTORAGE_WORKERS=2"
if not defined VICTORY_TEXTURE_CATCHUP set "VICTORY_TEXTURE_CATCHUP=0"
if not defined VICTORY_TEXTURE_STAGE_MB set "VICTORY_TEXTURE_STAGE_MB=32"
if not defined VICTORY_DSTORAGE_STAGING_MB set "VICTORY_DSTORAGE_STAGING_MB=16"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=warn"

if defined VICTORY_WARM_ONLY (
  echo [VIctory GTX 1080 Ti] Pre-compiling cached pipelines in %VICTORY_CACHE_DIR% ...
  "%runner%" warm --used
  exit /b %errorlevel%
)

echo [VIctory GTX 1080 Ti] Preset=%mode% Console=%VICTORY_CONSOLE% Output=%VICTORY_OUTPUT% GPU=%VICTORY_GPU%
echo [VIctory GTX 1080 Ti] Runner=%runner%
if defined VICTORY_FIDELITYFX_DIR (
  if "%VICTORY_FSR_FRAMEGEN%"=="1" (
    echo [VIctory GTX 1080 Ti] FidelityFX=HelixSR HLX FSR 4 ^(version=%VICTORY_FFX_VERSION%, scale=%VICTORY_FFX_SCALE%, sharp=%VICTORY_FFX_SHARPNESS%^) ^| FrameGen=ON ^(%VICTORY_FRAMEGEN_X%x^) via %VICTORY_FIDELITYFX_DIR%
  ) else (
    echo [VIctory GTX 1080 Ti] FidelityFX=HelixSR HLX FSR 4 ^(version=%VICTORY_FFX_VERSION%, scale=%VICTORY_FFX_SCALE%, sharp=%VICTORY_FFX_SHARPNESS%^) ^| FrameGen=OFF via %VICTORY_FIDELITYFX_DIR%
  )
) else (
  echo [VIctory GTX 1080 Ti] FidelityFX=Console DLL ^(fallback, FrameGen=OFF^)
)
echo [VIctory GTX 1080 Ti] StatsPanel=ON:%VICTORY_PANEL% ^(see=%VICTORY_PANEL_SEE%%%, right=%VICTORY_PANEL_RIGHT%, toggle=F3^) ^| LowLatency=%VICTORY_LOW_LATENCY% SubmitFrames=%VICTORY_SUBMIT_FRAMES% MaxScaled=%VICTORY_FFX_MAX_SCALED%
echo [VIctory GTX 1080 Ti] RAM=CardCpuFile:%VICTORY_CARD_CPU_FILE% RamTrim:%VICTORY_RAM_TRIM%^(skipOwn=%VICTORY_RAM_TRIM_SKIP_OWN%^) SharedPressure:%VICTORY_SHARED_PRESSURE% ^| Threads=Thin:%VICTORY_THIN_THREADS% Wide:%VICTORY_WIDE_THREADS% DS:%VICTORY_DSTORAGE_WORKERS%
echo [VIctory GTX 1080 Ti] Visuals=LUT:%VICTORY_STATIC_SAMPLERS_LINEAR% Ambient:%VICTORY_AMBIENT% Near:%VICTORY_AMBIENT_NEAR% Reflect:%VICTORY_AMBIENT_REFLECT% Alpha:%VICTORY_AMBIENT_ALPHA% ^| ThinOrder=Upload:%VICTORY_THIN_UPLOAD_ORDER% Heap:%VICTORY_THIN_HEAP_ORDER%
echo [VIctory GTX 1080 Ti] NOTE: Software Mesh Shader ^(CS+VS + batched indirect args^) and SV_Barycentrics enabled for Pascal GPU.
echo [VIctory GTX 1080 Ti] TIP: Press F3 to toggle Darner Stats Panel; F11 or Alt+Enter for 16:9 borderless fullscreen.

"%runner%" run "%VICTORY_GAME_DIR%\game_scarlett_master.exe" --console %VICTORY_CONSOLE% --execute
exit /b %errorlevel%

:usage
echo Usage: Play-VIctory-1080Ti.cmd [1080p ^| native ^| 900p ^| 720p ^| seriesx ^| warm ^| safe ^| debug] 1>&2
exit /b 2
