@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================================
rem VIctory GTX 1060 6GB / i5-6600K starter profile
rem Target: Windows 11, 16 GB RAM, 1280x720. Baseline profile; not benchmarked.
rem Usage: Play-VIctory-GTX1060.cmd [720p | warm]
rem
rem VICTORY_GPU is only the label printed by the parent launcher. The source
rem does not use it to select a physical adapter. Adapter selection remains
rem subject to the runner/DXGI implementation and must be checked at runtime.
rem ============================================================================

set "mode=%~1"
if not defined mode set "mode=720p"

if /i not "%mode%"=="720p" if /i not "%mode%"=="warm" (
  echo Usage: Play-VIctory-GTX1060.cmd [720p ^| warm] 1>&2
  exit /b 2
)

rem Require the user's own game directory; do not inherit the author's M: path.
if not defined VICTORY_GAME_DIR (
  echo [ERROR] Set VICTORY_GAME_DIR to the folder containing game_scarlett_master.exe.
  echo Example: set "VICTORY_GAME_DIR=D:\Games\MyDump"
  exit /b 2
)
if not exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" (
  echo [ERROR] game_scarlett_master.exe not found in "%VICTORY_GAME_DIR%".
  exit /b 2
)

rem Keep cache and derived data outside the repository.
if not defined VICTORY_CACHE_DIR set "VICTORY_CACHE_DIR=%LOCALAPPDATA%\VIctory\GTX1060-cache"

rem Correct the parent launcher's displayed GPU label only; this is NOT adapter
rem selection. The runner's DXGI adapter implementation needs runtime validation.
set "VICTORY_GPU=1060"

rem Pascal: do not occupy the compute queue with the keep-awake worker.
set "VICTORY_CARD_AWAKE=0"

rem Disable interpolation for a real-FPS baseline; frame generation is not
rem native rendered FPS and adds overhead/latency on this test configuration.
set "VICTORY_FSR_FRAMEGEN=0"
set "VICTORY_HELIXSR_FG=0"
set "VICTORY_FRAMEGEN_X=0"

rem Disable the optional stats panel during baseline measurement.
set "VICTORY_PANEL=0"

rem 6 GB card: conservative starting caps. These variables are read by shadow.rs.
rem 720p mode in the parent sets target reservation to 1280 MB; leave that value
rem intact rather than overriding it with an unmeasured smaller reservation.
set "VICTORY_CARD_BUFFERS_MB=256"
set "VICTORY_CARD_WINDOWS_MB=128"

rem This is the worker-count variable verified in shadow.rs (1..32).
rem Do not set similarly named thread knobs unless their implementation is found.
set "VICTORY_WIDE_THREADS=2"

if /i "%mode%"=="warm" (
  call "%~dp0Play-VIctory-1080Ti.cmd" warm
) else (
  rem DXGI reports this display mode to the title; it does not force the monitor
  rem refresh rate or prove that every rendering path honors 720p.
  set "VICTORY_DISPLAY_MODE=1280x720"
  call "%~dp0Play-VIctory-1080Ti.cmd" 720p
)
exit /b %errorlevel%
