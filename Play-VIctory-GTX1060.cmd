@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ============================================================================
rem VIctory GTX 1060 6GB / i5-6600K starter profile
rem Target: Windows 11, 16 GB RAM, 1280x720, prioritize real rendered FPS.
rem
rem This is an initial conservative profile. It has not been benchmarked on
rem the target PC; adjust only after recording a baseline and checking telemetry.
rem Usage: Play-VIctory-GTX1060.cmd [720p | safe | warm]
rem ============================================================================

set "mode=%~1"
if not defined mode set "mode=720p"

rem Require the user's own game directory; do not inherit the original author's
rem machine-specific M: drive path from the upstream launcher.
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

rem Select the GTX 1060 adapter using the launcher's existing GPU selector.
if not defined VICTORY_GPU set "VICTORY_GPU=1060"

rem Pascal: keep the compute queue unoccupied.
set "VICTORY_CARD_AWAKE=0"

rem Disable frame generation for maximum real FPS and lower overhead.
rem Revisit only after a stable real-FPS baseline is measured.
set "VICTORY_FSR_FRAMEGEN=0"
set "VICTORY_HELIXSR_FG=0"
set "VICTORY_FRAMEGEN_X=0"

rem Disable the optional in-game stats panel for the first performance baseline.
set "VICTORY_PANEL=0"

rem Conservative starting memory reservations for a 6 GB card.
rem These are tuning starting points, not measured optimum values.
set "VICTORY_CARD_ROOM_FOR_TARGETS_MB=1024"
set "VICTORY_CARD_BUFFERS_MB=256"
set "VICTORY_CARD_WINDOWS_MB=128"

rem Reduce helper-thread oversubscription on the 4C/4T i5-6600K.
rem Main game, driver and OS threads still need CPU time.
set "VICTORY_THIN_THREADS=2"
set "VICTORY_WIDE_THREADS=2"
set "VICTORY_JOIN_PARTS=4"
set "VICTORY_PIPELINE_WORKERS=2"
set "VICTORY_UPLOAD_WORKERS=1"
set "VICTORY_DSTORAGE_WORKERS=2"

rem Keep the NVIDIA background shader/pipeline work enabled; Pascal profile.
set "VICTORY_D3D12_BACKGROUND=1"

echo [VIctory GTX 1060] Mode=%mode% GPU=%VICTORY_GPU% Output=1280x720
echo [VIctory GTX 1060] FG=OFF Panel=OFF TargetReserve=%VICTORY_CARD_ROOM_FOR_TARGETS_MB%MB
echo [VIctory GTX 1060] Threads Thin=%VICTORY_THIN_THREADS% Wide=%VICTORY_WIDE_THREADS%

call "%~dp0Play-VIctory-1080Ti.cmd" "%mode%"
exit /b %errorlevel%
