@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

for /f %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
set "C_RST=%ESC%[0m"
set "C_G1=%ESC%[1;38;2;0;190;95m"
set "C_G2=%ESC%[1;38;2;40;225;75m"
set "C_G3=%ESC%[1;38;2;105;245;50m"
set "C_G4=%ESC%[1;38;2;165;255;35m"
set "C_G5=%ESC%[1;38;2;215;255;30m"
set "C_MNT=%ESC%[1;38;2;85;245;140m"
set "C_YEL=%ESC%[1;38;2;255;215;60m"
set "C_RED=%ESC%[1;38;2;255;85;85m"
set "C_DIM=%ESC%[38;2;80;130;90m"

set "TAG_WIZ=%C_G1%[%C_G2%w%C_G3%i%C_G4%z%C_G5%z%C_G4%a%C_G3%]%C_RST%"
set "BAR_GR=%C_G1%==============%C_G2%==============%C_G3%==============%C_G4%==============%C_G5%==============%C_RST%"

set "WIZZA_DIR=%~dp0"
if "%WIZZA_DIR:~-1%"=="\" set "WIZZA_DIR=%WIZZA_DIR:~0,-1%"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "WIZZA_COLOR=1"

if exist "%WIZZA_DIR%\bin" set "PATH=%WIZZA_DIR%\bin;%PATH%"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin" set "PATH=%PATH%;%CUDA_PATH%\bin"
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin" set "PATH=%PATH%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

set "WIZZA_PY="
if exist "%WIZZA_DIR%\python\python.exe" set "WIZZA_PY=%WIZZA_DIR%\python\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined WIZZA_PY (
    for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /I /V "WindowsApps"') do if not defined WIZZA_PY set "WIZZA_PY=%%P"
)
if not defined WIZZA_PY (
    echo %C_RED%[wizza] ERROR: Python 3.10+ runtime not found.%C_RST%
    pause
    exit /b 1
)

set "MODE=%~1"
set "RESTART_OLD=0"
if /I "%MODE%"=="restart" (
    set "RESTART_OLD=1"
    set "MODE=%~2"
)
if /I "%~2"=="restart" set "RESTART_OLD=1"

if /I "%MODE%"=="check" (
    "%WIZZA_PY%" "%WIZZA_DIR%\server\wizza_autotune.py" --config "%WIZZA_DIR%\config\wizza-qwen4-hyper.json"
    exit /b %ERRORLEVEL%
)
if /I "%MODE%"=="menu" goto :SHOW_MENU
if "%MODE%"=="" set "MODE=hyper"
goto :RESOLVE_MODE

:SHOW_MENU
title WIZZA ENGINE v2.0 - SELECT PROFILE
echo.
echo   %BAR_GR%
echo     %C_G1%WIZZA %C_G2%ENGINE %C_G3%v2.0  %C_DIM%//  %C_G4%HYPERCORE %C_G5%LAUNCHER %C_DIM%(NVIDIA CUDA MULTI-SERIES)%C_RST%
echo   %BAR_GR%
echo.
echo    %C_G4%[1] HYPER%C_RST%     %C_DIM%(Recommended)%C_RST% Hybrid MTP+DFlash2, p1.8 r2  %C_G5%~137 avg / 180-369 tok/s%C_RST%
echo    %C_G3%[2] TURBO%C_RST%     %C_DIM%(Max Speed)  %C_RST% Hybrid MTP+DFlash2, p2.2 r2  %C_G5%~142 avg / 205+ tok/s%C_RST%
echo    %C_MNT%[3] LOSSLESS%C_RST%  %C_DIM%(100%% Exact) %C_RST% DFlash2 + 2MB Large Pages    %C_G3%~121 avg / 185 tok/s%C_RST%
echo    %C_RED%[0] STOP%C_RST%      Stop any running Wizza Engine ^& free GPU VRAM
echo.
set /p "PICK=  %C_G3%Select mode [1/2/3/0] (default 1): %C_RST%"
if "%PICK%"=="" set "MODE=hyper"
if "%PICK%"=="1" set "MODE=hyper"
if "%PICK%"=="2" set "MODE=turbo"
if "%PICK%"=="3" set "MODE=lossless"
if "%PICK%"=="0" (
    "%WIZZA_PY%" "%WIZZA_DIR%\tools\wizza_ctl.py" stop
    echo.
    pause
    exit /b 0
)

:RESOLVE_MODE
set "CFG_FILE=%WIZZA_DIR%\config\wizza-qwen4-hyper.json"
set "MODE_LABEL=HYPER"
if /I "%MODE%"=="turbo" (
    set "CFG_FILE=%WIZZA_DIR%\config\wizza-qwen4-turbo.json"
    set "MODE_LABEL=TURBO"
)
if /I "%MODE%"=="lossless" (
    set "CFG_FILE=%WIZZA_DIR%\config\wizza-qwen4-lossless.json"
    set "MODE_LABEL=LOSSLESS"
)

if not exist "%CFG_FILE%" (
    echo %C_RED%[wizza] ERROR: Config not found: %CFG_FILE%%C_RST%
    pause
    exit /b 1
)

netstat -ano -p tcp 2>nul | findstr /R /C:":8090 .*LISTENING" >nul
if "%ERRORLEVEL%"=="0" set "RESTART_OLD=1"

if "%RESTART_OLD%"=="1" (
    echo %TAG_WIZ% %C_YEL%Stopping existing engine on port 8090 before foreground launch...%C_RST%
    "%WIZZA_PY%" "%WIZZA_DIR%\tools\wizza_ctl.py" stop >nul 2>&1
    timeout /t 1 /nobreak >nul
)

title WIZZA ENGINE v2.0 - %MODE_LABEL% LIVE CONSOLE (Port 8090)
echo %TAG_WIZ% %C_G2%Launching %C_G5%%MODE_LABEL%%C_G3% foreground console %C_DIM%(Ctrl+C to stop)%C_RST%
echo %TAG_WIZ% %C_DIM%Modes: "start-wizza-hyper.cmd turbo" ^| "lossless" ^| "menu" ^| "restart"%C_RST%

cd /d "%WIZZA_DIR%"
"%WIZZA_PY%" "%WIZZA_DIR%\server\wizza_server.py" --config "%CFG_FILE%"
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
    echo %C_RED%[wizza] Engine exited with code %RC%.%C_RST%
    echo %C_YEL%[wizza] If port 8090 was busy, run: start-wizza-hyper.cmd restart%C_RST%
    pause
) else (
    echo %TAG_WIZ% %C_G4%Wizza Engine stopped cleanly.%C_RST%
)
exit /b %RC%
