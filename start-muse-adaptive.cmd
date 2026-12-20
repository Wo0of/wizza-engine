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
set "WIZZA_MUSE_MODE=adaptive"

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

set "CFG_FILE=%WIZZA_DIR%\config\wizza-muse-glimmer-30b.json"
if not exist "%CFG_FILE%" (
    echo %C_RED%[wizza] ERROR: Muse config not found: %CFG_FILE%%C_RST%
    pause
    exit /b 1
)

if /I "%~1"=="stop" (
    "%WIZZA_PY%" "%WIZZA_DIR%\tools\wizza_ctl.py" stop
    exit /b %ERRORLEVEL%
)
if /I "%~1"=="check" (
    "%WIZZA_PY%" "%WIZZA_DIR%\server\wizza_autotune.py" --config "%CFG_FILE%"
    exit /b %ERRORLEVEL%
)
if /I "%~1"=="fixed" set "WIZZA_MUSE_MODE=fixed"
if /I "%~1"=="stock" set "WIZZA_MUSE_MODE=stock"
if /I "%~1"=="adaptive" set "WIZZA_MUSE_MODE=adaptive"

set "RESTART_OLD=0"
if /I "%~1"=="restart" set "RESTART_OLD=1"
netstat -ano -p tcp 2>nul | findstr /R /C:":8090 .*LISTENING" >nul
if "%ERRORLEVEL%"=="0" set "RESTART_OLD=1"

if "%RESTART_OLD%"=="1" (
    echo %TAG_WIZ% %C_YEL%Stopping existing engine on port 8090 before MUSE launch...%C_RST%
    "%WIZZA_PY%" "%WIZZA_DIR%\tools\wizza_ctl.py" stop >nul 2>&1
    timeout /t 1 /nobreak >nul
)

title WIZZA ENGINE v2.0 - MUSE 1.5 ADAPTIVE LIVE CONSOLE (Port 8090)
echo.
echo   %BAR_GR%
echo     %C_G1%WIZZA %C_G2%ENGINE %C_G3%v2.0  %C_DIM%//  %C_G4%MUSE 1.5 %C_G5%SM89 !WIZZA_MUSE_MODE! %C_DIM%(IQ2_S Full-GPU | BF16 KV | DFlash-2 3/15)%C_RST%
echo   %BAR_GR%
echo %TAG_WIZ% %C_G2%Launching %C_G5%MUSE 1.5 (!WIZZA_MUSE_MODE!)%C_G3% foreground console %C_DIM%(Ctrl+C to stop)%C_RST%
echo %TAG_WIZ% %C_DIM%Config: config\wizza-muse-glimmer-30b.json  ^|  Modes: adaptive / fixed / stock  ^|  Stop: "start-muse-adaptive.cmd stop"%C_RST%

cd /d "%WIZZA_DIR%"
"%WIZZA_PY%" -B "%WIZZA_DIR%\server\wizza_server.py" --config "%CFG_FILE%"
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" (
    echo %C_RED%[wizza] Engine exited with code %RC%.%C_RST%
    echo %C_YEL%[wizza] If port 8090 was busy, run: start-muse-adaptive.cmd restart%C_RST%
    pause
) else (
    echo %TAG_WIZ% %C_G4%Wizza Engine v2.0 MUSE stopped cleanly.%C_RST%
)
exit /b %RC%
