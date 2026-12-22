@echo off
setlocal EnableExtensions
if /i "%~1"=="--once" (
    call "%~dp0WIZZA.cmd" monitor --once
    exit /b
)
set "WT_EXE=%LOCALAPPDATA%\Microsoft\WindowsApps\wt.exe"
if exist "%WT_EXE%" (
    "%WT_EXE%" -w new -M new-tab -d "%~dp0." --title "Wizza Monitor" "%ComSpec%" /d /c call WIZZA.cmd monitor
    if not errorlevel 1 exit /b 0
)
start "Wizza Monitor" /max /D "%~dp0." "%ComSpec%" /d /c call WIZZA.cmd monitor
