@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

set "WIZZA_DIR=%~dp0"
if "%WIZZA_DIR:~-1%"=="\" set "WIZZA_DIR=%WIZZA_DIR:~0,-1%"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
rem The launcher detects terminal color support and honors NO_COLOR.

if exist "%WIZZA_DIR%\bin" set "PATH=%WIZZA_DIR%\bin;%PATH%"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin" set "PATH=%PATH%;%CUDA_PATH%\bin"
if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin" set "PATH=%PATH%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"

set "WIZZA_PY="
if exist "%WIZZA_DIR%\python\python.exe" set "WIZZA_PY=%WIZZA_DIR%\python\python.exe"
if not defined WIZZA_PY if exist "%WIZZA_DIR%\.venv\Scripts\python.exe" set "WIZZA_PY=%WIZZA_DIR%\.venv\Scripts\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined WIZZA_PY if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "WIZZA_PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined WIZZA_PY (
    for /f "delims=" %%P in ('where python.exe 2^>nul ^| findstr /I /V "WindowsApps"') do if not defined WIZZA_PY set "WIZZA_PY=%%P"
)
if not defined WIZZA_PY (
    echo.
    echo [wizza] ERROR: Python 3.10+ not found on this PC.
    echo Please install Python 3.10+ from https://www.python.org/downloads/ and tick "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

if /i "%~1"=="studio-files" goto studio_files
"%WIZZA_PY%" "%WIZZA_DIR%\server\wizza_launcher.py" %*
exit /b %ERRORLEVEL%

:studio_files
if /i "%~2"=="--documents-only" goto documents_only
"%WIZZA_PY%" "%WIZZA_DIR%\tools\setup_studio_files.py"
exit /b %ERRORLEVEL%

:documents_only
"%WIZZA_PY%" "%WIZZA_DIR%\tools\setup_studio_files.py" --documents-only
exit /b %ERRORLEVEL%
