@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

rem Full NVIDIA CUDA Multi-Series Fat Binary (native cubins for all 8 arches + PTX forward-compat):
rem   sm_75  = Turing (RTX 20 / T4)
rem   sm_80  = Ampere Datacenter (A100 / A30)
rem   sm_86  = Ampere GeForce/Pro (RTX 30 / A4000-A6000)
rem   sm_89  = Ada Lovelace (RTX 40 / L4 / L40S / RTX 6000 Ada)
rem   sm_90  = Hopper (H100 / H200)
rem   sm_100 = Blackwell Datacenter (B100 / B200 / GB200)
rem   sm_120 = Blackwell GeForce/Pro (RTX 50 / RTX PRO 5000-6000)
rem   sm_121 = Blackwell GB10 (NVIDIA DGX Spark) + compute_121 PTX
rem Flash Next selects supported targets from the active CUDA toolkit.

set "GEO=q4_lite"
if /I "%~1"=="flash_allbits" set "GEO=flash_next"
if /I "%~1"=="flash_next" set "GEO=flash_next"
if /I "%~1"=="flash_legacy" set "GEO=flash_next"
if /I "%~1"=="flash_maxwell" set "GEO=flash_next"
if /I "%~1"=="q4_lite" set "GEO=q4_lite"
if /I "%~1"=="allbits" (
  call "%~f0" q4_allbits
  if errorlevel 1 exit /b 1
  call "%~f0" flash_allbits
  if errorlevel 1 exit /b 1
  exit /b 0
)
if /I "%~1"=="all" goto :build_all
goto :build_one

:build_all
call "%~f0" q4_lite
if errorlevel 1 exit /b 1
call "%~f0" flash_next
exit /b %errorlevel%

:build_one
set "BDIR=build"
set "OUT_EXE=..\bin\wizza-engine.exe"
if /I "%~1"=="q4_rtx" (
  set "BDIR=build-q4-rtx"
  set "OUT_EXE=..\bin\wizza-engine-rtx.exe"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=75-real;86-real;89-real;120-real;120-virtual"
)
if /I "%~1"=="q4_mixed" (
  set "BDIR=build-q4-mixed"
  set "OUT_EXE=..\bin\wizza-engine-mixed.exe"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=75-real;86-real;89-real;120-real;120-virtual"
)
if /I "%GEO%"=="flash_next" (
  set "BDIR=build-flashnext"
  set "OUT_EXE=..\bin\wizza-flashnext.exe"
)

rem Install side by side. Existing runtimes stay available for compatible models.
if /I "%~1"=="q4_allbits" (
  set "BDIR=build-q4-allbits"
  set "OUT_EXE=..\bin\wizza-engine-allbits.exe"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=75-real;86-real;89-real;120-real;120-virtual"
)
if /I "%~1"=="flash_allbits" (
  set "BDIR=build-flash-allbits"
  set "OUT_EXE=..\bin\wizza-flashnext-allbits.exe"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=75-real;86-real;89-real;120-real;120-virtual"
)
if /I "%~1"=="flash_maxwell" (
  set "BDIR=build-flashnext-maxwell"
  set "OUT_EXE=..\bin\flashnext-maxwell\wizza-flashnext.exe"
  if not exist "..\bin\flashnext-maxwell" mkdir "..\bin\flashnext-maxwell"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=50-real"
)
if /I "%~1"=="flash_legacy" (
  set "BDIR=build-flashnext-legacy"
  set "OUT_EXE=..\bin\flashnext-legacy\wizza-flashnext.exe"
  if not exist "..\bin\flashnext-legacy" mkdir "..\bin\flashnext-legacy"
  if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=60-real;61-real;70-real"
)
if /I "%GEO%"=="flash_next" if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=flash-auto"
if "%CUDA_ARCHS%"=="" set "CUDA_ARCHS=75-real;80-real;86-real;89-real;90-real;100-real;120-real;121-real;121-virtual"

echo [WIZZA BUILD] Geometry=%GEO%  CUDA_ARCHS=%CUDA_ARCHS%  BuildDir=%BDIR%
cmake -S engine -B "%BDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  "-DWIZZA_GEOMETRY=%GEO%" ^
  "-DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS%" ^
  "-DCMAKE_CUDA_FLAGS=--threads 6"
if errorlevel 1 exit /b 1

cmake --build "%BDIR%" --target wizza -j 6
if errorlevel 1 exit /b 1

copy /Y "%BDIR%\wizza-engine.exe" "%OUT_EXE%" >nul
if errorlevel 1 exit /b 1
echo [WIZZA BUILD] Installed %OUT_EXE%
exit /b 0
