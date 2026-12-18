@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

rem Default: Fat NVIDIA CUDA multi-series binary for Qwen4-35B-A3B (RTX 20 / A100 / RTX 30 / RTX 40 / H100 / RTX 50 + PTX)
set "CUDA_ARCHS=75;80;86;89;90;120-real;120-virtual"
if not "%~1"=="" set "CUDA_ARCHS=%~1"

if not exist build\build.ninja (
  cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS%" "-DCMAKE_CUDA_FLAGS=--threads 6"
  if errorlevel 1 exit /b 1
)
cmake --build build --target wizza -j 6
exit /b %errorlevel%
