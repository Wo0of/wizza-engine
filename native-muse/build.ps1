# Run in x64 VS 2022 Developer PowerShell with the CUDA 12.9 toolkit and Ninja on PATH.
# A fresh output directory keeps the working installation intact.
param([Parameter(Mandatory=$true)][string]$OutputDir, [switch]$Legacy)
$ErrorActionPreference = "Stop"
$commit = "414ec44fc9d2cb3577891a0d00d0991860e3f0bf"
$hash = "8ef68d2de9347e0f124356058210c0600385f44d3c3561f7ebf31aa9bc23661f"
foreach ($tool in @("cmake", "nvcc", "ninja", "git", "rc.exe", "mt.exe", "cl.exe", "curl.exe", "tar.exe")) {
    Get-Command $tool -ErrorAction Stop | Out-Null
}
if (Test-Path -LiteralPath $OutputDir) { throw "Use a new, empty output path." }
$work = New-Item -Path $OutputDir -ItemType Directory
$patch = Join-Path $PSScriptRoot "muse-sm89.patch"
Push-Location $work.FullName
try {
    curl.exe --fail --silent --show-error --location --retry 2 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" -o source.tar.gz
    if ($LASTEXITCODE -or (Get-FileHash source.tar.gz).Hash -ne $hash) { throw "Source verification failed" }
    New-Item -ItemType Directory -Path src | Out-Null
    tar.exe -xzf source.tar.gz -C src --strip-components 1
    if ($LASTEXITCODE) { throw "Source extraction failed" }
    git -C src apply --no-index --check $patch
    if ($LASTEXITCODE) { throw "Patch check failed" }
    git -C src apply --no-index $patch
    if ($LASTEXITCODE) { throw "Patch failed" }
    if (-not $Legacy) {
        $fastPatch = Join-Path $PSScriptRoot "muse-fast.patch"
        git -C src apply --no-index --check $fastPatch
        if ($LASTEXITCODE) { throw "Muse Fast patch check failed" }
        git -C src apply --no-index $fastPatch
        if ($LASTEXITCODE) { throw "Muse Fast patch failed" }
    }
    cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_COMMON=ON -DBUILD_SHARED_LIBS=ON
    if ($LASTEXITCODE) { throw "CMake configuration failed" }
    cmake --build build --target llama-server -j 12
    if ($LASTEXITCODE) { throw "Compilation failed" }
    Copy-Item src/LICENSE -Destination build/bin
    Copy-Item src/licenses -Destination build/bin -Recurse
    Write-Output (Resolve-Path build/bin)
} finally {
    Pop-Location
}
