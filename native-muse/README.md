# Muse Glimmer on RTX 4070 SUPER

Wizza uses a separate SM89 llama.cpp build for the curated 30B IQ2_S Muse preset. The original bin/wizza-gguf.exe and its DLLs stay available. The selection requires a single 4070 SUPER running on Windows, auto-tuning, the full resident BF16 32K plan with microbatch 256, one slot, and a complete binary directory. Other plans keep the original runtime.

| Start from the Wizza folder | Behavior |
| --- | --- |
| WIZZA.cmd muse | Adaptive 3/15 (official default via config/wizza-muse-glimmer-30b.json) |
| start-muse-adaptive.cmd | Direct TrueColor launcher for Adaptive 3/15 (supports `fixed` / `stock` overrides) |
| start-muse-adaptive.cmd stock | Original GGUF runtime with the earlier three-proposal profile |
| start-muse-adaptive.cmd fixed | Explicit fixed profile |

Changing modes restarts the server. Finish active requests first. WIZZA_MUSE_MODE can also select fixed, adaptive or stock before startup. Without that variable, config/wizza-muse-glimmer-30b.json controls the choice. The boot log reports the active mode. The standard gateway stays at http://127.0.0.1:8090.

## Implementation

The main model is dense. Its file label is IQ2_S but the large feed-forward projections use predominantly IQ2_XS. On SM89 the CUDA patch decodes a signed 32-value stripe once for up to four verification columns and retains the integer reduction order. Single-block small-K and wider batches retain the original kernels. This is a specialized decode path. No conversion of model files, FP8 approximation or training is used.

The adaptive controller starts with three proposals per sequence. Two fully accepted short rounds trigger a trial at the maximum width. Zero acceptance or two poor rounds return to three, with a five-round cooldown. The controller compares smoothed microseconds per committed token. The original target verification remains in charge. Probabilistic drafting changes random draws, so even a fixed seed can produce different text. The controller is disabled for multiple slots. Set WIZZA_MUSE_TRACE=1 before starting for transition logs.

## Rebuild

Run `build.ps1 -OutputDir .\build` in x64 VS 2022 Developer PowerShell with CUDA 12.9, Ninja, CMake and Git. The directory must be new. The script downloads and checks the pinned archive, applies muse-sm89.patch and builds llama-server. It leaves the active installation alone. Keep the resulting EXE and DLLs together with the license files. Runtime dependencies include the existing CUDA 12 DLLs in Wizza's bin. The installed build has a local SHA-256 manifest in bin/muse-sm89. This is a native CPU and SM89 build intended for the tested computer.

Base source: https://github.com/ggml-org/llama.cpp/tree/414ec44fc9d2cb3577891a0d00d0991860e3f0bf
License: LICENSE.llama.cpp

