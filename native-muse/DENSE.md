# Muse Dense Pack v1 · historical reference

For the current launcher and build instructions see [Dense v2](../docs/universal-dense.md). The instructions below describe the previous version only.

This worker targets the Muse Glimmer 1.5 IQ2_S GGUF and Q4_0 DFlash2 pair with one CUDA device and one slot. Wizza uses the original model directory. No new pack download or GGUF conversion step is required.

## Start

On the validated Windows RTX 4070 SUPER installation run `WIZZA.cmd muse` from the engine directory. The selected plan includes `Dense Pack 3/15` when it qualifies. On a smaller memory budget AutoTune can retain a different plan. Set the following in a new Command Prompt to compare the previous Fast worker.

```bat
set WIZZA_DENSE_PACK=0
WIZZA.cmd muse
```

Unset the override with `set WIZZA_DENSE_PACK=`. The original `bin/muse-sm89-fast` and `bin/muse-sm89` directories are retained. `WIZZA_MUSE_FAST=0` also disables the new route. `WIZZA_DENSE_TRACE=1` logs uploads and dispatches for diagnostics and should be unset during benchmarks.

The 4070 SUPER starts with 16K BF16 KV and grows to 32K on demand. It must reload once on growth, which clears the prefix cache. The additional packing work increases cold start time. The initial 16K setting and probe are limited to the measured GPU profile.

## Build on another NVIDIA host

Use the x64 VS developer shell on Windows or a native CUDA toolchain on Linux. Install Python 3.10+, Git, curl, tar, CMake, Ninja and an appropriate host compiler. Use an nvcc that lists the target in `nvcc --list-gpu-code`. The build uses the host CPU and targets one SM at a time. A Windows binary cannot run on Linux or DGX Spark.

```sh
python native-muse/build_dense.py --legacy-v1 build-muse-local --install
```

The build detects the first GPU using nvidia-smi. To compile for another target use e.g. `--sm 120`. The pinned source is checked by SHA-256 and the three patches apply in order. Use `--archive PATH` for an existing source tarball. Both work directory and installation destination must be new. The installer writes `bin/muse-dense-smNN` and its manifest. For testing on an unvalidated board set `WIZZA_DENSE_PACK=1` before launching the Wizza gateway. The switch still requires a matching CPU, OS, compute capability and valid worker hashes. It does not force an incompatible GPU memory plan.

| CUDA target | Status |
| --- | --- |
| 89 on RTX 4070 SUPER Windows x64 | Local native worker and inference tests |
| 75, 80, 86, 87, 90, 100, 101, 103, 120a, 121a | Device code PTX cross compilation, no hardware verification |
| Older GPUs or insufficient memory | Original Wizza selection where supported |

The PTX checks cover the five affected CUDA translation units with Windows CUDA 12.9. They do not establish full linkage, driver compatibility or performance on other machines. In particular the ARM Linux host build and Wizza integration on Spark remain untested. A large enough single-device BF16 plan is required. CPU spill and multi-GPU plans keep their original path.

## Native layout

The load hook recognizes contiguous, aligned, two-dimensional IQ2_XS projection shapes in the curated model. It transposes each 74-byte block into codes, scales and FP16 multipliers. The planes occupy the original buffer after a temporary device allocation of at most 38,418,432 bytes for the measured projections. Unsupported weights stay unchanged. A failed scratch allocation retains ordinary blocks, including a mixed-layout fused-pair fallback in MMVQ.

The MMVQ launcher chooses a specialized packed kernel before execution. The IQ2_XS MMQ tile loader reads the same planes. Device-to-host reads reconstruct standard blocks. The path is intended for immutable inference weights, not training, interleaved tensor writes or custom views. Existing sampling, quantization and target verification remain in place. Timing changes can still change the adaptive proposal window and the resulting sampled text.

The optional `tools/wizza_dense_pack.py` creates a separate research index. Inference does not open that sidecar. The native loader builds its own per-tensor mapping from the live GGUF metadata.

## Offline checks

```sh
python -B tools/check_muse_fast.py
python -B tools/check_muse_startup.py
python -B tools/check_muse_dense.py
```

The routing tests use simulated device profiles. A real run is necessary to measure a new board. For CUDA numerical regression tests use the native graph harness in `native-muse/tests` with a matching ggml build.
