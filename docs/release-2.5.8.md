# Wizza Engine v2.5.8

## What’s new in v2.5.8

This release updates AutoTune and keeps the Windows engine binaries from v2.5.7. Your GGUF files, sampling settings, context size and output limits stay the same.

- **Hardware-aware planning.** Wizza checks free VRAM, CUDA capabilities and CPU cache topology when choosing a plan. For mixed quantization, the planner estimates how many experts fit using their sizes and loading order.
- **More options for Qwen4.** Eligible Focus sessions with native DFlash2 can test worker scheduling, draft confidence and verification costs. IQ4_XS can also try a 4,096-byte CPU prefetch distance. The first calibration may take several minutes.
- **Stricter checks before switching.** A candidate must reproduce all six probe outputs across two seeds, improve pooled decode on both seeds and cut mean decode time by at least 2%. AutoTune also checks each workload, available kernel coverage and expert allocation. If no candidate qualifies, Wizza keeps the baseline.
- **Reuse local measurements.** A compatible v2.5.7 IQ4_XS stock measurement can carry over on the same machine. A manual CPU prefetch setting now has its own cache entry.

## Upgrade on Windows

1. Download `wizza-engine-v2.5.8-windows-x64.7z` from the release assets and extract it into a new folder. The source ZIP omits the Windows runtime.
2. Keep your `models` and `cache/vision` folders. On the same PC, keep `cache/autotune` if you want Wizza to check previous measurements for compatibility.
3. Run `WIZZA.cmd`, select your model and start the engine. Look for `RTX adaptive decode` in the startup log. A `stock` result means Wizza kept the baseline.

## Native High check

We ran seven English prompts on AtomicChat Qwen4-35B-A3B AD-IQ4_XS with Focus and DFlash2 Q4 on one RTX 4070 SUPER 12 GB, Ryzen 9 7900 and 64 GB RAM. The pre-release AutoTune run selected the stock schedule and measured **187.97 tok/s pooled decode**. All seven visible answers matched the archived run. Both produced 40,741 tokens including 20,458 thinking tokens. The Python cache passed 12/12 checks, JSON matched 64/64 records and math matched 4/4 final answers.

Throughput varied across runs. This result does not establish a consistent speedup. The 300-question accuracy test and the 16K–128K context tests were not repeated for this update.

[AutoTune details](adaptive-decode.md) · [Previous benchmark](../benchmarks/qwen4-iq4-xs-native-high.json)
