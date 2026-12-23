## What’s new in v2.5.7

- **Open a Qwen4 GGUF from WIZZA.cmd.** Keep the original shards together. For compatible layouts, Auto Pack reads the projection weights and PLE table directly from those files. It still writes a small set of indexes and model metadata. Existing packs stay intact.
- **Choose a decode schedule on your own RTX.** On eligible single-GPU Qwen4 Focus setups, Wizza tests CPU scheduling and, where supported, L2 prefetch. It compares generated token IDs and speed against the original plan on two seeds. If a candidate fails either check, Wizza keeps the original plan. The first calibration took about 93 extra seconds on our test machine. Later starts reuse the saved choice.
- **Check mixed quantization before loading.** Auto Pack checks the tensor layouts against the available Qwen4 and Flash Next runtimes. A quantization label alone does not guarantee native support.

To skip decode calibration for one session, set `$env:WIZZA_ADAPTIVE_DECODE = "0"` in PowerShell before running `.\WIZZA.cmd`.

## Qwen4 Native High results

We tested AtomicChat Qwen4 35B A3B AD-IQ4_XS with Focus and DFlash2 Q4 on a single RTX 4070 SUPER 12 GB, Ryzen 9 7900 and 64 GB RAM running Windows 11. The test build still displayed v2.5.6. This release includes the same tested native executable. Adaptive tuning kept the original schedule on this machine.

| Test | Result |
| --- | --- |
| Seven English tasks | 186.94 tok/s pooled decode and 3,228.74 tok/s pooled prefill |
| Median time to first token and first visible answer | 405 ms and 18.40 s |
| Output including thinking | 40,741 tokens in 223.11 s across seven tasks |
| Code, JSON and math | 12/12 Python tests, 64/64 JSON records, 4/4 final math answers |
| 16K to 128K retrieval | 36/36 ordered lookups across 12 synthetic logs |
| 128K median | 5,385 tok/s prefill, 24.36 s to first token, 207.7 tok/s decode |
| Short prompts | 268/300 correct (89.3%) across sampled subsets |

The earlier web run produced 38,629 tokens in 216.47 seconds at 182.20 tok/s. The new run decoded faster but generated more tokens and took 6.64 seconds longer overall. These runs used different builds and packs. They do not isolate the effect of AutoTune.

Speed used temperature 0.6 (0 for JSON), top-p 0.95, top-k 20 and seed 42. All seven tasks stopped naturally. Context and accuracy used temperature 0.7, top-p 0.9, top-k 20 and seed 42. The accuracy test used one attempt per question and a 2,048-token budget. We counted 27 wrong and 5 unparsed answers as misses. No answer hit the limit. Wizza reserved space for a final answer in 19 cases. MMLU-Pro scored 114/140, MATH-500 96/100 and BIG-Bench Hard 58/60.

[Benchmark data](https://github.com/siriwiz/wizza-engine/blob/v2.5.7/benchmarks/qwen4-iq4-xs-native-high.json) · [Three benchmark cards](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.7/Wizza-Qwen4-Native-High-RTX-1224.zip) · [Tuning guide](https://github.com/siriwiz/wizza-engine/blob/v2.5.7/docs/adaptive-decode.md)

## Windows setup

Download **wizza-engine-v2.5.7-windows-x64.7z** under Assets, extract it into a fresh folder with 7-Zip and open **WIZZA.cmd**. The archive includes Python, CUDA libraries, Studio file readers and DFlash2 helpers.

Download both [AtomicChat Qwen4 35B A3B AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) files ([Part 1 · 22.63 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf?download=true) and [Part 2 · 12.80 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf?download=true)). Keep both in `models/qwen4-35b-a3b-iq4-xs-atomic` with their original names. Wizza reads from both files after setup.

When upgrading, keep your model folders and any cached vision projector. The GitHub source archives omit the Windows runtime.
