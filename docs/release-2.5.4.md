## What's new in v2.5.4

- The Qwen4 IQ4_XS benchmark now includes the seven individual runs, timings, sampling settings and quality checks in [one JSON file](https://github.com/siriwiz/wizza-engine/blob/v2.5.4/benchmarks/qwen4-iq4-xs-native-high.json).
- The Windows package keeps the original v2.5.3 runtime. If you already have v2.5.3, you can keep using it for inference.

## Qwen4 35B A3B · IQ4_XS

On an RTX 4070 SUPER with 12 GB of VRAM, the seven English prompts reached **182.20 tok/s pooled decode** and **3,729.41 tok/s pooled prefill**. The median time to the first token was 274 ms. The first visible answer appeared after a median of 14.49 seconds.

| Task | Read | Output | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Coding | 90 | 11,439 | 419.97 | 188.27 |
| Structured JSON | 158 | 3,866 | 604.67 | 361.48 |
| Math | 172 | 5,822 | 718.76 | 221.42 |
| Reasoning | 128 | 7,882 | 472.15 | 151.58 |
| Explanation | 80 | 2,621 | 365.97 | 157.44 |
| Writing | 68 | 3,906 | 180.32 | 151.83 |
| Long prompt | 15,901 | 3,093 | 5,543.12 | 155.42 |

The generated Python cache passed 12/12 behavior tests. All 64 JSON records matched and all four final math answers were correct. The other four responses were unscored.

Focus used Native High thinking, DFlash2 Q4 and a 256K context. Temperature was 0.6 for six tasks and 0 for JSON. Top-p was 0.95, top-k was 20 and the seed was 42. Each task ran once after warmup with no prompt reuse. All seven stopped naturally. Decode includes thinking. Output lengths vary across runs, so these measurements do not establish a version-to-version speedup.

## Downloads

Download [Wizza Engine v2.5.4 for Windows x64](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.4/wizza-engine-v2.5.4-windows-x64.7z) and verify the archive against SHA256SUMS.txt. Extract with 7-Zip and follow the [setup guide](https://github.com/siriwiz/wizza-engine/blob/v2.5.4/README.md). Download model weights separately. The source archives omit the Windows runtime.
