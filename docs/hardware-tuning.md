# Hardware tuning

Run `.\WIZZA.cmd`, choose **Select model**, then choose your model and a mode if prompted. Select **Start engine**. The server plans memory and CPU resources at each launch. `WIZZA.cmd check` previews the plan. Inspect the autotune section in the server's status output for the selected GPU, reported free VRAM, available RAM, physical cores, workers and calibration status.

## Output length

Leave **Max output tokens** empty in Studio to use half the context window on a local server. At 262,144 tokens this gives up to 131,072 tokens for thinking and the visible answer together. The remaining context after the prompt can reduce that limit. A positive explicit limit takes priority. Streaming and non-streaming requests reserve room for the answer.

## Qwen4 native thinking

In local Studio, choose High or Extra High, then enable **Settings → Sampling → Qwen4 native thinking**. The switch is off by default. Native thinking uses the pack's own chat template. It omits the extra code review instruction, review-specific formatting and repetition heuristics. It retains the selected effort, caller messages, tools, stop sequences, context guard, answer reserve and empty-answer recovery. DFlash2 remains available. The switch does not load different model weights.

Local API clients can opt in for a single request by sending `"qwen4_native": true` with `"reasoning_effort": "high"` or `"xhigh"`. Use explicit sampling values to isolate the effect of the guard. With Auto, native thinking uses temperature 1.0, top-p 0.95 and top-k 20 from the [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B). Existing manual controls still take priority. The standard Wizza thinking preset stays at temperature 0.7 and top-p 0.9. The same seed can produce different answers across draft modes. Test actual tasks and compare time to the first visible answer alongside decode rate.

Native thinking lets the model revisit a solution until the normal answer reserve. Long calculations can take several minutes. Use Stop to end a request. In standard Qwen4 High mode the detector uses a bounded recent window and requires stronger repetition evidence before ending reasoning. Extra High continues to skip the general repetition scanner.

## Extra High code review

Qwen4 Focus enables `xhigh_code_review` for Extra High programming requests. The server asks for one compact correctness check against a simple reference. For prompts mentioning updates or mutations in English, it also asks the model to check derived fields and deferred operations. The advice is a soft target. It does not enforce a shorter thinking budget, change sampling or execute generated code.

With reasoning recovery enabled, a stalled Extra High code review can resume once without closing the thinking phase. After 1,024 reasoning tokens, the server checks for 16 consecutive identical nonblank lines of at least 20 characters or four identical blocks of 8–256 lines and at least 2,048 characters each. It adds a short continuation cue only when there is enough room and reuses the existing token budget. The cue counts toward usage. This check ignores tool calls, custom system prompts and visible answers. The log records a resume without logging the repeated lines.

When the latest request explicitly excludes Markdown and no custom stop sequences are provided, a streaming filter handles a lone closing fence on a separate line after a closing brace or semicolon. It also unwraps a leading JavaScript or TypeScript code block and its final fence. It retains embedded string literals. It buffers a possible opening label and trailing delimiter, never the entire answer. Completion usage still counts all generated tokens. The native time to first answer records the start of the answer phase, before network delivery.

The server uses the latest user message to identify programming tasks. It leaves system, developer and tool conversations alone. The hint is skipped when the output budget is under 512 tokens or adding it would shrink that budget. It can increase reasoning time. To keep the original prompt on every turn, set `xhigh_code_review` to `false` in `config/wizza-qwen4-focus.json` and restart the server.

## Optional local calibration

Close the inference server and other GPU-heavy applications. Run `WIZZA.cmd calibrate` once for a native single-GPU Qwen4 Focus setup. Linux users can run `python server/wizza_calibration.py`. The command launches one process per candidate and uses three built-in English prompts. Chat history stays untouched. Expect several model loads.

The baseline uses the hardware plan. The other candidates use about 75% and 50% of its CPU worker count. Each task contributes equal weight to the geometric mean of first-token time plus the time to decode 384 tokens at the measured rate. A candidate must improve that score by at least 3%, keep median first-token latency within 15% of baseline and avoid a throughput drop over 8% on any task. The winner must pass again with a second seed and reversed order. Short, cached or failed requests invalidate the trial. This is a speed check only. Check text quality separately.

The optional `WIZZA.cmd calibrate --adaptive` adds a DFlash2 candidate. It uses a per-request estimate of extra verification time per draft row and the observed rate of committed tokens. The confidence threshold moves only after completed rounds. Suffix drafts, forced windows, incomplete rounds and outliers are excluded. The target verifier is unchanged. This experiment runs only on the compatible native serve path. The default Focus policy remains fixed until a candidate passes.

Saved measurements live under `cache/autotune/`. The key includes the device, CPU, model and engine file metadata, launch arguments and profile environment. Changing a binary, resource tier or model may require a new measurement. Set `WIZZA_CALIBRATION=0` to bypass cached measurements, or `WIZZA_AUTOTUNE=0` for the manual profile. Config files remain unchanged.

## Flash Next IQ2_XS

Run `WIZZA.cmd calibrate --config config/wizza-qwen38-flashnext.json` with the server stopped to compare the original plan against a six-worker DFlash2 profile with an eight-token window and lookup. This test requires a supported single GPU, the stock draft configuration and at least seven physical CPU cores. It follows the same confirmation rules as Focus. A measured result is local to that configuration. Launching the model reads the cache without running calibration. Set `WIZZA_CALIBRATION=0` to bypass it.

### DFlash2 during code generation

The Flash Next native server announces `df2phase` at startup. For supported single-GPU requests the Python bridge supplies the tokenizer's closing reasoning token ID and code hints. The native loop tracks verification cost separately before and after that token. Each phase has its own draft confidence history. The verifier, reasoning effort, stop rules, sampling settings and maximum output remain under the existing request controls.

Code requests can use up to 256 extra candidates from Python, web, native or general terminology and identifier variants. Prompt tokens have priority. The extra rows use the existing draft context buffer. They leave at least a quarter of that capacity for future identifiers unless the prompt itself already occupies it. Additional rows are cleared when the request changes. The GGUF, static draft vocabulary and tokenizer files stay unchanged.

Set `WIZZA_DF2_PHASE=0` or `WIZZA_DF2_CODE_ROWS=0` before launch to disable each change independently. Disable both to run the original request policy. The two switches are independent of hardware calibration and the optional Qwen4 adaptive draft experiment. Older native binaries still report phase timing through the bridge but do not receive the new hints.

Studio Performance uses the arrival times of tokens in each phase, updated during streaming. Rates exclude prompt processing, the closing reasoning marker and EOS. First answer measures from the start of native request processing through prefill and reasoning, including recovery when needed. Native decode still includes both phases. Short phases under 50 ms have no rate. Run `python tools/check_phases.py` for hardware-independent checks.

### Flash Next draft and prefetch experiments

With the server stopped, run the offline comparison from the Wizza directory.

```bat
WIZZA.cmd calibrate --config config/wizza-qwen38-flashnext.json --flash-lab
WIZZA.cmd check
```

Each candidate gets a new native process, warm-up and three English prompts. The second trial reverses the order. Generated Python is parsed with a restricted evaluator. The JSON check compares every record. Reasoning effort, sampling and stop rules stay under request control during normal inference. High throughput includes reasoning. The first visible answer time also depends on reasoning length.

The history prefetcher predicts up to two nonresident experts using recent routing per layer. It runs only when enabled, backs off after misses and resets between requests. The router prefetcher is a separate candidate. Prefetching never selects experts for the model.

If available, the comparison also tests mixed Q4/Q8 draft packs under `cache/dflash2`. Build them once with NumPy and the original BF16 model.safetensors from incoai/Qwen3.8-Flash-Next-DFlash2 revision a22a1744e85c17364dcc54a6a420af7135d4c7f6. Set DF2_SOURCE to the local file. The builder verifies its SHA-256 and requires a new output path.

```bat
set "BASE=models/qwen38-flashnext-iq2-xs/dflash2/dflash2-q4.pack"
python tools/wizza_mixed_draft.py "%DF2_SOURCE%" "%BASE%" cache/dflash2/flashnext-mixed.pack --extra-mib 32
python tools/wizza_mixed_draft.py "%DF2_SOURCE%" "%BASE%" cache/dflash2/flashnext-compact.pack --extra-mib 16
```

Both rounds must pass correctness, exceed or match 1.03x geometric mean throughput and wall-time speedup, and improve completion time on at least two tasks. Per-task limits cover throughput, elapsed time and time to the first visible answer. Failed comparisons select the reference. An incomplete reference leaves existing selections alone. A retained profile means the earlier settings were explicitly revalidated after a rebuild. It does not indicate a new speed record.

Measurements are local to the hardware and engine configuration. Set `WIZZA_FLASH_LAB=0` to bypass experimental selections or `WIZZA_CALIBRATION=0` to bypass both selection layers. Normal startup never benchmarks or downloads weights.

### Pack integrity

Use the model directory containing both the GGUF subdirectory and pack. For custom layouts, pass the first GGUF and an explicit `--out` directory.

```bat
WIZZA.cmd pack models/qwen38-flashnext-iq2-xs --verify-index
WIZZA.cmd pack models/qwen38-flashnext-iq2-xs --upgrade-index
WIZZA.cmd pack models/qwen38-flashnext-iq2-xs --repair-index
```

Verify checks the dense tensors, native expert offsets, tokenizer data and both table layouts against the source. Upgrade performs that audit and writes a version 2 manifest. Repair reconstructs the two tables after checking the existing dense data and tokenizer. Stop inference before modifying the pack. Startup checks the table hashes, dense size and shard fingerprints. The fingerprints cover the size and first and last 64 KiB of each shard. They cannot detect all changes inside a shard. The index records physical offsets and leaves the weights and draft vocabulary unchanged.

## Compatibility checks

The Windows CUDA builds target SM 75, 80, 86, 89, 90, 100, 120 and 121 with compute 121 PTX. This covers the build targets for RTX 20 through 50 series. Actual support depends on a compatible driver, enough memory, host CPU capabilities and the model. Non-NVIDIA devices and pre-Turing GPUs are outside this native CUDA build. The GB10 Linux ARM64 build is separate.

Run `python tools/check_autotune.py` to exercise synthetic plans. In an MSVC developer shell, compile `tools/check_lookahead.cpp` with C++17 and the include directory `native-v2/engine/src/program`. Synthetic tests and embedded GPU code do not demonstrate successful inference on other cards.

## Research

[DISCO](https://arxiv.org/abs/2405.04304) studies the impact of choosing the speculation length dynamically. [Fiddler](https://arxiv.org/abs/2402.07033) studies CPU and GPU collaboration for MoE inference. These motivate the lookahead and worker experiments here. The online cost estimate and calibration thresholds are Wizza-specific. See the [NVIDIA CUDA compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) for cubin and PTX portability.
