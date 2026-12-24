# Adaptive decode on RTX

Select an Auto Pack Qwen4 GGUF in `WIZZA.cmd` and start Focus with native DFlash2. Previewing a plan never starts inference. Calibration runs before serving the first request and can take several minutes. Cached starts skip the trials.

## Eligibility

The planner checks compute capability, available VRAM, CPU topology and engine features. The shipped direct and allbits builds contain CUDA images for SM 75, 86, 89 and 120. Device and CPU names are part of the cache identity only. A single discrete device needs at least 3 GiB and 65% of VRAM free, at least two CPU pool workers and enough memory to load the model. Manual worker settings, existing measured hardware plans and unsupported routes bypass the trial. A planner simulation cannot establish that a model fits.

A matching 2.5.7 measurement can retain the historical IQ4_XS baseline. Fresh installs start from their own hardware plan. The engine sizes the automatic expert cache using the actual profile order, mixed strides and current free memory. A numeric cache argument specifies units of the largest aligned expert. The number of resident slots can differ and falls as elastic KV grows.

## Selection

Each candidate gets a separate process, a warm-up and three 320-token synthetic samples. Only probe requests use this length. Model precision, sampling, token limits and context are unchanged in user requests. Calibration has a 240-second watchdog. An expired probe leaves the hardware plan in place.

The search varies CPU task counts, worker placement when appropriate and the L2 prefetch hint only when the plan permits it. IQ4_XS can also try a 4,096-byte CPU prefetch distance. The trial changes the memory hint after resolving the native plan so the expert allocation, workers and draft threshold stay fixed. An explicit WIZZA_IQ_PREFETCH skips this trial and keeps its own decode cache. The older stock plan can still be recognized with that hint set. Separate trials change the draft-confidence threshold or enable online phase-aware verify costs. The native target verifies draft tokens. The startup log reports fused prompt coverage, K-down readiness and allocated expert slots when the runtime provides them. Turing keeps its dedicated prompt path. Missing kernel support uses native fallback.

Seed 42 screens the candidates. The fastest matching challenger is tested before the reference on seed 73. Selection requires identical token digests for all six samples, matching reported expert slots and K-down status, no loss of reported fused-layer coverage, faster pooled decode on both seeds, a mean reduction of at least 2% in decode time, no slower aggregate decode for any workload and no increase in total prompt plus decode time for either seed. These gates cover the probe set only. Check long prompts and task quality separately.

Look for `RTX adaptive decode` in the startup log. Records under `cache/autotune/decode-*.json` contain measurements and sample digests. The key accounts for the plan, hardware, available VRAM bucket, engine and model stamps and probe code. If a selected profile fails to start the server retries the stock plan.

To bypass calibration and its cached choice for one launch in PowerShell, run

```powershell
$env:WIZZA_ADAPTIVE_DECODE = "0"
.\WIZZA.cmd
Remove-Item Env:WIZZA_ADAPTIVE_DECODE
```
