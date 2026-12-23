# Adaptive decode on RTX

Open `WIZZA.cmd`, select a local Qwen4 GGUF through the model picker and start Focus with native DFlash2. The serving process automatically tries scheduling options on eligible single RTX cards. Preview commands do not launch probes.

The first launch uses three built-in synthetic prompts after a warm-up for each plan. It runs one engine at a time. Allow additional time for model loads. The calibration deadline is 180 seconds with best-effort termination of the probe. User requests are served after calibration. A 320-token sample length applies only to the probes.

The tuner compares the default CPU pool task count to two and four tasks per participating thread. It also tests a 24 MiB prefetch hint if the existing hardware plan already enables L2 prefetch. It leaves weights, expert selection, precision, context, sampling, thinking and the output budget unchanged.

The fastest eligible challenger on seed 42 runs first for a second comparison on seed 73. For each comparison its generated token IDs must match the baseline on every sample. Both comparisons must be faster, with a mean reduction of at least 2% in relative decode time. At least two of three workloads must improve in aggregate and none can take over 4% longer. Otherwise the existing plan wins. These checks cover the calibration samples only.

Look for `RTX adaptive decode` in the startup log or telemetry. The result, including a decision to retain `stock`, is stored in `cache/autotune/decode-*.json`. A change to the device, plan, engine, model file stamps or calibration code can trigger a new measurement. Records contain sample digests and timing data. A selected profile that fails to load falls back to the hardware plan.

The guard requires an eligible native runtime, a single discrete RTX with compute capability at least 7.5, at least two CPU pool workers and at least 4 GiB and 65% of VRAM free. It respects existing manual worker settings, prior measured hardware plans and device-specific prefetch exclusions. Support depends on the installed binary, GPU and model fitting the host. Hardware simulations verify plan selection only.

To bypass calibration and its cached choice for one launch in PowerShell, run

```powershell
$env:WIZZA_ADAPTIVE_DECODE = "0"
.\WIZZA.cmd
Remove-Item Env:WIZZA_ADAPTIVE_DECODE
```
