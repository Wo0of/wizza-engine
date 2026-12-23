# Qwen4 offline startup

Download both [AtomicChat Qwen4 35B A3B AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) files ([Part 1 · 22.63 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf?download=true) and [Part 2 · 12.80 GB](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf?download=true)). Keep both in `models/qwen4-35b-a3b-iq4-xs-atomic` with their original names. Wizza reads from both files after setup. Start `WIZZA.cmd` and select the model, or run `.\WIZZA.cmd run models/qwen4-35b-a3b-iq4-xs-atomic`.

## What to keep

- Keep the runtime, including `bin/qwen4-dflash2-v1.zip`. The archive contains a separately trained Q4 drafter, draft vocabulary, configuration and seed profile. It ships alongside the executable. No network or other target model folder is needed for stock assets.
- Keep every original shard. A curated trunk-only GGUF also needs its matching .ple file. Removing that table destroys data needed to run that trunk.
- With the engine stopped, the stock `models/_shared/qwen4-35b-a3b` directory is disposable. Back up custom assets before deleting them. Other families have their own requirements.
- The [direct GGUF path](qwen4-direct-pack.md) uses both original shards and stores indexes and small dense weights in the pack folder. Compatibility conversions can require extra disk space for a PLE table and projections.

## What is automatic

The launcher reads GGUF metadata and expert types, checks native kernel support, validates the tokenizer and uses the bundled drafter only on compatible Qwen4 targets. Every stock file staged from the bundle is checked against a pinned SHA-256. A registered alternate draft is left in place. A broken stock cache can be rebuilt from the runtime archive. Previously overwritten helper contents are backed up under backups/qwen4-sidecars.

Native PLE input may be direct, Q4_1 widened to Q5_1, E4M3 or NVFP4 data with supported scale layouts. The input path for PLE and the native expert kernels have different requirements. Unsupported layouts can route to Universal GGUF, where compatibility depends on the installed backend. A request for FP8 or BF16 expert weights cannot be satisfied by changing a GPU flag. No automatic weight downgrades are performed to force DFlash2.

## Packaging an installation

For an existing stock installation, run `python -B tools/wizza_builtin.py` once to assemble the runtime archive from the verified shared assets. Include that archive and both tools/wizza_builtin.py and tools/wizza_qwen4.py whenever copying the runtime. A source checkout alone does not contain these weights. Preserve the original model license and provenance when preparing a distribution.

Run `python -B tools/check_builtin.py` for offline restoration and PLE format tests. Use `python -B tools/check_autotune.py` to check the hardware planner. Tests using synthetic inputs do not certify throughput on an untested GPU.

## Bundled components

The Windows download includes the RadixArk DFlash2 Q4 drafter, its configuration, draft vocabulary and expert profile from the [Wizza Qwen4 pack](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack). The runtime archive collects these files unchanged. The model pack lists Apache-2.0. See `bin/licenses/Apache-2.0.txt` in the download. The engine source retains its own license.
