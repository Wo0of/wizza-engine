# Muse Glimmer · CUDA runtime

Wizza builds a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/414ec44fc9d2cb3577891a0d00d0991860e3f0bf) with local patches. Model files stay unchanged.

Run `WIZZA.cmd muse` or select the main Muse GGUF in the launcher. See [Dense v2 setup, hardware requirements and fallback](../docs/universal-dense.md).

The Python builder defaults to Dense v2. The original PowerShell build and the [v1 notes](DENSE.md) are retained for reproducing older results.

## Historical implementation notes for the original Fast build

- The SM89 patch reuses decoded IQ2_XS signed grid values across verification columns. The Fast extension reads pairs of codes and extends this path through eight columns on eligible MMVQ calls. The original accumulation order is retained. The full 16-position block uses other backend dispatch.
- The target and draft keep BF16 KV with a 32,768-token maximum. A 128-token logical batch reduces the five-layer target-feature buffer from 260 MiB to 16.25 MiB. Physical microbatches also use 128 tokens. Direct loading is selected with at least 12 GiB available RAM unless load mode is specified. A different prefill batch shape can change floating-point results.
- On the CPU, eligible sampling chains compute a safe lower bound on the kth logit from a prefix of 4096 tokens. The entire prefix and all later candidates at or above the bound are kept in their original order. The original sampler performs the final selection. Grammar, active penalties, forced reasoning tokens, biases, logprobs requests and unsupported chains retain the full path. The proposal acceptance and rejection sampler are unchanged.
- The default controller still uses 3 and 15 proposals. The experimental 3/7/15 cost controller is only enabled when `WIZZA_MUSE_POLICY` is present. Avoid this setting in normal use. The measured intermediate window was inconsistent.
- For diagnostic runs only, `WIZZA_MUSE_PROFILE=1` logs draft and total round times. `WIZZA_MUSE_CHECK=1` also compares the candidate list against a full partial sort and asserts equality. Unset these variables after testing. Both add overhead.

### Reproducing the old build

Use x64 VS 2022 Developer PowerShell with CUDA 12.9, Ninja, CMake and Git. Run `./build.ps1 -OutputDir .\build` from this folder with a new output directory. Add `-Legacy` to build the original patch only. The build verifies the source archive before applying the two patches in order. It leaves installed binaries alone.

Keep the built EXE, DLLs and license files together in the matching runtime folder. CUDA 12 dependencies are supplied by Wizza's bin directory. The local installed Fast manifest records SHA-256 for all nine files and both patches. Installed binaries are outside version control. Use `python -B tools/check_muse_fast.py` from the Wizza folder for offline routing and fallback tests.

[Upstream license](LICENSE.llama.cpp)
