<div align="center">

<img src="docs/assets/wizza-hero-banner.png" alt="Wizza Engine v2.0 — HyperCore Local MoE Inference Engine" width="100%" />

<br/>

[![Release](https://img.shields.io/badge/release-v2.0.0-BDFF39?style=for-the-badge&logo=github&logoColor=070B07&labelColor=111911)](https://github.com/siriwiz/wizza-engine/releases/tag/v2.0.0)
[![Hugging Face](https://img.shields.io/badge/Model%20Pack-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=111911)](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack)
[![NVIDIA CUDA](https://img.shields.io/badge/CUDA-sm__75%20%E2%86%92%20sm__120-22C55E?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=111911)](#-smart-auto-hardware-tuner)
[![C++20 / AVX-512](https://img.shields.io/badge/Core-C%2B%2B20%20%2B%20AVX--512-38BDF8?style=for-the-badge&logo=cplusplus&logoColor=white&labelColor=111911)](#-building-from-source)
[![API](https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-A3E635?style=for-the-badge&labelColor=111911)](#-api-integration)
[![License: MIT](https://img.shields.io/badge/License-MIT-E2E8F0?style=for-the-badge&labelColor=111911)](LICENSE)

<h3>High-Velocity Local MoE Inference for Qwen4-35B-A3B on Consumer NVIDIA GPUs</h3>

[Benchmarks](#-verified-benchmarks) · [Architecture](#-hypercore-v20-architecture) · [Auto-Tuner](#-smart-auto-hardware-tuner) · [Quick Start](#-quick-start) · [API Examples](#-api-integration) · [Build from Source](#-building-from-source)

</div>

---

## Why Wizza Engine?

Running a **35-billion-parameter Mixture-of-Experts model** (`Qwen4-35B-A3B`, 30 Gated DeltaNet + 10 Sparse QSA layers, 262,144-token context) on a single **12 GB consumer GPU** usually forces a painful compromise between slow PCIe offloading, low decode speeds, or heavy quantization loss.

**Wizza Engine v2.0 (HyperCore)** eliminates that bottleneck without modifying a single target weight:

- **143.6 tok/s aggregate English decode** (**247.0 tok/s** peak on Math, **171.0 tok/s** JSON, **165.6 tok/s** Code) on an **RTX 4070 SUPER 12 GB** — **+38.0% faster** than Strata MTP and **+7.1% faster** than Strata DFlash2.
- **298.5 ms median first-token latency** (Turbo) and **4,917 tok/s 16.7K long-document prefill** via Tensor-Core GDN blocks, two-pass sparse selection, and a dynamic **512-slot PCIe streaming ring**.
- **Adaptive Dual-Drafter (`--draft auto`)** combining **HyperMTP** (for multilingual / non-Latin text, **+14.6% faster on Thai**) and **RadixArk DFlash2 Q4** (`79.2 MiB` Q4_0 draft head, **-47.0% VRAM**) with exact Leviathan rejection sampling.
- **Zero-Config Smart Auto-Hardware Tuner** automatically adapts across **6 NVIDIA generations (`sm_75` → `sm_120`)**, **5 VRAM tiers (`6 GB` → `32 GB+`)**, multi-GPU peer caches, and bundled CUDA 12 runtime DLLs.
- **100% Standalone Local Stack** — native C++20/CUDA engine, custom BPE tokenizer, OpenAI + Anthropic SSE gateway, 3-layer reasoning-loop recovery, live NVML telemetry, and **Wizza Studio Web UI**.

---

## Verified Benchmarks

<div align="center">
  <img src="docs/assets/benchmark-comparison.png" alt="Wizza HyperCore v2.0 Verified Benchmark Suite" width="100%" />
</div>

All numbers below come from a single paired benchmark suite ([`benchmarks/paired-v3-comparison.json`](benchmarks/paired-v3-comparison.json)) run sequentially on the **same machine**, **same unmodified target model** (`Qwen4-AtomicChat-IQ4_XS`, 262K INT8 elastic KV), **same prompt hashes**, **temperature 0**, and **zero cherry-picking** (15/15 matched English prompts hit identical token limits across all 5 profiles).

> **Test Hardware:** NVIDIA GeForce RTX 4070 SUPER 12 GB (PCIe 4.0 x16, WDDM) · AMD Ryzen 9 7900 (12C/24T) · 64 GB DDR5 · Windows 11

### Matched English Suite (15 Prompts · Landing-Page Reference)

| Engine / Profile | Decode (`tok/s`) | Median First Token | Aggregate Prefill (`tok/s`) | Long 16.7K Prefill | End-to-End (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| **Wizza v2.0 · Hyper** *(Flagship)* | **`143.6`** *(+38.0% vs MTP / +7.1% vs DF2)* | **`308.5 ms`** *(-13.3% vs DF2)* | **`3,256.8`** *(+4.8% vs MTP / +2.4% vs DF2)* | **`4,916 tok/s`** | **`96.8`** |
| **Wizza v2.0 · Turbo** *(Lowest TTFT)* | **`137.8`** *(+32.4% vs MTP / +2.7% vs DF2)* | **`298.5 ms`** *(-16.1% vs DF2)* | **`3,223.8`** *(+3.8% vs MTP / +1.4% vs DF2)* | **`4,917 tok/s`** | **`93.9`** |
| **Wizza v2.0 · Lossless** *(Bit-Exact)* | **`132.3`** *(+27.1% vs MTP)* | `398.7 ms` | **`3,111.4`** *(+0.1% vs MTP)* | **`4,890 tok/s`** | **`90.3`** |
| Strata · DFlash2 *(baseline)* | `134.1` | `356.0 ms` | `3,180.5` | `4,944 tok/s` | `91.7` |
| Strata · MTP *(baseline)* | `104.1` | `352.4 ms` | `3,106.9` | `4,731 tok/s` | `76.2` |

### Multilingual & Full 34-Prompt Aggregate (17 English + 17 Thai)

| Engine / Profile | Full 34 Decode (`tok/s`) | Thai 17 Decode (`tok/s`) | Full 34 Median TTFT | Full 34 End-to-End (`tok/s`) |
|---|---:|---:|---:|---:|
| **Wizza v2.0 · Hyper** | **`127.2`** *(+10.5% vs DF2 / +22.4% vs MTP)* | **`115.6`** *(+14.6% vs DF2)* | **`316.1 ms`** | **`89.1`** |
| **Wizza v2.0 · Turbo** | **`124.7`** *(+8.3% vs DF2 / +20.0% vs MTP)* | **`115.3`** *(+14.3% vs DF2)* | **`305.5 ms`** | **`88.6`** |
| **Wizza v2.0 · Lossless** | **`119.8`** *(+4.1% vs DF2 / +15.3% vs MTP)* | **`109.2`** *(+8.2% vs DF2)* | `381.8 ms` | **`85.3`** |
| Strata · DFlash2 *(baseline)* | `115.1` | `100.9` | `341.6 ms` | `83.4` |
| Strata · MTP *(baseline)* | `103.9` | `102.9` | `348.0 ms` | `76.8` |

<details>
<summary><b>Per-Task Breakdown (Wizza Hyper vs Strata MTP · 15 Matched English Prompts)</b></summary>

| Task | Prompt Tokens | Wizza Hyper Decode | Strata MTP Decode | Wizza Hyper TTFT | Strata MTP TTFT |
|---|---:|---:|---:|---:|---:|
| **Math** (r1 / r2) | 97 / 96 | **`247.0` / `214.4 tok/s`** | `111.4` / `115.6 tok/s` | `308.5` / `317.4 ms` | `258.7` / `320.5 ms` |
| **JSON** (r1 / r2) | 73 / 73 | **`150.1` / `171.0 tok/s`** | `119.2` / `111.3 tok/s` | `280.9` / `272.9 ms` | `271.9` / `290.4 ms` |
| **Coding** (r1 / r2) | 62 / 64 | **`165.6` / `143.3 tok/s`** | `113.1` / `108.2 tok/s` | **`239.9` / `247.5 ms`** | `358.8` / `362.8 ms` |
| **Document 4K** (r1 / r2) | 4,160 / 4,158 | **`148.4` / `155.3 tok/s`** | `107.2` / `102.0 tok/s` | `1,263.5` / `1,150.2 ms` | `1,178.0` / `1,168.6 ms` |
| **Follow-up 4K** (r1 / r2) | 4,154 / 4,152 | **`140.7` / `146.1 tok/s`** | `93.6` / `99.3 tok/s` | `1,119.7` / `1,154.5 ms` | `1,139.4` / `1,122.6 ms` |
| **Long Doc 16.7K** (r1) | 16,760 | **`152.2 tok/s`** | `108.3 tok/s` | **`3,449.9 ms`** | `3,566.5 ms` |
| **Chat** (r1 / r2) | 56 / 57 | **`111.6` / `116.1 tok/s`** | `93.8` / `93.5 tok/s` | **`214.6` / `292.5 ms`** | `287.2` / `352.4 ms` |
| **Writing** (r1 / r2) | 67 / 66 | **`110.6` / `102.9 tok/s`** | `95.1` / `92.6 tok/s` | **`268.7` / `314.8 ms`** | `349.8` / `334.7 ms` |

</details>

---

## HyperCore v2.0 Architecture

<div align="center">
  <img src="docs/assets/architecture-blueprint.png" alt="Wizza HyperCore v2.0 System Architecture Blueprint" width="100%" />
</div>

### End-to-End Execution Pipeline

```mermaid
flowchart LR
    A["Client App / Studio<br/>(OpenAI or Anthropic API)"] --> B["Pure-Wizza Gateway<br/>BPE + Chat Template + Loop Recovery"]
    B --> C["Smart Auto-Hardware Tuner<br/>NVML · SM Tier · VRAM/RAM Plan"]
    C --> D{"Adaptive Auto-Drafter<br/>(--draft auto)"}
    D -->|"Code / JSON / Math / Latin"| E["RadixArk DFlash2 Q4<br/>79.2 MiB Q4_0 Head · Async Early Launch"]
    D -->|"Multilingual / Non-Latin"| F["HyperMTP Drafter<br/>IQ4_NL Native · Spec Window 4"]
    E --> G["Tensor-Core Prefill & Fused Verify<br/>GDN-TC + Two-Pass QSA + 512-Slot Ring"]
    F --> G
    G --> H["On-Device VRAM Hit Planner<br/>Rank-Protected Router (93–97% VRAM Hits)"]
    H -->|"Resident Experts"| I["NVIDIA CUDA Fused MoE Kernels<br/>(sm_75 → sm_120)"]
    H -->|"Non-Resident Experts"| J["80% 2MB Large-Page DDR5 Arena<br/>+ AVX-512 VNNI CPU Pool"]
    I --> K["Leviathan Exact Verification<br/>+ 262K Elastic INT8 KV Cache"]
    J --> K
    K -->|"SSE Stream + Telemetry"| A
```

### The 10 Engineering Pillars

| # | Pillar | What It Does | Measured Impact |
|---:|---|---|---|
| **1** | **Adaptive Dual-Drafter** | Inspects the prompt's active script window and routes seamlessly between **HyperMTP** and **RadixArk DFlash2 Q4** per request without reloading the trunk. | **+14.6%** Thai decode · **143.6 tok/s** EN decode |
| **2** | **4-Bit Q4_0 Draft Head** | Requantizes DFlash2's 72,058-token LM head from `149.5 MiB` → **`79.2 MiB`** (`WIZZA_DF2_HEAD_Q4=1`) while keeping main target model weights untouched. | **-70.3 MiB VRAM** (`-47.0%` head footprint) |
| **3** | **Async Early CUDA Launch** | Launches the next DFlash2 speculation pass on a high-priority CUDA stream while KV/GDN commit, token emission, and cache adaptation execute in parallel. | Eliminates inter-window draft bubble |
| **4** | **Tensor-Core Chunked Prefill** | Combines Tensor-Core GDN blocks (`WIZZA_GDN_TC=1`), two-pass sparse QSA selection (`WIZZA_SELECT_TWO_PASS=1`), shared HC scratch (`WIZZA_PF_HC_REGION=1`), and an unlocked **512-slot dynamic PCIe ring**. | **+22.5%** aggregate prefill (**4,917 tok/s @ 16.7K**) |
| **5** | **On-Device VRAM Hit Planner** | Builds the MoE verification plan directly on the GPU (`WIZZA_VERIFY_DEVICE_HITS=1 --pcie-frac 0`), eliminating host-GPU `flagA`/`flagB` PCIe spin waits. | **-2.0 ms / verify window** |
| **6** | **Rank-Protected MoE Routing** | Keeps the top-2 experts 100% unbiased while softly favoring VRAM-resident experts for ranks 3–8 (`bias 1.8` Hyper / `2.2` Turbo / `0.0` Lossless). | **93–97% VRAM hit rate** on 12 GB cards |
| **7** | **Chunked 2MB Large-Page Arena** | Pins the 17.8 GiB host MoE weight arena onto Windows 2 MiB physical pages (`VirtualAlloc2` + `SEC_LARGE_PAGES` + `cudaHostRegister`). | **80.0% coverage** (`14,208 / 17,764 MiB`), **+40% DDR5 BW** |
| **8** | **AVX-512 VNNI Multi-Token Fallback** | Vectorized `Q4_K`/`Q5_K` CPU worker pool executes non-resident experts concurrently across physical cores while the GPU runs resident hits. | Low-latency fallback with zero stalling |
| **9** | **Elastic 262K INT8 KV Cache** | Starts compact (`16,384` cells, ~0.21 GiB) and dynamically borrows cold expert-cache slots as context scales up to **262,144 tokens**. | Full 256K window on a 12 GB GPU |
| **10** | **Pure-Wizza Gateway & Loop Recovery** | Custom standalone BPE tokenizer, Qwen4 Jinja2 formatting, OpenAI + Anthropic endpoints, 3-layer reasoning-loop recovery, and zero-dependency NVML HUD. | Zero third-party runtime dependencies |

---

## Smart Auto-Hardware Tuner

Drop Wizza Engine onto **any NVIDIA machine** — `server/wizza_autotune.py` probes NVML, PCIe link speed, system RAM, hybrid Intel P/E cores, and CUDA runtime DLLs at startup and synthesizes an optimal launch plan automatically (preview anytime with `.\WIZZA.cmd check`):

### GPU Architecture Support (Single Fat Binary)

| NVIDIA Series | Compute Capability | Kernel Profile | Notes |
|---|---|---|---|
| **RTX 20 / T4 Series** | Turing (`sm_75`) | `WIZZA_SM75_PERF` | Bit-exact Turing kernel stack |
| **A100 / A30 Datacenter** | Ampere (`sm_80`) | `WIZZA_SM80_PERF` | Tensor-Core GDN + Two-Pass QSA |
| **RTX 30 / A4000 / A6000** | Ampere (`sm_86`) | `WIZZA_SM86_PERF` | Auto-disables `WIZZA_QFUSE` (prevents `-5%` partial-VRAM regression) |
| **RTX 40 / L40S / RTX 6000 Ada** | Ada Lovelace (`sm_89`) | `WIZZA_SM89_PERF` | Full HyperCore stack + `WIZZA_QFUSE=1` |
| **H100 / H200 Datacenter** | Hopper (`sm_90`) | `WIZZA_SM90_PERF` | High-throughput Hopper Tensor-Core path |
| **RTX 50 / RTX PRO Blackwell** | Blackwell (`sm_120` + PTX) | `WIZZA_SM120_PERF` | Native `120-real` + forward-compatible `120-virtual` PTX |

### Automatic VRAM & RAM Tier Scaling

| VRAM Tier | Example GPUs | KV Cache & Context | Prefill & Ring | Drafter & Expert Cache Strategy |
|---|---|---|---|---|
| **6–8 GB Compact** | RTX 2070, 3060 Ti, 4060 | `q4_0` · 64K–128K | `auto:8192` · 64-slot ring | DFlash2-only (`+562 MiB` freed for MoE experts) |
| **10–14 GB SweetSpot** | RTX 3060 12G, 4070 / SUPER / Ti, 5070 | `int8` · **262K** | `auto:24576` · **512-slot auto ring** | Hybrid MTP + DFlash2 Q4 · On-Device Hit Planner |
| **16–20 GB High** | RTX 4060 Ti 16G, 4080 SUPER, 5070 Ti, 5080 | `int8` · **262K** | `auto:24576` · **512-slot auto ring** | Expanded GPU MoE cache + Hybrid Dual-Drafter |
| **24–28 GB Enthusiast** | RTX 3090, RTX 4090, L4 | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | Mild routing prior (`1.2–1.4`) · >75% experts in VRAM |
| **32 GB+ Full-Resident** | RTX 5090 32G, RTX 6000 Ada, A100/H100 | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% MoE experts resident in VRAM** · unbiased routing |

*Multi-GPU systems with `< 23 GiB` primary VRAM automatically enlist secondary NVIDIA GPUs (`sm_75+`, ≥6 GB) as remote peer expert caches (`--expert-cache-device1..3 auto`).*

---

## Wizza Studio & TrueColor Launcher

<div align="center">
  <img src="docs/assets/wizza-studio-cli.png" alt="Wizza Engine TrueColor CLI Launcher and Wizza Studio Web UI" width="100%" />
</div>

---

## Quick Start

### 1. Clone the Repository & Download the Prebuilt Binary

```powershell
git clone https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
```

Download **`wizza-engine-v2.0.0-win64-cuda12.zip`** from the [**v2.0.0 GitHub Release**](https://github.com/siriwiz/wizza-engine/releases/tag/v2.0.0) and extract it into `bin/`:

```text
wizza-engine/
└── bin/
    ├── wizza-engine.exe      # Multi-series NVIDIA fat binary (sm_75–sm_120)
    ├── cudart64_12.dll       # Bundled CUDA 12 runtime (no Toolkit install needed)
    ├── cublas64_12.dll
    └── cublasLt64_12.dll
```

> **Requirements:** Windows 10/11 x64 · Python 3.10+ · NVIDIA Driver ≥ 550 (CUDA 12+ compatible). No CUDA Toolkit installation is required when using the bundled `bin/` package.

### 2. Download the Ready-to-Run Model Pack (1 Command)

Pull the complete pre-packaged `Qwen4-35B-A3B` bundle (trunk GGUF, exact Q5_1 PLE, packed MoE/tokenizer, HyperMTP, RadixArk DFlash2 Q4, and routing profile — `35.95 GiB`) directly from [**Hugging Face**](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack):

```powershell
pip install -U huggingface_hub
hf download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
```

This populates the exact expected layout under `models/qwen4-35b-a3b/`:

```text
models/qwen4-35b-a3b/
├── Qwen4-AtomicChat-IQ4_XS-trunk40.gguf   # Unmodified target trunk weights
├── AtomicChat-PLE-Q5_1-exact.gguf         # Per-Layer Embeddings (mmap)
├── expert-profile.bin                     # MoE routing frequency profile
├── pack/                                  # Packed MoE experts + tokenizer/
├── mtp-wizza-iq4nl/                       # HyperMTP draft layer + draft_vocab.bin
└── dflash2/
    └── dflash2-q4.pack                    # RadixArk DFlash2 Q4 block-input drafter
```

### 3. Launch in One Command

Double-click **`WIZZA.cmd`** or run from PowerShell:

```powershell
.\WIZZA.cmd              # Interactive TrueColor Green-Lime menu + live GPU probe
.\WIZZA.cmd hyper        # HYPER    — Flagship balanced speed & quality (143.6 tok/s EN)
.\WIZZA.cmd turbo        # TURBO    — Fastest first-token latency (298.5 ms) & 16K prefill
.\WIZZA.cmd lossless     # LOSSLESS — 100% bit-exact routing & prefill (132.3 tok/s EN)
.\WIZZA.cmd check        # Dry-run Smart Auto-Hardware Tuner without starting the server
```

Once running:
- **Wizza Studio Web UI**: `http://127.0.0.1:8090/`
- **OpenAI-Compatible Endpoint**: `http://127.0.0.1:8090/v1`
- **Anthropic Messages Endpoint**: `http://127.0.0.1:8090/v1/messages`
- **Live Telemetry JSON**: `http://127.0.0.1:8090/api/wizza/telemetry`

### Profile Comparison

| Preset | Config File | Routing Bias (Top-2 Locked) | Prefill Engine | Drafter | Best For |
|---|---|---:|---|---|---|
| **Hyper** *(Recommended)* | [`config/wizza-qwen4-hyper.json`](config/wizza-qwen4-hyper.json) | `1.8` | Tensor-Core GDN (`NP=2`) · 512 ring | Hybrid MTP + DFlash2 Q4 | Daily coding, reasoning & max English decode |
| **Turbo** | [`config/wizza-qwen4-turbo.json`](config/wizza-qwen4-turbo.json) | `2.2` | Tensor-Core GDN (`NP=1`) · 512 ring | Hybrid MTP + DFlash2 Q4 | Lowest TTFT (`298.5 ms`) & long-context agents |
| **Lossless** | [`config/wizza-qwen4-lossless.json`](config/wizza-qwen4-lossless.json) | `0.0` *(Off)* | Bit-Exact Prefill · 512 ring | DFlash2 Q4 (`spec=6`) | Strict bit-exactness & reference evaluation |

---

## API Integration

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8090/v1",
    api_key="wizza-local",
)

response = client.chat.completions.create(
    model="wizza/qwen4-35b-a3b-uncensored",
    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],
    stream=True,
)

for chunk in response:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Anthropic Messages API (Claude Code / Agent Harnesses)

```bash
curl http://127.0.0.1:8090/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: wizza-local" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "wizza/qwen4-35b-a3b-uncensored",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C++20."}]
  }'
```

---

## Building from Source

Requires **Visual Studio 2022 Build Tools (MSVC)**, **CUDA Toolkit 12.9+**, **CMake**, and **Ninja**.

```powershell
cd native-v2

# Full multi-series NVIDIA fat binary (RTX 20 / A100 / RTX 30 / RTX 40 / H100 / RTX 50 + PTX)
.\build.cmd

# Or fast single-architecture build for your specific GPU (e.g., Ada / RTX 40 = sm_89)
.\build.cmd 89
```

Copy the compiled binary `native-v2\build\wizza.exe` to `bin\wizza-engine.exe` and launch with `.\WIZZA.cmd`.

---

## Repository Structure

```text
wizza-engine/
├── WIZZA.cmd                    # Pure-ASCII cross-locale Windows launcher entry
├── start-wizza-hyper.cmd        # Direct Hyper preset launcher
├── start-wizza-turbo.cmd        # Direct Turbo preset launcher
├── config/                      # Portable presets (hyper, turbo, lossless)
├── server/
│   ├── wizza_server.py          # Standalone OpenAI + Anthropic SSE gateway & loop recovery
│   ├── wizza_autotune.py        # Smart Auto-Hardware Tuner (NVML, SM, VRAM/RAM, CUDA)
│   ├── wizza_launcher.py        # 24-bit TrueColor Green-Lime interactive CLI menu
│   ├── wizza_engine.py          # Native engine process manager & telemetry parser
│   └── wizza_tokenizer.py       # Zero-dependency custom BPE tokenizer & chat formatter
├── web/                         # Wizza Studio Web UI (Chat, Live Telemetry, Architecture)
├── native-v2/                   # Pure NVIDIA CUDA C++20 / AVX-512 engine source & build.cmd
├── tools/                       # Control CLI (wizza_ctl.py), MTP transcoder & verifiers
├── benchmarks/                  # Verified v3 paired comparison & architecture snapshots
└── docs/assets/                 # High-DPI README visuals, charts & architecture blueprint
```

---

## License & Acknowledgements

Released under the [**MIT License**](LICENSE).

Wizza Engine builds upon and integrates advances from the open-source local inference ecosystem, including the upstream MIT-licensed native runtime foundation (`native-v2`), **RadixArk DFlash2** speculative drafting, the **Qwen** model architecture, and **AtomicChat** GGUF quantization.

<div align="center">
  <br/>
  <sub>Engineered with precision · Built for local speed · <b>WIZZA ENGINE v2.0</b></sub>
</div>
