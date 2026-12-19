<div align="center">

<img src="docs/assets/wizza-hero-banner.png" alt="Wizza Engine v2.0 — HyperCore + Universal GGUF Local AI Engine" width="100%" />

<br/>

[![Release](https://img.shields.io/badge/release-v2.1.0-BDFF39?style=for-the-badge&logo=github&logoColor=070B07&labelColor=111911)](https://github.com/siriwiz/wizza-engine/releases/tag/v2.1.0)
[![Hugging Face](https://img.shields.io/badge/Model%20Pack-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=111911)](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack)
[![NVIDIA CUDA](https://img.shields.io/badge/CUDA-sm__75%20%E2%86%92%20sm__121%20%2B%20DGX%20Spark-22C55E?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=111911)](#-autotune-v3--hardware-scaling)
[![C++20 / AVX-512](https://img.shields.io/badge/Core-C%2B%2B20%20%2B%20AVX--512-38BDF8?style=for-the-badge&logo=cplusplus&logoColor=white&labelColor=111911)](#-building-from-source)
[![API](https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-A3E635?style=for-the-badge&labelColor=111911)](#-api-integration)
[![License: MIT](https://img.shields.io/badge/License-MIT-E2E8F0?style=for-the-badge&labelColor=111911)](LICENSE)

<h3>High-Velocity Multi-Model Local AI Inference on Consumer NVIDIA GPUs</h3>

[Benchmarks](#-verified-4-model-benchmarks) · [Architecture](#-unified-architecture) · [AutoTune v3](#-autotune-v3--hardware-scaling) · [Quick Start](#-quick-start) · [API Examples](#-api-integration) · [Build from Source](#-building-from-source)

</div>

---

## Why Wizza Engine?

Running **30B–95B parameter LLMs** locally on a single **12 GB consumer GPU** usually forces a painful trade-off between slow PCIe offloading, low decode speeds, or manual trial-and-error CLI flags.

**Wizza Engine v2.0** combines two native CUDA execution paths — **HyperCore** (for Qwen4 / Flash-Next MoE) and a **Universal 100+ Architecture GGUF Runtime** (including custom **SM89 Adaptive 3/15** kernels for Muse Glimmer 1.5 and **In-Graph GPU MoE Cache** for Mistral 5 Nano 95B) — unified behind **AutoTune v3** and a zero-config Auto-Router:

- **156.2 tok/s pooled English decode** on **Qwen4 35B A3B Focus** (**269.2 tok/s** JSON, **179.1 tok/s** Math, **148.1 tok/s** Coding, **125.3 tok/s** Explanation, **5,283.7 tok/s** 16K prefill) on a single **RTX 4070 SUPER 12 GB** with **100% unbiased exact routing**.
- **108.0 tok/s pooled English decode** on **Qwen3.8 Flash-Next** (`IQ2_XS`, 128K context, **142.3 tok/s** JSON, **127.4 tok/s** Coding, **2,433.0 tok/s** 16K prefill).
- **77.3 tok/s pooled English decode** on **Muse Glimmer 1.5 30B Dense** (`IQ2_S`, 32K BF16 KV, **191.2 tok/s** JSON) via custom **SM89 Adaptive 3/15** DFlash-2 kernels (`native-muse/`).
- **46.7 tok/s pooled English decode** on **Mistral 5 Nano 95B-A7B** (`IQ2_XXS`, 128K context) via **In-Graph GPU MoE Cache + Pinned DMA + N-Gram speculation**.
- **AutoTune v3 Real VRAM Budget Solver** (`server/wizza_autotune.py`) inspects GGUF headers & per-tensor sizes in `<1 ms`, computes exact GQA/SWA/SSM KV memory, and automatically picks the fastest zero-OOM regime across **8 NVIDIA GPU generations (`sm_75` → `sm_121` + NVIDIA DGX Spark GB10 128 GB UMA)** and multi-GPU setups.
- **100% Standalone Local Stack** — native CUDA C++20 runtime, OpenAI + Anthropic SSE gateway, Windows QuickEdit freeze immunity, `ABOVE_NORMAL` expert-pool priority scheduling, 3-layer reasoning-loop recovery, live NVML telemetry, and **Wizza Studio Web UI**.

---

## Verified 4-Model Benchmarks

<div align="center">
  <img src="docs/assets/benchmark-comparison.png" alt="Wizza Engine v2.0 Verified 4-Model 16K English Benchmark Suite" width="100%" />
</div>

All numbers below come from a single unified **7-task 16K English benchmark suite** ([`benchmarks/all-4-models-16k-20261219.json`](benchmarks/all-4-models-16k-20261219.json)) executed sequentially on the **same machine**, **same 7 unique English prompts** (`Coding`, `Structured JSON` 64 objects, `Math`, `Reasoning`, `Explanation`, `Writing`, and a `~16K-token` distributed-systems architecture RFC), with **AutoTune v3** enabled and **zero duplicate tasks**.

> **Test Hardware:** NVIDIA GeForce RTX 4070 SUPER 12 GB (PCIe 4.0 x16, WDDM) · AMD Ryzen 9 7900 (12C/24T) · 64 GB DDR5 · Windows 11

### All 4 Official Models — Pooled Throughput (16K English Suite)

| Model | Profile / Engine | Quant | Context | Pooled Decode | Pooled Prefill | Peak Decode Task | Long-Prompt Prefill |
|---|---|---|---:|---:|---:|---|---:|
| **Qwen4 35B A3B** | Focus (`wizza-engine.exe`) | `IQ4_XS` | 256K | **`156.2 tok/s`** | **`3,303.8 tok/s`** | Structured JSON **`269.2 tok/s`** | **`5,283.7 tok/s`** *(15.9K)* |
| **Qwen3.8 Flash-Next** | DFlash2 (`wizza-flashnext.exe`) | `IQ2_XS` | 128K | **`108.0 tok/s`** | **`1,717.7 tok/s`** | Structured JSON **`142.3 tok/s`** | **`2,433.0 tok/s`** *(15.9K)* |
| **Muse Glimmer 1.5** | 30B · SM89 Adaptive 3/15 | `IQ2_S` | 32K | **`77.3 tok/s`** | **`1,111.6 tok/s`** | Structured JSON **`191.2 tok/s`** | **`1,153.1 tok/s`** *(14.6K)* |
| **Mistral 5 Nano** | 95B-A7B · In-Graph MoE Cache | `IQ2_XXS` | 128K | **`46.7 tok/s`** | **`353.5 tok/s`** | Long Prompt **`49.7 tok/s`** | **`365.7 tok/s`** *(14.9K)* |

<details>
<summary><b>Per-Task Breakdown Across All 4 Models (7 Unique English Tasks)</b></summary>

| Task | Qwen4 35B Focus | Qwen3.8 Flash-Next | Muse Glimmer 1.5 | Mistral 5 Nano 95B |
|---|---:|---:|---:|---:|
| **Structured JSON** *(64 objs)* | **`269.2 tok/s`** | `142.3 tok/s` | `191.2 tok/s` | `47.5 tok/s` |
| **Math** *(4 problems)* | **`179.1 tok/s`** | `120.1 tok/s` | `98.8 tok/s` | `44.6 tok/s` |
| **Coding** *(Thread-safe LRU + TTL)* | **`148.1 tok/s`** | `127.4 tok/s` | `90.1 tok/s` | `46.9 tok/s` |
| **Explanation** *(GPU + KV + SpecDec)* | **`125.3 tok/s`** | `86.1 tok/s` | `55.4 tok/s` | `48.7 tok/s` |
| **Reasoning** *(Cache Stampede)* | **`123.3 tok/s`** | `88.6 tok/s` | `54.2 tok/s` | `45.6 tok/s` |
| **Writing** *(Short Story)* | **`117.5 tok/s`** | `79.3 tok/s` | `47.8 tok/s` | `49.0 tok/s` |
| **Long Prompt** *(~15–16K RFC)* | **`104.0 tok/s`** *(5,284 pf)* | `86.1 tok/s` *(2,433 pf)* | `58.1 tok/s` *(1,153 pf)* | `49.7 tok/s` *(366 pf)* |

</details>

---

## Unified Architecture

<div align="center">
  <img src="docs/assets/architecture-blueprint.png" alt="Wizza Engine v2.0 Unified Architecture Blueprint" width="100%" />
</div>

### End-to-End Execution Pipeline

```mermaid
flowchart LR
    A["Client App / Studio<br/>(OpenAI or Anthropic API)"] --> B["Pure-Wizza Gateway<br/>QuickEdit Guard · Loop Recovery · NVML"]
    B --> C["Universal Auto-Router &amp; AutoTune v3<br/>GGUF Header Inspection · Exact VRAM Budget Solver"]
    C -->|"Qwen4 / Flash-Next"| D["HyperCore Fast-Path<br/>Focus Exact DFlash2 Q4 · 3,288 VRAM Slots"]
    C -->|"Muse 30B Dense"| E["SM89 Adaptive 3/15<br/>Full-GPU IQ2_S · BF16 KV · DFlash-2"]
    C -->|"Mistral 5 / Any GGUF"| F["Universal 100+ Arch GGUF<br/>In-Graph GPU MoE Cache · Pinned DMA · N-Gram"]
    D --> G["NVIDIA CUDA Multi-Arch Kernels<br/>sm_75 → sm_121 + DGX Spark GB10 UMA"]
    E --> G
    F --> G
    G -->|"SSE Stream + Exact Telemetry"| A
```

### Key Engineering Pillars

| # | Pillar | What It Does | Measured Impact |
|---:|---|---|---|
| **1** | **Qwen4 Focus Preset** | Runs DFlash2 Q4 solo (`79.2 MiB` draft head, `-47.0%` VRAM) with **zero routing bias**, 8 dedicated physical CPU workers, and `3,288` GPU expert slots on 12 GB. | **`156.2 tok/s`** pooled EN · **`269.2 tok/s`** JSON · 100% exact routing |
| **2** | **AutoTune v3 Real VRAM Solver** | Inspects GGUF binary metadata & per-tensor byte sizes in `<1 ms`, computes exact GQA/SWA/SSM KV cache size, and selects among 4 regimes + multi-GPU splits. | Zero-OOM auto-fit across any GPU (`6 GB` → `180 GB` + 128 GB UMA) |
| **3** | **Universal Auto-Router** | Automatically dispatches `qwen4exp` packs to HyperCore and any standard `.gguf` (Mistral 5, Muse, Llama, DeepSeek, Gemma) to the Universal runtime. | `.\WIZZA.cmd run <any-model.gguf>` zero-config launch |
| **4** | **SM89 Adaptive 3/15 (`native-muse`)** | Custom Ada Lovelace fused `IQ2_S`/`IQ2_XS` CUDA decode kernel + dynamic 3-to-15 DFlash-2 proposal controller + BF16 32K KV cache. | **`191.2 tok/s`** JSON · **`77.3 tok/s`** pooled on 30B dense model |
| **5** | **Tensor-Core 16K Chunked Prefill** | Combines Tensor-Core GDN blocks (`WIZZA_GDN_TC=1`), two-pass sparse QSA selection, shared HC scratch, and a **512-slot dynamic PCIe ring**. | **`5,283.7 tok/s`** 16K prefill on RTX 4070 SUPER 12 GB |
| **6** | **Windows Priority & QuickEdit Immunity** | Launches HyperCore workers at `ABOVE_NORMAL_PRIORITY_CLASS` (eliminating background preemption stalls), disables CMD QuickEdit freeze, and uses an async console queue. | **+22–84%** steadier decode under desktop load · zero console freezes |
| **7** | **Chunked 2MB Large-Page Arena** | Pins host MoE weight arenas onto Windows 2 MiB physical pages (`VirtualAlloc2` + `SEC_LARGE_PAGES` + `cudaHostRegister`) paired with AVX-512 VNNI fallback. | Up to **80% large-page coverage**, **+40% DDR5 bandwidth** |
| **8** | **Elastic 262K INT8 KV Cache** | Starts compact (`16,384` cells, ~0.20 GiB) and dynamically borrows cold expert-cache slots as context scales up to **262,144 tokens**. | Full 256K window on a 12 GB GPU |

---

## AutoTune v3 & Hardware Scaling

Drop Wizza Engine onto **any NVIDIA machine** — `server/wizza_autotune.py` probes NVML, PCIe link speed, system RAM, hybrid P/E cores, and GGUF tensor geometry at startup and synthesizes an optimal launch plan automatically (preview anytime with `.\WIZZA.cmd check`):

### GPU Architecture Support (Single Fat Binary)

| NVIDIA Series | Compute Capability | Kernel Profile | Notes |
|---|---|---|---|
| **RTX 20 / T4 Series** | Turing (`sm_75`) | `WIZZA_SM75_PERF` | m8n8k16 INT8 Tensor-Core fused prefill + Turing decode |
| **A100 / A30 Datacenter** | Ampere (`sm_80`) | `WIZZA_SM80_PERF` | Tensor-Core GDN + 128-row fused prompt + HBM2e full-resident |
| **RTX 30 / A4000 / A6000 / Orin** | Ampere (`sm_86` / `sm_87`) | `WIZZA_SM86_PERF` | `WIZZA_QFUSE=0` + `WIZZA_GR_UP75=1` + 128-row staged prefill |
| **RTX 40 / L40S / RTX 6000 Ada** | Ada Lovelace (`sm_89`) | `WIZZA_SM89_PERF` | Full Ada HyperCore + `L2_PF=1` + GDN-TC + **Muse SM89 Adaptive 3/15** |
| **H100 / H200 Datacenter** | Hopper (`sm_90`) | `WIZZA_SM90_PERF` | Fused 128-row prompt + HBM3 80/141 GB full-resident |
| **B100 / B200 / GB200 Datacenter** | Blackwell DC (`sm_100` / `sm_103`) | `WIZZA_SM100_PERF` | `WIZZA_QFUSE=1` + native NVFP4 `w4a4` prefill + 180 GB HBM3e |
| **RTX 50 / RTX PRO Blackwell** | Blackwell (`sm_120`) | `WIZZA_SM120_PERF` | `WIZZA_QFUSE=1` + `L2_PF=off` + NVFP4 `w4a4` + PCIe 5.0 auto-balance |
| **NVIDIA DGX Spark (GB10)** | Blackwell GB10 (`sm_121` + PTX) | `WIZZA_SM121_PERF` | **128 GB Unified Memory (UMA)** · 100% resident MoE · ARM64 Grace (`native-v2/build-dgx-spark.sh`) |

### Automatic VRAM & Unified Memory Tier Scaling

| VRAM / UMA Tier | Example GPUs | KV Cache & Context | Prefill & Ring | Expert Cache & Universal GGUF Strategy |
|---|---|---|---|---|
| **6–8 GB Compact** | RTX 2070, 3060 Ti, 4060, 5060 | `q4_0` · 64K–128K | `auto:8192` · 64-slot ring | DFlash2-only (`+562 MiB` freed) · Dense surgical repack spill |
| **10–14 GB SweetSpot** | RTX 2080 Ti, 3060 12G, 4070 / SUPER / Ti, 5070 | `int8` / `bf16` · **262K** | `auto:24576` · **512-slot auto ring** | Focus `3,288` slots · Muse Full-GPU `IQ2_S` · Mistral MoE-Cache-Spill |
| **16–20 GB High** | RTX 4060 Ti 16G, 4080 SUPER, 5070 Ti, 5080 | `int8` · **262K** | `auto:24576` · **512-slot auto ring** | Expanded GPU MoE cache (~96–98% hit) · Full-GPU 30B `Q4_K_M` |
| **24–28 GB Enthusiast** | RTX 3090, RTX 4090, A5000, L4 | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | >85% Qwen4 experts in VRAM · 24K KV resident |
| **32–48 GB Full-Resident** | RTX 5090 32G, RTX 6000 Ada, A100-40G | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% Qwen4 & Mistral experts in VRAM** · unbiased exact router |
| **64–180 GB Datacenter** | A100-80G, H100/H200, B100/B200, PRO 6000 96G | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% resident across all 4 models** · 64K KV resident |
| **128 GB DGX Spark UMA** | **NVIDIA DGX Spark (GB10 `sm_121`)** | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% resident MoE in UMA** · zero PCIe copy · `UMA_DROP_PAGES=1` |

---

## Wizza Studio & TrueColor Launcher

<div align="center">
  <img src="docs/assets/wizza-studio-cli.png" alt="Wizza Engine TrueColor CLI Launcher and Wizza Studio Web UI" width="100%" />
</div>

---

## Quick Start

### 1. Clone the Repository & Download the Prebuilt Binaries

```powershell
git clone https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
```

Download the prebuilt binaries from the [**GitHub Releases**](https://github.com/siriwiz/wizza-engine/releases) and extract into `bin/`:

```text
wizza-engine/
└── bin/
    ├── wizza-engine.exe      # Multi-series Qwen4 HyperCore fat binary (sm_75–sm_121 + PTX)
    ├── wizza-flashnext.exe   # Multi-series Flash-Next 48L fat binary (sm_75–sm_121 + PTX)
    ├── wizza-gguf.exe        # Universal 100+ architecture GGUF CUDA runtime
    ├── muse-sm89/            # Optional SM89 Adaptive 3/15 Muse build (see native-muse/)
    ├── cudart64_12.dll       # Bundled CUDA 12 runtime (no Toolkit install needed)
    ├── cublas64_12.dll
    └── cublasLt64_12.dll
```

> **Requirements:** Windows 10/11 x64 or Linux (x86_64 / ARM64 DGX Spark) · Python 3.10+ · NVIDIA Driver ≥ 550 (CUDA 12+ compatible).

### 2. Download the Ready-to-Run Qwen4 Model Pack (1 Command)

Pull the complete pre-packaged `Qwen4-35B-A3B` bundle directly from [**Hugging Face**](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack):

```powershell
pip install -U huggingface_hub
hf download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
```

*(You can also drop any `.gguf` model — such as Qwen3.8 Flash-Next, Muse Glimmer 1.5, Mistral 5 Nano, Llama, or DeepSeek — into `models/` and launch it directly with `.\WIZZA.cmd run <path>`.)*

### 3. Launch in One Command

Double-click **`WIZZA.cmd`** (or run directly from PowerShell / Linux `./start-wizza-linux.sh`):

```powershell
.\WIZZA.cmd                   # Interactive 24-bit TrueColor menu + live GPU probe
.\WIZZA.cmd focus             # FOCUS      — Flagship Qwen4 35B exact DFlash2 (156.2 tok/s EN)
.\WIZZA.cmd turbo             # TURBO      — Hybrid MTP + DFlash2 Q4
.\WIZZA.cmd lossless          # LOSSLESS   — 100% bit-exact GDN & exact router
.\WIZZA.cmd flashnext         # FLASH-NEXT — Qwen3.8 IQ2_XS + DFlash2 Q4 (108.0 tok/s EN)
.\WIZZA.cmd muse              # MUSE 1.5   — 30B Dense SM89 Adaptive 3/15 (77.3 tok/s / 191 JSON)
.\WIZZA.cmd mistral5          # MISTRAL 5  — 95B-A7B IQ2_XXS In-Graph MoE Cache (46.7 tok/s)
.\WIZZA.cmd run <model.gguf>  # AUTO-ROUTE — Auto-detect any GGUF & AutoTune v3
.\WIZZA.cmd check             # Dry-run AutoTune v3 & inspect all discovered models
```

Direct one-click launchers are also included: **`start-wizza-qwen4-focus.cmd`**, **`start-wizza-turbo.cmd`**, **`start-wizza-hyper.cmd`**, and **`start-muse-adaptive.cmd`**.

Once running:
- **Wizza Studio Web UI**: `http://127.0.0.1:8090/`
- **OpenAI-Compatible Endpoint**: `http://127.0.0.1:8090/v1`
- **Anthropic Messages Endpoint**: `http://127.0.0.1:8090/v1/messages`
- **Live Telemetry JSON**: `http://127.0.0.1:8090/api/wizza/telemetry`

### Preset Comparison

| Preset / Model | Config File | Backend | Drafting | Best For |
|---|---|---|---|---|
| **Qwen4 Focus** *(Default)* | [`config/wizza-qwen4-focus.json`](config/wizza-qwen4-focus.json) | HyperCore | DFlash2 Q4 Solo · Exact Router | Max English & Thai+Code speed (**156.2 tok/s**, zero bias) |
| **Qwen4 Turbo** | [`config/wizza-qwen4-turbo.json`](config/wizza-qwen4-turbo.json) | HyperCore | Hybrid MTP + DFlash2 Q4 | Content-aware multilingual auto-drafting |
| **Qwen4 Lossless** | [`config/wizza-qwen4-lossless.json`](config/wizza-qwen4-lossless.json) | HyperCore | DFlash2 Q4 · Bit-Exact GDN | Strict reference evaluation |
| **Qwen3.8 Flash-Next** | [`config/wizza-qwen38-flashnext.json`](config/wizza-qwen38-flashnext.json) | HyperCore 48L | DFlash2 Q4 + PLE mmap | Large 65 GB MoE at **108.0 tok/s** on 12 GB VRAM |
| **Muse Glimmer 1.5** | [`config/wizza-muse-glimmer-30b.json`](config/wizza-muse-glimmer-30b.json) | SM89 Adaptive | DFlash-2 Adaptive 3/15 + BF16 KV | 30B dense full-GPU speed (**77.3 tok/s** / **191.2 JSON**) |
| **Mistral 5 Nano** | [`config/wizza-mistral5-nano.json`](config/wizza-mistral5-nano.json) | Universal GGUF | In-Graph MoE Cache + N-Gram | 95B-A7B reasoning model on 12 GB VRAM (**46.7 tok/s**) |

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

Requires **Visual Studio 2022 Build Tools (MSVC)** (or GCC/Clang on Linux/DGX Spark), **CUDA Toolkit 12.9+**, **CMake**, and **Ninja**.

```powershell
# Windows — Full multi-series NVIDIA fat binary (sm_75 → sm_121 + PTX)
cd native-v2
.\build.cmd

# Or fast single-architecture build (e.g., Ada / RTX 40 = sm_89)
.\build.cmd 89
```

```bash
# Linux / NVIDIA DGX Spark (GB10 ARM64 Grace + sm_121)
cd native-v2
./build-dgx-spark.sh
```

To rebuild the optional **SM89 Adaptive 3/15** Muse runtime, see [`native-muse/README.md`](native-muse/README.md).

---

## Repository Structure

```text
wizza-engine/
├── WIZZA.cmd                      # Pure-ASCII cross-locale Windows launcher entry
├── start-wizza-qwen4-focus.cmd    # Direct Qwen4 Focus launcher (156.2 tok/s EN)
├── start-muse-adaptive.cmd        # Direct Muse Glimmer 1.5 SM89 Adaptive launcher
├── start-wizza-turbo.cmd          # Direct Hybrid Turbo launcher
├── start-wizza-linux.sh           # Linux & NVIDIA DGX Spark launcher
├── config/                        # Curated configs (focus, turbo, hyper, lossless, flashnext, muse, mistral5)
├── server/
│   ├── wizza_server.py            # OpenAI + Anthropic SSE gateway, QuickEdit guard & loop recovery
│   ├── wizza_autotune.py          # AutoTune v3 real VRAM budget solver & GGUF geometry inspector
│   ├── wizza_router.py            # Universal Auto-Router (HyperCore + 100+ arch GGUF dispatcher)
│   ├── wizza_launcher.py          # 24-bit TrueColor interactive CLI launcher
│   ├── wizza_engine.py            # HyperCore & Universal GGUF process bridges + exact telemetry
│   └── wizza_tokenizer.py         # Zero-dependency custom BPE tokenizer & chat formatter
├── web/                           # Wizza Studio Web UI (Chat, Live Telemetry, Architecture)
├── native-v2/                     # Pure NVIDIA CUDA C++20 / AVX-512 HyperCore source & build scripts
├── native-muse/                   # SM89 Adaptive 3/15 CUDA patch & build script for Muse Glimmer 1.5
├── tools/                         # Control CLI (wizza_ctl.py) & MTP IQ4_NL transcoder
├── benchmarks/                    # Verified 4-model 16K English suite & historical paired logs
└── docs/assets/                   # High-DPI 2x Retina README visuals, charts & architecture blueprint
```

---

## License & Acknowledgements

Released under the [**MIT License**](LICENSE).

Wizza Engine builds upon and integrates advances from the open-source local inference ecosystem, including the MIT-licensed native CUDA runtime foundation (`native-v2`), `llama.cpp` (`native-muse`), **RadixArk DFlash2** speculative drafting, **Qwen / Mistral / Muse** model architectures, and **AtomicChat** GGUF quantizations.

<div align="center">
  <br/>
  <sub>Engineered with precision · Built for local speed · <b>WIZZA ENGINE v2.0</b></sub>
</div>
