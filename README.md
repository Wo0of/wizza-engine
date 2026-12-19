<div align="center">

<img src="docs/assets/wizza-hero-banner.png" alt="Wizza Engine v2.2 — HyperCore + Zero-Config Auto-Pack + Universal GGUF Local AI Engine" width="100%" />

<br/>

[![Release](https://img.shields.io/badge/release-v2.2.0-BDFF39?style=for-the-badge&logo=github&logoColor=070B07&labelColor=111911)](https://github.com/siriwiz/wizza-engine/releases)
[![Hugging Face](https://img.shields.io/badge/Model%20Pack-Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=111911)](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack)
[![NVIDIA CUDA](https://img.shields.io/badge/CUDA-sm__75%20%E2%86%92%20sm__121%20%2B%20DGX%20Spark-22C55E?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=111911)](#-autotune-v3--hardware-scaling)
[![C++20 / AVX-512](https://img.shields.io/badge/Core-C%2B%2B20%20%2B%20AVX--512-38BDF8?style=for-the-badge&logo=cplusplus&logoColor=white&labelColor=111911)](#-building-from-source)
[![API](https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-A3E635?style=for-the-badge&labelColor=111911)](#-api-integration)
[![License: MIT](https://img.shields.io/badge/License-MIT-E2E8F0?style=for-the-badge&labelColor=111911)](LICENSE)

<h3>High-Velocity Multi-Model Local AI Inference on Consumer NVIDIA GPUs</h3>

[What's New in v2.2](#-whats-new-in-v22) · [Benchmarks](#-verified-benchmarks) · [Zero-Config Auto-Pack](#-zero-config-auto-pack) · [Architecture](#-unified-architecture) · [AutoTune v3](#-autotune-v3--hardware-scaling) · [Quick Start](#-quick-start) · [API](#-api-integration)

</div>

---

## What's New in v2.2

**Wizza Engine v2.2** delivers a major **100% lossless** speed and VRAM leap for **Qwen4-35B-A3B** & **Qwen3.8-Flash-Next**, plus a built-in **Zero-Config Pure-Wizza Auto-Packer**:

- **Zero-VRAM Indexed Q8_0 Draft Head + 1,024 Dynamic Context Rows (`IlQ80` MMVQ):** Reads draft head rows directly from the target model's `output.weight` (**`0.0 MiB` draft head**, drafter VRAM cut **`318 → 191 MiB`**, `-127 MiB`), while dynamically injecting up to **1,024 prompt-specific tokens** (`72,058 → 73,082` draft vocab). Boosted Coding acceptance `63.0% → 71.0%` and Math acceptance `69.9% → 75.7%`.
- **Pruned VRAM Selector Codebooks + VRAM Recovery + Lazy CUDA Loading:** Keeps only active pruned rows in VRAM (`21.0 MiB` VRAM + `68.2 MiB` host-mapped fallback), skips unused RoPE tables (`-64 MiB`) and unused staging (`-27 MiB`), and enables `CUDA_MODULE_LOADING=LAZY` (**4.2× faster** cuBLAS warmup: `1,042 → 248 ms`). Reclaims **`+283` GPU MoE expert cache slots** (`3,288 → 3,571` slots on 12 GB) while leaving *more* free WDDM headroom (`819 MiB`).
- **Zero-D2H Prefill-Warmed MoE Expert Cache:** Tallies expert routing during prefill and reassigns lent cache slots directly to the prompt's hottest experts before token 1 (fresh chats reset to the new domain; multi-turn continuations blend to preserve warm decode experts). Reached **`175.6 tok/s`** Coding Turn 1 and **`219.8 tok/s`** Coding Turn 2 on a single **RTX 4070 SUPER 12 GB**.
- **Context-Gated Early Speculative KV Prefetch (4-Slot CUDA Graph Bank):** Streams KV blocks 1 layer early behind GDN layers (`>98.6%` VRAM hit rate at 64K with **zero** expert slots stolen under `--kv-resident`), while automatically gating off for short prompts `≤ 16K` so short tasks pay zero overhead.
- **100% Pure-Wizza Zero-Config Auto-Pack (`tools/wizza_autopack.py`):** Drop *any* `qwen4exp` `.gguf` quant (40L Qwen4 or 48L Flash-Next, IQ1..Q8_0, single- or multi-shard) with **no `pack/` folder** — Wizza builds a **bit-exact `pack/` + tokenizer in `2.9–7.2 s`** with **zero external `gguf` dependency**, auto-shares matching-geometry DFlash2 & profiles, and self-heals automatically if the GGUF changes.

---

## Verified Benchmarks

<div align="center">
  <img src="docs/assets/benchmark-comparison.png" alt="Wizza Engine v2.2 Verified Benchmarks — 4-Model 16K Suite and Paired v2.2 vs v2.0 64K Speedup" width="100%" />
</div>

> **Test Hardware:** NVIDIA GeForce RTX 4070 SUPER 12 GB (PCIe 4.0 x16, Windows 11 WDDM) · AMD Ryzen 9 7900 (12C/24T) · 64 GB DDR5

### 1. Paired Before-vs-After: Wizza v2.2 vs v2.0 (Qwen4-35B-A3B IQ4_XS · Up to 64K + Needle)

Executed head-to-head on identical prompts (`temp=0.6`, `top_p=0.95`, `top_k=20`, `seed=42`, 100% lossless exact routing, 16K & 64K Needle `COBALT-7942-FALCON` **100% PASS**) — see [`benchmarks/wizza-v22-paired-64k-20261219.json`](benchmarks/wizza-v22-paired-64k-20261219.json):

| Metric / Task | Wizza v2.0 (`r640`) | **Wizza v2.2 (`r768`)** | Delta |
|---|---:|---:|---:|
| **GPU Expert Slots (Init / 64K)** | `3,288` / `2,965` | **`3,571`** / **`3,248`** | **`+283 slots`** |
| **Drafter VRAM / Free VRAM** | `318 MiB` / `803 MiB` | **`191 MiB`** / **`816 MiB`** | **`-127 MiB`** |
| **Boot Time** | `16.0 s` | **`14.1 s`** | **`-11.9%`** |
| **Coding** *(512 tok)* | `124.9 tok/s` *(63.0% acc)* | **`167.8 tok/s`** *(71.0% acc)* | **`+34.3%`** |
| **Math** *(512 tok)* | `161.3 tok/s` *(69.9% acc)* | **`202.7 tok/s`** *(75.7% acc)* | **`+25.7%`** |
| **JSON** *(1,280 tok)* | `158.4 tok/s` | **`189.4 tok/s`** | **`+19.6%`** |
| **16K Long + Needle** *(16,343 tok)* | `86.7 tok/s` *(PASS)* | **`99.2 tok/s`** *(PASS)* | **`+14.4%`** |
| **Writing** *(512 tok)* | `90.7 tok/s` | **`98.4 tok/s`** | **`+8.5%`** |
| **64K Long + Needle** *(65,585 tok)* | `90.3 tok/s` *(PASS)* | **`97.5 tok/s`** *(PASS)* | **`+8.0%`** |
| **Pooled Decode (All 6 Tasks)** | **`117.9 tok/s`** | **`137.4 tok/s`** | **`+16.5%`** |

*(Live production `AutoTune`-enabled verification on `bin/wizza-engine.exe v2.2.0` measured **`175.6 tok/s`** Coding Turn 1, **`219.8 tok/s`** Coding Turn 2 multi-turn, and **`199.0 tok/s`** Math.)*

### 2. All 4 Official Models — Unified 16K English Suite

Measured sequentially on the same 7 unique English prompts ([`benchmarks/all-4-models-16k-20261219.json`](benchmarks/all-4-models-16k-20261219.json)) with AutoTune v3 enabled:

| Model | Profile / Engine | Quant | Context | Pooled Decode | Pooled Prefill | Peak Decode Task | Long-Prompt Prefill |
|---|---|---|---:|---:|---:|---|---:|
| **Qwen4 35B A3B** | Focus (`wizza-engine.exe`) | `IQ4_XS` | 256K | **`156.2 tok/s`** *(v2.0)* | **`3,303.8 tok/s`** | Structured JSON **`269.2 tok/s`** | **`5,283.7 tok/s`** *(15.9K)* |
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

## Zero-Config Auto-Pack

Wizza Engine v2.2 includes **`tools/wizza_autopack.py`** — a 100% pure-Wizza, zero-external-dependency GGUF v2/v3 packer built directly into the Auto-Router and Server:

- **Drop any Qwen4 (40L) or Qwen3.8 Flash-Next (48L) `.gguf` quant** (`IQ1_M`..`Q8_0`, single- or multi-shard, Unsloth, AtomicChat, or Hadamard APR) into `models/` and run `.\WIZZA.cmd run <path>` — no manual packing step required.
- **Built-in 17-format vectorized NumPy dequantizer** (`F32/F16/BF16`, `Q4_0..Q8_0`, `Q2_K..Q6_K`, `IQ4_NL/IQ4_XS`, `MXFP4`, `Q2_0`) with exact IEEE round-to-nearest-even BF16 conversion and NaN/Inf validation — **no `gguf` pip package needed**.
- **Bit-exact & ultra-fast:** Verified 100.000% byte-identical on Qwen4-35B-A3B (**`7.2 s`**, 901 tensors / 384 converted) and Qwen3.8-Flash-Next 65 GB 2-shard (**`2.9 s`**, 1,079 tensors).
- **Atomic & self-healing:** Commits `native_experts.txt` last and tracks source GGUF fingerprints in `wizza_pack_meta.json` — swapping the GGUF file automatically triggers a clean repack (`2–5 ms` reuse check when unchanged).
- **Automatic matching-geometry asset sharing:** Automatically shares installed `dflash2-q4.pack`, `draft_vocab.bin`, and `expert-profile.bin` across any quant of the same layer geometry (40L or 48L).

```powershell
# Drop any raw Qwen4 / Flash-Next GGUF and launch directly (auto-packs on first run)
.\WIZZA.cmd run models\my-qwen4-quant\Qwen4-35B-A3B-IQ3_S.gguf

# Or pre-build a pack explicitly
.\WIZZA.cmd pack path\to\Qwen4-35B-A3B.gguf
```

---

## Unified Architecture

<div align="center">
  <img src="docs/assets/architecture-blueprint.png" alt="Wizza Engine v2.2 Unified Architecture Blueprint" width="100%" />
</div>

### End-to-End Execution Pipeline

```mermaid
flowchart LR
    A["Client App / Studio<br/>(OpenAI or Anthropic API)"] --> B["Pure-Wizza Gateway<br/>QuickEdit Guard · Loop Recovery · NVML"]
    B --> C["Auto-Router · Auto-Pack · AutoTune v3<br/>GGUF Header Inspection · Exact VRAM Budget Solver"]
    C -->|"Qwen4 / Flash-Next (Auto-Pack)"| D["HyperCore v2.2 Fast-Path<br/>0 MiB Indexed Q8_0 DFlash2 · 3,571 Slots · Prefill-Warm"]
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
| **1** | **Indexed Q8_0 DFlash2 + 1,024 Ctx Rows** | Custom `IlQ80` indexed MMVQ reads draft head directly from `output.weight` (`0.0 MiB` VRAM), adds 1,024 dynamic prompt tokens, and prunes codebooks to `21.0 MiB` VRAM. | **`-127 MiB`** drafter VRAM · **`+8%`** Coding acc · **`202.7 tok/s`** Math |
| **2** | **Zero-D2H Prefill-Warmed MoE Cache** | Tallies expert routing during prefill and reassigns lent slots directly to the hottest experts of the prompt (fresh chats reset; multi-turn blends). | **`+34–40%`** Coding (**`175.6` / `219.8 tok/s`** multi-turn) · **`+16.5%`** pooled |
| **3** | **Zero-Config Pure-Wizza Auto-Pack** | Self-contained GGUF v2/v3 packer (`tools/wizza_autopack.py`) with 17 built-in dequantizers, atomic commit, fingerprint invalidation & shared DFlash2 reuse. | **`2.9–7.2 s`** bit-exact pack · zero external `gguf` dependency |
| **4** | **Context-Gated Early KV Prefetch** | 4-slot CUDA Graph bank runs 1-layer-early async KV streaming behind GDN layers above `16K` and disables it completely for short prompts `≤ 16K`. | **`>98.6%`** KV hit at 64K · **0** stolen slots · zero short-prompt overhead |
| **5** | **AutoTune v3 Real VRAM Solver** | Inspects GGUF headers & per-tensor byte sizes in `<1 ms`, computes exact GQA/SWA/SSM KV math, and picks WDDM-safe reserves (`768 MiB`) + multi-GPU splits. | **`3,571` slots** (`819 MiB` free) on 12 GB · zero-OOM `6 GB → 180 GB + UMA` |
| **6** | **SM89 Adaptive 3/15 (`native-muse`)** | Custom Ada Lovelace fused `IQ2_S`/`IQ2_XS` CUDA decode kernel + dynamic 3-to-15 DFlash-2 proposal controller + BF16 32K KV cache. | **`191.2 tok/s`** JSON · **`77.3 tok/s`** pooled on 30B dense model |
| **7** | **Chunked 2MB Large-Page Arena + Lazy CUDA** | Pins host MoE weight arenas onto Windows 2 MiB physical pages (`VirtualAlloc2` + `SEC_LARGE_PAGES`) with `CUDA_MODULE_LOADING=LAZY` and `ABOVE_NORMAL` pool priority. | **4.2× faster** warmup (`248 ms`) · **+40% DDR5 bandwidth** · zero console freezes |
| **8** | **Elastic 262K INT8 KV Cache** | Starts compact (`16,384` cells, ~0.20 GiB) and grows dynamically up to **262,144 tokens** (with 100% 64K Needle recall). | Full 256K context on a single 12 GB GPU |

---

## AutoTune v3 & Hardware Scaling

Drop Wizza Engine onto **any NVIDIA machine** — `server/wizza_autotune.py` probes NVML, PCIe link speed, system RAM, hybrid P/E cores, and GGUF tensor geometry at startup and synthesizes an optimal launch plan automatically (preview anytime with `.\WIZZA.cmd check`):

### GPU Architecture Support (Single Fat Binary)

| NVIDIA Series | Compute Capability | Kernel Profile | Notes |
|---|---|---|---|
| **RTX 20 / T4 Series** | Turing (`sm_75`) | `WIZZA_SM75_PERF` | m8n8k16 INT8 Tensor-Core fused prefill + Turing decode |
| **A100 / A30 Datacenter** | Ampere (`sm_80`) | `WIZZA_SM80_PERF` | Tensor-Core GDN + 128-row fused prompt + HBM2e full-resident |
| **RTX 30 / A4000 / A6000 / Orin** | Ampere (`sm_86` / `sm_87`) | `WIZZA_SM86_PERF` | `WIZZA_QFUSE=0` + `WIZZA_GR_UP75=1` + 128-row staged prefill |
| **RTX 40 / L40S / RTX 6000 Ada** | Ada Lovelace (`sm_89`) | `WIZZA_SM89_PERF` | Full Ada HyperCore v2.2 + `L2_PF=1` + GDN-TC + **Muse SM89 Adaptive 3/15** |
| **H100 / H200 Datacenter** | Hopper (`sm_90`) | `WIZZA_SM90_PERF` | Fused 128-row prompt + HBM3 80/141 GB full-resident |
| **B100 / B200 / GB200 Datacenter** | Blackwell DC (`sm_100` / `sm_103`) | `WIZZA_SM100_PERF` | `WIZZA_QFUSE=1` + native NVFP4 `w4a4` prefill + 180 GB HBM3e |
| **RTX 50 / RTX PRO Blackwell** | Blackwell (`sm_120`) | `WIZZA_SM120_PERF` | `WIZZA_QFUSE=1` + `L2_PF=off` + NVFP4 `w4a4` + PCIe 5.0 auto-balance |
| **NVIDIA DGX Spark (GB10)** | Blackwell GB10 (`sm_121` + PTX) | `WIZZA_SM121_PERF` | **128 GB Unified Memory (UMA)** · 100% resident MoE · ARM64 Grace (`native-v2/build-dgx-spark.sh`) |

### Automatic VRAM & Unified Memory Tier Scaling

| VRAM / UMA Tier | Example GPUs | KV Cache & Context | Prefill & Ring | Expert Cache & Universal GGUF Strategy |
|---|---|---|---|---|
| **6–8 GB Compact** | RTX 2070, 3060 Ti, 4060, 5060 | `q4_0` · 64K–128K | `auto:8192` · 64-slot ring | DFlash2 Indexed solo (`+689 MiB` freed) · Dense surgical repack spill |
| **10–14 GB SweetSpot** | RTX 2080 Ti, 3060 12G, 4070 / SUPER / Ti, 5070 | `int8` / `bf16` · **262K** | `auto:24576` · **512-slot auto ring** | Focus **`3,571` slots** (`768 MiB` WDDM-safe reserve) · Muse Full-GPU · Mistral MoE-Spill |
| **16–20 GB High** | RTX 4060 Ti 16G, 4080 SUPER, 5070 Ti, 5080 | `int8` · **262K** | `auto:24576` · **512-slot auto ring** | Expanded GPU MoE cache (~96–98% hit) · Full-GPU 30B `Q4_K_M` |
| **24–28 GB Enthusiast** | RTX 3090, RTX 4090, A5000, L4 | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | >85% Qwen4 experts in VRAM · 24K KV resident |
| **32–48 GB Full-Resident** | RTX 5090 32G, RTX 6000 Ada, A100-40G | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% Qwen4 & Mistral experts in VRAM** · unbiased exact router |
| **64–180 GB Datacenter** | A100-80G, H100/H200, B100/B200, PRO 6000 96G | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% resident across all 4 models** · 64K KV resident |
| **128 GB DGX Spark UMA** | **NVIDIA DGX Spark (GB10 `sm_121`)** | `int8` · **262K** | `auto:32768` · **512-slot auto ring** | **100% resident MoE in UMA** · zero PCIe copy · `UMA_DROP_PAGES=1` |

---

## Wizza Studio & TrueColor Launcher

<div align="center">
  <img src="docs/assets/wizza-studio-cli.png" alt="Wizza Engine v2.2 TrueColor CLI Launcher and Wizza Studio Web UI" width="100%" />
</div>

---

## Quick Start

### 1. Clone the Repository & Download the Prebuilt Binaries

```powershell
git clone https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
```

Download the prebuilt binaries from [**GitHub Releases**](https://github.com/siriwiz/wizza-engine/releases) and extract into `bin/`:

```text
wizza-engine/
└── bin/
    ├── wizza-engine.exe      # Multi-series Qwen4 HyperCore v2.2 fat binary (sm_75–sm_121 + PTX)
    ├── wizza-flashnext.exe   # Multi-series Flash-Next 48L v2.2 fat binary (sm_75–sm_121 + PTX)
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

*(You can also drop **any** `.gguf` model — including any raw Qwen4 / Flash-Next quant without a `pack/` folder, Muse Glimmer 1.5, Mistral 5 Nano, Llama, or DeepSeek — into `models/` and launch directly with `.\WIZZA.cmd run <path>`.)*

### 3. Launch in One Command

Double-click **`WIZZA.cmd`** (or run directly from PowerShell / Linux `./start-wizza-linux.sh`):

```powershell
.\WIZZA.cmd                   # Interactive 24-bit TrueColor menu + live GPU probe
.\WIZZA.cmd focus             # FOCUS      — Flagship Qwen4 v2.2 Indexed Q8_0 DFlash2 (175-220 tok/s)
.\WIZZA.cmd turbo             # TURBO      — Hybrid MTP + Indexed Q8_0 DFlash2
.\WIZZA.cmd lossless          # LOSSLESS   — 100% bit-exact GDN & exact router
.\WIZZA.cmd flashnext         # FLASH-NEXT — Qwen3.8 IQ2_XS + Indexed Q8_0 DFlash2 (v2.2)
.\WIZZA.cmd muse              # MUSE 1.5   — 30B Dense SM89 Adaptive 3/15 (77.3 tok/s / 191 JSON)
.\WIZZA.cmd mistral5          # MISTRAL 5  — 95B-A7B IQ2_XXS In-Graph MoE Cache (46.7 tok/s)
.\WIZZA.cmd run <model.gguf>  # AUTO-ROUTE — Auto-Pack (if needed) + AutoTune v3 + Launch
.\WIZZA.cmd pack <model.gguf> # AUTO-PACK  — Pre-build bit-exact pack/ for any qwen4exp GGUF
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
| **Qwen4 Focus v2.2** *(Default)* | [`config/wizza-qwen4-focus.json`](config/wizza-qwen4-focus.json) | HyperCore v2.2 | Indexed Q8_0 DFlash2 (+1,024 ctx) · Exact Router | Max speed (**202.7 Math / 175.6–219.8 Code**, zero bias, 3,571 slots) |
| **Qwen4 Turbo v2.2** | [`config/wizza-qwen4-turbo.json`](config/wizza-qwen4-turbo.json) | HyperCore v2.2 | Hybrid MTP + Indexed Q8_0 DFlash2 | Content-aware multilingual auto-drafting |
| **Qwen4 Lossless v2.2** | [`config/wizza-qwen4-lossless.json`](config/wizza-qwen4-lossless.json) | HyperCore v2.2 | Indexed Q8_0 DFlash2 · Bit-Exact GDN | Strict reference evaluation |
| **Qwen3.8 Flash-Next v2.2** | [`config/wizza-qwen38-flashnext.json`](config/wizza-qwen38-flashnext.json) | HyperCore 48L v2.2 | Indexed Q8_0 DFlash2 + Context-Gated KV Prefetch | Large 65 GB MoE on 12 GB VRAM |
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
├── start-wizza-qwen4-focus.cmd    # Direct Qwen4 Focus v2.2 launcher (175-220 tok/s)
├── start-muse-adaptive.cmd        # Direct Muse Glimmer 1.5 SM89 Adaptive launcher
├── start-wizza-turbo.cmd          # Direct Hybrid Turbo v2.2 launcher
├── start-wizza-linux.sh           # Linux & NVIDIA DGX Spark launcher
├── config/                        # Curated v2.2 configs (focus, turbo, hyper, lossless, flashnext, muse, mistral5)
├── server/
│   ├── wizza_server.py            # OpenAI + Anthropic SSE gateway, self-healing Auto-Pack & loop recovery
│   ├── wizza_autotune.py          # AutoTune v3 real VRAM budget solver & GGUF geometry inspector
│   ├── wizza_router.py            # Universal Auto-Router (Auto-Pack + HyperCore v2.2 + 100+ arch GGUF)
│   ├── wizza_launcher.py          # 24-bit TrueColor interactive CLI launcher (`run`, `pack`, `check`)
│   ├── wizza_engine.py            # HyperCore & Universal GGUF process bridges + exact telemetry
│   └── wizza_tokenizer.py         # Zero-dependency custom BPE tokenizer & chat formatter
├── tools/
│   ├── wizza_autopack.py          # 100% Pure-Wizza zero-config GGUF v2/v3 Auto-Packer (17 dequantizers)
│   ├── wizza_ctl.py               # Engine control CLI
│   └── wizza_quantize_mtp.py      # MTP IQ4_NL transcoder
├── web/                           # Wizza Studio Web UI (Chat, Live Telemetry, Architecture)
├── native-v2/                     # NVIDIA CUDA C++20 / AVX-512 HyperCore v2.2 source & build scripts
├── native-muse/                   # SM89 Adaptive 3/15 CUDA patch & build script for Muse Glimmer 1.5
├── benchmarks/                    # Verified 4-model 16K suite & paired v2.2 vs v2.0 64K logs
└── docs/assets/                   # High-DPI 2x Retina README visuals (website logo + Wordmark)
```

---

## License & Acknowledgements

Released under the [**MIT License**](LICENSE).

Wizza Engine builds upon and extends the open-source local inference ecosystem:
- **`native-v2` CUDA/CPU Runtime Foundation:** Derived from and integrating MIT-licensed advances from [**JetBrains-Hardware/Strata**](https://github.com/JetBrains-Hardware/Strata) (Niko1221, JetBrains, and Strata contributors), extended in Wizza with `IlQ80` indexed draft head kernels, context-gated 4-slot KV prefetch graph banks, RAM-arena/elastic-KV prefill cache warming, Windows WDDM tuning, and multi-series CUDA profiles.
- **Universal GGUF & Muse SM89 Backend:** Built on [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`native-muse/LICENSE.llama.cpp`).
- **Models & Drafting:** **RadixArk DFlash2**, **Qwen / Mistral / Muse** model architectures, and **AtomicChat** GGUF quantizations.
- **100% Pure-Wizza Layers:** `tools/wizza_autopack.py`, `server/` (Gateway, AutoTune v3, Universal Auto-Router, TrueColor Launcher, BPE Tokenizer), `web/` Wizza Studio UI, and Windows/Linux launchers.

<div align="center">
  <br/>
  <sub>Engineered with precision · Built for local speed · <b>WIZZA ENGINE v2.2</b></sub>
</div>
