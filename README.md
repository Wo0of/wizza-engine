<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wizza-dark.svg">
    <img src="docs/assets/wizza-light.svg" width="560" alt="Wizza Engine">
  </picture>
  <br>
  Local AI. Maximum performance.
</p>

<p align="center">
  <a href="https://github.com/siriwiz/wizza-engine/releases/tag/v2.4.0"><img src="https://img.shields.io/badge/Release-v2.4.0-BEFF39?style=for-the-badge&amp;labelColor=141614&amp;logo=github&amp;logoColor=BEFF39" alt="Release v2.4.0"></a>
  <a href="https://github.com/siriwiz/wizza-engine/releases/download/v2.4.0/wizza-engine-v2.4.0-win64-cuda12.zip"><img src="https://img.shields.io/badge/Windows-CUDA%2012-DEF7A8?style=for-the-badge&amp;labelColor=141614&amp;logo=nvidia&amp;logoColor=DEF7A8" alt="Windows CUDA 12"></a>
  <a href="https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack"><img src="https://img.shields.io/badge/Models-Hugging%20Face-FFDC66?style=for-the-badge&amp;labelColor=141614&amp;logo=huggingface&amp;logoColor=FFDC66" alt="Models Hugging Face"></a>
  <br>
  <a href="docs/hardware-tuning.md"><img src="https://img.shields.io/badge/AutoTune-Built%20in-BEFF39?style=for-the-badge&amp;labelColor=141614" alt="AutoTune Built in"></a>
  <a href="server/wizza_server.py"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-DEF7A8?style=for-the-badge&amp;labelColor=141614" alt="API OpenAI + Anthropic"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-ECEFED?style=for-the-badge&amp;labelColor=141614" alt="License MIT"></a>
</p>

## Models

| Model | Edition | Files |
| --- | --- | --- |
| Qwen4 35B A3B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | [Wizza Pack · IQ4_XS](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack) |
| Qwen3.8 Flash-Next | [SC117 · Abliterated](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) | [IQ2_XS · Both parts](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ2_XS) |
| Muse Glimmer 1.5 30B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | [IQ2_S · GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf) |
| Mistral 5 Nano 95B A7B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF) | [IQ2_XXS · GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf) |

## Installation

The Qwen4 setup below requires Windows 10 or 11 (64-bit), an NVIDIA GPU with a current driver, [Python 3.10+](https://www.python.org/downloads/windows/) and 45 GB of free space.

**1. Get Wizza**

Extract the [Wizza source ZIP](https://github.com/siriwiz/wizza-engine/archive/refs/tags/v2.4.0.zip). In the folder containing `WIZZA.cmd`, create a folder called `bin` and extract the [Windows runtime](https://github.com/siriwiz/wizza-engine/releases/download/v2.4.0/wizza-engine-v2.4.0-win64-cuda12.zip) into it.

**2. Download [Qwen4 35B](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack)**

Open PowerShell in the folder containing `WIZZA.cmd` and run these commands once.

```powershell
python -m pip install -U huggingface_hub jinja2 regex
hf download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
```

**3. Start Wizza**

```powershell
.\WIZZA.cmd focus
```

Keep the window open. When the engine is ready, open [localhost:8090](http://127.0.0.1:8090/) to start chatting.

<details>
<summary>Muse Glimmer on Windows</summary>

Use both downloads from step 1. Place the Muse GGUF in `models/muse-glimmer-1.5-30b/`. Wizza selects a [CUDA worker](docs/universal-dense.md) for your hardware. The Windows package targets GeForce RTX 20, 30, 40 and 50 series. Memory requirements depend on the model and context size.

| Window | PowerShell |
| --- | --- |
| 64K · Default | `.\WIZZA.cmd muse` |
| 32K | `.\WIZZA.cmd muse 32k` |
| 256K | `.\WIZZA.cmd muse 256k` |
| 256K · Fast | `.\WIZZA.cmd muse 256k fast` |

Fast can use Q8 KV to save GPU memory. Answers may differ.

</details>

<details>
<summary>Linux installation</summary>

With Git, Python 3.10+, CMake, Ninja and the NVIDIA CUDA Toolkit installed, run:

```bash
git clone --depth 1 --branch v2.4.0 https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U huggingface_hub jinja2 regex
hf download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
CUDA_ARCHS=native bash native-v2/build-dgx-spark.sh q4_lite
python server/wizza_server.py --config config/wizza-qwen4-focus.json
```

Open [localhost:8090](http://127.0.0.1:8090/) once the engine is ready.

</details>
