<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wizza-dark.svg">
    <img src="docs/assets/wizza-light.svg" width="560" alt="Wizza Engine">
  </picture>
  <br>
  Local AI. Maximum performance.
</p>

<p align="center">
  <a href="https://github.com/siriwiz/wizza-engine/releases/tag/v2.5.5"><img src="https://img.shields.io/badge/Release-v2.5.5-BEFF39?style=for-the-badge&amp;labelColor=141614&amp;logo=github&amp;logoColor=BEFF39" alt="Release v2.5.5"></a>
  <a href="https://github.com/siriwiz/wizza-engine/releases/download/v2.5.5/wizza-engine-v2.5.5-windows-x64.7z"><img src="https://img.shields.io/badge/Windows-CUDA%2012-DEF7A8?style=for-the-badge&amp;labelColor=141614&amp;logo=nvidia&amp;logoColor=DEF7A8" alt="Windows CUDA 12"></a>
  <a href="https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack"><img src="https://img.shields.io/badge/Models-Hugging%20Face-FFDC66?style=for-the-badge&amp;labelColor=141614&amp;logo=huggingface&amp;logoColor=FFDC66" alt="Models Hugging Face"></a>
  <br>
  <a href="docs/hardware-tuning.md"><img src="https://img.shields.io/badge/AutoTune-Built%20in-BEFF39?style=for-the-badge&amp;labelColor=141614" alt="AutoTune Built in"></a>
  <a href="server/wizza_server.py"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Anthropic-DEF7A8?style=for-the-badge&amp;labelColor=141614" alt="API OpenAI + Anthropic"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-ECEFED?style=for-the-badge&amp;labelColor=141614" alt="License MIT"></a>
</p>

## What's new in v2.5.5

Attach photos, screenshots, documents and code to a local chat. Preview and zoom before sending. Qwen4 35B A3B can answer questions about images, and Studio keeps drafts separate when you switch conversations.

[Studio files and vision setup](docs/release-2.5.5.md) · [Previous Qwen4 Native High benchmark](docs/release-2.5.4.md)

## Models

| Model | Edition | Files |
| --- | --- | --- |
| Qwen4 35B A3B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | [Wizza Pack · IQ4_XS](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack) |
| Qwen3.8 Flash-Next | [SC117 · Abliterated](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) | [IQ2_XS · Both parts](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/main/IQ2_XS) |
| Muse Glimmer 1.5 30B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | [IQ2_S · GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S.gguf) |
| Mistral 5 Nano 95B A7B | [AtomicChat · Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF) | [IQ2_XXS · GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/blob/main/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf) |

## Installation

The Qwen4 setup below requires Windows 10 or 11 (64-bit), an NVIDIA GPU with a current driver, [Python 3.10+](https://www.python.org/downloads/windows/) and 50 GB of free space.

**1. Download [Wizza for Windows](https://github.com/siriwiz/wizza-engine/releases/download/v2.5.5/wizza-engine-v2.5.5-windows-x64.7z)**

Extract the archive with [7-Zip](https://www.7-zip.org/) and open PowerShell in the folder containing `WIZZA.cmd`. The Windows download includes CUDA and separate offline DFlash2 helpers for Qwen4 and Flash Next.

**2. Install dependencies and download [Qwen4 35B](https://huggingface.co/siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U huggingface_hub jinja2 regex numpy
.\.venv\Scripts\hf.exe download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
```

**Optional Studio attachments.** Run `.\WIZZA.cmd studio-files` once to install PDF and Office readers and download the SHA-256 verified Qwen4 F16 vision projector (899 MB). For document text alone, run `.\WIZZA.cmd studio-files --documents-only`. Text and code files work without this step.

**3. Start Wizza**

If you downloaded a GGUF manually, place it in its own folder inside [models/](models/README.md). Keep all parts of a split model together.

```powershell
.\WIZZA.cmd
```

In the launcher, choose **Select model**, pick your model and choose a mode if prompted. Select **Start engine** and keep PowerShell open. When the engine is ready, open [Wizza Studio](http://127.0.0.1:8090/). Choose **High** or **Extra High** in chat for reasoning. For the model's own thinking template, enable **Settings → Generation → Qwen4 native thinking**.

Double-click **MONITOR.cmd** to open the dashboard in a maximized window with a draggable title bar. You can also open a second terminal and run `.\WIZZA.cmd monitor` for live performance, or select **3 · Performance** while a model is running. Scroll with the mouse wheel, arrows or Page Up/Down. Home and End jump to the top and bottom. Space pauses the display, W opens Studio and Q returns without stopping inference. Use `.\WIZZA.cmd monitor --once` for a snapshot. The host expert allocation and GPU cache can contain the same weights. CPU share describes routing on the last decode.

<details>
<summary>Already have Qwen4 GGUF files?</summary>

Skip the model download. Put every original shard for one Qwen4 35B A3B model in its own folder under `models`. Keep the original filenames. If you have a trunk-only model, keep its matching `.ple` file too.

Run `.\WIZZA.cmd` and select the model. Wizza prepares the files on first use and selects DFlash2 for compatible models. [Offline setup](docs/qwen4-builtin.md)

</details>

<details>
<summary>Using Qwen3.8 Flash Next instead?</summary>

Install the Python dependencies in step 2. Replace the Qwen4 download command with this one to get both IQ2_XS shards.

```powershell
.\.venv\Scripts\hf.exe download SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF --include "IQ2_XS/*.gguf" --local-dir models/qwen38-flashnext-iq2-xs
```

Keep both files together. Allow at least 75 GB of free space for this setup. Run <code>.\WIZZA.cmd</code> and select Flash Next. Wizza prepares the model and chooses settings for your hardware. [Flash Next setup](docs/flashnext-builtin.md)

</details>

<details>
<summary>Upgrading from an earlier version</summary>

Extract the new Windows archive into a fresh folder. Reuse your `models` folder and Python dependencies. Keep the new `bin` and `config` folders. Back up any custom settings.

</details>

<details>
<summary>Muse Glimmer on Windows</summary>

Use the Windows archive and the first two commands in step 2. Place the Muse GGUF in `models/muse-glimmer-1.5-30b/`. Wizza selects a [CUDA worker](docs/universal-dense.md) for your hardware. The Windows package targets GeForce RTX 20, 30, 40 and 50 series. Memory requirements depend on the model and context size.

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

With Git, Python 3.10+, CMake, Ninja and the NVIDIA CUDA Toolkit installed, run the following commands.

```bash
git clone --depth 1 --branch v2.5.5 https://github.com/siriwiz/wizza-engine.git
cd wizza-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U huggingface_hub jinja2 regex numpy
hf download siriwiz/Qwen4-35B-A3B-Uncensored-Wizza-Pack --local-dir models/qwen4-35b-a3b
CUDA_ARCHS=native bash native-v2/build-dgx-spark.sh q4_lite
./start-wizza-linux.sh focus
```

Open [localhost:8090](http://127.0.0.1:8090/) once the engine is ready.

</details>
