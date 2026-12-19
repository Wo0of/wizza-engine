<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wizza-dark.svg">
    <img src="docs/assets/wizza-light.svg" width="560" alt="Wizza Engine">
  </picture>
  <br>
  Run language models on your own computer.
</p>

## Installation

For Windows 10 or 11 (64-bit) with an NVIDIA GPU, [Python 3.10+](https://www.python.org/downloads/windows/) and 45 GB of free space.

**1. Get Wizza**

Extract the [Wizza source ZIP](https://github.com/siriwiz/wizza-engine/archive/refs/tags/v2.1.0.zip). In the folder containing `WIZZA.cmd`, create a folder called `bin` and extract the [Windows runtime](https://github.com/siriwiz/wizza-engine/releases/download/v2.1.0/wizza-engine-v2.1.0-win64-cuda12.zip) into it.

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
<summary>Linux installation</summary>

With Git, Python 3.10+, CMake, Ninja and the NVIDIA CUDA Toolkit installed, run:

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/siriwiz/wizza-engine.git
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
