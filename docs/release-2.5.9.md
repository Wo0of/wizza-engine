# Wizza Engine v2.5.9

## What’s new in v2.5.9

**Wizza Desktop for Windows** brings the model picker, engine controls and chat into one window. Open `Wizza Desktop.exe` next to `WIZZA.cmd`. Electron is bundled, so there is no separate Node.js installation.

- **Control the engine from chat.** Choose a GGUF and engine mode, start inference or unload the model. Desktop can also connect to a running Wizza server on port 8090. Only the session that started the engine can stop it.
- **Inspect a reply.** The footer shows elapsed time, tokens per second and token count. Open Telemetry on the right to see prefill, first token, first answer and hardware usage alongside your conversation.
- **Adjust generation.** The settings panel includes context length, reasoning, sampling, seed and system prompts. Context options depend on the model. Apply a new context on the next engine start. Longer contexts can use more RAM and take longer.
- **Read equations offline.** Chat renders inline and display math alongside Markdown and code. About lists hardware and API connection details.

## Get started

1. Download `wizza-engine-v2.5.9-windows-x64.7z` from Assets. Extract it to a new writable folder with 7-Zip. The GitHub source archives omit the Windows runtimes.
2. Keep your existing model folders or add a GGUF under `models`. For [AtomicChat Qwen4 AD-IQ4_XS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/main), keep both shards together under `models/qwen4-35b-a3b-iq4-xs-atomic` with their original names. Model weights are a separate download.
3. Open `Wizza Desktop.exe`, refresh the model menu, select a model and click **Start engine**. The console and browser workflow remains available through `WIZZA.cmd`.

The Windows package keeps the native engine binaries from v2.5.8. Desktop, the developer preview and the browser have separate chat histories.

![Wizza Desktop with the Telemetry panel open](assets/wizza-desktop.png)
