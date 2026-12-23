## What's new in Wizza Engine v2.5.5

- Attach photos, screenshots, code and documents in Studio. Use **+**, drag files into chat or paste a screenshot.
- Preview files, zoom in on an image and move through attachments with the arrow keys. Drafts stay with their conversation when switching chats.
- Ask Qwen4 35B A3B about images through Studio or `/v1/chat/completions`. The CPU encoder runs locally. Wizza reuses the last eight image embeddings in system RAM.
- Keep the same native Windows inference engine and DFlash2 helpers as v2.5.4.

## Windows setup

Download **wizza-engine-v2.5.5-windows-x64.7z** from Assets. Extract into a fresh folder. Keep your existing models and point Wizza at them. The source archives omit the runtime and CPU encoder.

Text and code files work directly in Studio. For images and PDF or Office text, run the following once from PowerShell in the extracted folder, then start Wizza with Qwen4 35B A3B.

```powershell
.\WIZZA.cmd studio-files
.\WIZZA.cmd
```

Setup installs reader libraries locally and downloads the [AtomicChat F16 vision projector](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/blob/e2b8f44da7572a0aab765d53989773b6e73eac43/mmproj-Qwen4-35B-A3B-F16.gguf) once (899 MB, SHA-256 checked). It leaves the main model untouched. For documents alone, use `.\WIZZA.cmd studio-files --documents-only` to skip the projector. Restart a running engine and refresh Studio after setup.

## Scope and limits

- Vision was tested on Qwen4 35B A3B IQ4_XS with an RTX 4070 SUPER 12 GB. The first read of a new picture can take several seconds on the CPU. Images consume context tokens and may increase GPU memory use.
- Studio accepts up to eight files per message and eight images per conversation. It sends attachments only to local Wizza. Sent attachments are stored in the browser. Unsent drafts are held in memory.
- PDF, DOCX, PPTX and XLSX support extracts text. Attach scanned pages as images. Text extraction is limited to 150,000 characters per file.
- For API image input, use a user message with an `image_url` part containing a base64 data URL. Remote image URLs are disabled.
