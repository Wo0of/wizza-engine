## What's new in Wizza Engine v2.5.6

- Attach photos, screenshots, code and documents in Studio. Use **+**, drag files into chat or paste a screenshot.
- Preview files, zoom in on an image and move through attachments with the arrow keys. Drafts stay with their conversation when switching chats.
- Ask Qwen4 35B A3B about images through Studio or `/v1/chat/completions`. The CPU encoder runs locally. Wizza reuses the last eight image embeddings in system RAM.
- Keep the same native Windows inference engine and DFlash2 helpers as v2.5.4.

## One Windows launcher

Download **wizza-engine-v2.5.6-windows-x64.7z** from Assets. Extract it into a fresh folder, place your existing model in `models` and open **WIZZA.cmd**. Select the model and start the engine. The Windows package includes a private Python runtime, the document readers and the CPU image encoder. No pip command or separate setup step is needed.

For Qwen4 35B A3B, the first picture you attach in Studio automatically fetches the [AtomicChat F16 projector](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/blob/e2b8f44da7572a0aab765d53989773b6e73eac43/mmproj-Qwen4-35B-A3B-F16.gguf) if missing. This one-time download needs internet and about 899 MB of disk space. Studio shows progress, checks SHA-256 and enables images without restarting the engine. Keep the file in `cache/vision` to reuse it offline. Text chats and documents do not trigger this download.

The model weights are separate. The GitHub source archives omit the Windows runtime. Existing users can keep their model and projector files.

## Scope and limits

- Vision was tested on Qwen4 35B A3B IQ4_XS with an RTX 4070 SUPER 12 GB. The first read of a new picture can take several seconds on the CPU. Images consume context tokens and may increase GPU memory use.
- Studio accepts up to eight files per message and eight images per conversation. It sends attachments only to local Wizza. Sent attachments are stored in the browser. Unsent drafts are held in memory.
- PDF, DOCX, PPTX and XLSX support extracts text. Attach scanned pages as images. Text extraction is limited to 150,000 characters per file.
- For API image input, first attach an image in Studio to prepare the projector. Then use a user message with an `image_url` part containing a base64 data URL. Remote image URLs are disabled.
