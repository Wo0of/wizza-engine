# NemoChonk DFlash2 for Wizza

With the optional SM89 CUDA worker and converted draft installed, select Mistral 5 Nano 95B in WIZZA.cmd and press D while the engine is offline. The CLI equivalent is `WIZZA.cmd nemo dflash2`. For long structured outputs, the CLI also offers `WIZZA.cmd nemo dflash2 hybrid`. Start with `WIZZA.cmd nemo` to use the original profile again.

## Scope

- The opt-in profile pairs AtomicChat Preview Uncensored IQ2_XXS with [TensorFold's Preview draft](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/tree/58774b4a72a121a0ed1dfdb33de1504649b11a3f). Only draft weights are converted. The target still checks each proposal. Floating-point differences in batched verification can change answers.
- Single CUDA SM89 device. Tested on an RTX 4070 SUPER 12 GB. The launcher budgets the expert cache using free VRAM and a measured allowance for context, draft and runtime buffers. Runtime reservations vary with desktop use. A 131,072-token context is configured. This is separate from the input lengths measured in the tests.
- The draft Q4_0 uses a Q8_0 selector. Native readouts follow blocks 0, 10, 19, 29 and 39, with final RMS normalization before projection into the draft. The output projection and target weights are unchanged.
- The optional controller measures verified position advances over ten draft attempts. If progress is below 28 tokens, the next 96 positions can run without a DFlash proposal. Target feature updates continue. The controller restarts on each new request. The standard DFlash2 mode proposes up to four tokens at a 0.60 threshold. Hybrid mode raises the draft ceiling to seven and the threshold to 0.70. Its N-gram component can independently propose up to seven tokens after a match of 16.
- In hybrid mode acceptance counts may include both sources of proposals. Throughput depends on the type of content and how much repeats.

## Rebuild the sidecar

Use the gguf-py module from the same llama.cpp checkout and NumPy. The converter checks the pinned checkpoint SHA-256 and reads the tokenizer from the supplied target. Place config.json and model.safetensors inside the dflash2-tensorfold directory. Choose a fresh output if the file already exists.

```powershell
$dir = 'models/mistral5-nano-iq2-xxs'
$target = "$dir/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf"
python native-nemo/convert_dflash2.py "$dir/dflash2-tensorfold" $target --quant q4_0
```

The installed sidecar path is `models/mistral5-nano-iq2-xxs/dflash2-tensorfold/dflash-NemoChonk-q4_0.gguf`. Q8_0 is a separate test artifact.

## Rebuild the CUDA runtime

Use a standalone checkout of llama.cpp at `414ec44fc9d2cb3577891a0d00d0991860e3f0bf` with Wizza's existing native-muse/muse-sm89.patch and native-muse/muse-fast.patch applied. Apply nemochonk.patch and nemo-yield.patch in this folder with git apply before building llama-server. Use the SM89 CUDA flags in native-muse/build.ps1. Put the server executable under `bin/nemo-dflash2-sm89/wizza-gguf.exe` with the matching DLLs and upstream license. Keep the general-purpose runtime in bin intact.
