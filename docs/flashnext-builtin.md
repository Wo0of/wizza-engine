# Flash Next offline DFlash2

Place the complete GGUF (all shards together) in a folder under models/. Select the target in WIZZA.cmd or run `WIZZA.cmd flashnext` for the original SC117 install. If that install is absent, the shortcut accepts a single discovered Flash Next target. With several targets choose one in the menu.

Keep `bin/flashnext-dflash2-v1.zip` with the Wizza runtime. The first launch restores four verified files into `models/_shared/qwen38-flashnext/` without a network connection. This cache can be regenerated when the archive is present. The per-target pack is separate. Keep every target GGUF shard, including the one with the PLE table.

The Q4 label describes the draft. The Flash Next draft (339,694,592 bytes, 48-layer target, output taps) and Qwen4 draft (222,655,488 bytes, 40-layer target, block-input taps) are not interchangeable. Target eligibility depends on geometry, the actual expert type pairs reported by the installed CUDA runtime, PLE layout, and matching tokenizer. Incompatible targets go to the Universal GGUF route without this draft, subject to backend support. An invalid archive fails verification. Only the installed SC117 IQ2_XS target has been tested end to end here.

For runtime maintainers, `python -B tools/wizza_flashnext.py` assembles the archive from an existing verified stock helper set in models/qwen38-flashnext-iq2-xs/. The binary archive is outside source control. A source-only checkout requires those assets or a runtime containing the archive. Keep the model's license and attribution with any distribution.

## Automatic scheduling

Launch WIZZA.cmd and select the complete Flash Next target. The router inspects the actual expert tensors in all shards, counts the PLE separately and selects a compatible executable before AutoPack. A dedicated SM89 file no longer shadows the main runtime. No files are downloaded. Existing manual configs remain separate.

The launch plan accounts for free VRAM, RAM pressure, GPU architecture, peer GPUs, CPU topology, estimated expert residency and PCIe. It keeps conservative draft windows on compact systems and pre-Ampere cards. Eligible single-GPU systems use a longer draft window and lookup. A split AMD L3 can limit worker placement to one domain. Wider PCIe links can retain native CPU/PCIe timing. Supported Intel hybrid systems can time affinity choices at startup. A matching previous calibration takes precedence. The console distinguishes a hardware plan from a measured result. A hardware plan does not run a full benchmark on first launch.

## Windows CUDA builds

- Run native-v2/build.cmd flash_next with the active CUDA toolkit. The default build checks nvcc --list-gpu-code for supported targets from SM75 through SM121 and adds PTX for its highest selected target. An explicit CUDA_ARCHS list still overrides this. The primary executable is bin/wizza-flashnext.exe.
- With a toolkit that supports older devices (tested compiler 12.9), native-v2/build.cmd flash_legacy builds bin/flashnext-legacy/wizza-flashnext.exe for SM60, SM61 and SM70. The pre-Turing build omits optional large-parameter prefill kernels to meet Pascal's 4096-byte argument limit.
- native-v2/build.cmd flash_maxwell builds bin/flashnext-maxwell/wizza-flashnext.exe for SM50. It also omits the optional GDN megakernel that requires system-scope atomics. Use the matching driver, runtime libraries, host ISA and sufficient memory. A compiled target is not hardware validation.
- The router selects legacy executables only for the corresponding GPU families. A missing compatible executable prevents the native Flash Next route. For a mixed-generation system, select the intended device with CUDA_VISIBLE_DEVICES before starting Wizza. Legacy GPU peer scheduling is disabled.
- Windows binaries cannot be run directly on ARM64 Linux. Use native-v2/build-dgx-spark.sh flash_next for DGX Spark. SM121 device code in the Windows build is not a Linux binary.

## Native Flash Next validation

Use a CUDA build configured with -DWIZZA_GEOMETRY=flash_next. Build the optional target with cmake --build <build-dir> --target check_flashnext_cuda and run check_flashnext_cuda from the build folder with the CUDA runtime available. It checks CPU/CUDA sizes, compares dequantization and matrix-vector results against CPU reference values for selected types and runs synthetic grouped kernels. This test is specific to a full-format build. Some deliberately reduced builds omit Q6_K.

The native expert path covers compatible mixed layouts in the 1, 2, 3, 4, 5, 6 and 8-bit families, including IQ1_S gate/up, Q1_0, MXFP4, Q5_1 gate/up and additional trellis combinations. The down projection has width 640, so 256-element blocks cannot be used for that row. For example IQ4_XS with Q8_0 down has valid row geometry. IQ4_XS with Q4_K down does not. A valid expert layout alone does not guarantee full-model compatibility. This is independent of the 4-bit draft.

The calibration cache uses the verified identities of the three inference helpers and retains the binary, target weights and hardware in its key. Restoring the same verified archive can reuse a local measurement. A different executable, target or middle shard invalidates a measurement. The default hardware plan continues without a manual calibration. The tuning choice affects scheduling and draft length, leaving the user's thinking and sampling choices in place.

## Attribution

The Windows release includes a Q4 conversion of [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6), revision a22a1744. The drafter was quantized and repacked for local inference. The archive includes the Apache 2.0 license in bin/licenses/Apache-2.0.txt. Download the target GGUF separately from [SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF).
