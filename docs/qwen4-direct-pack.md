# Qwen4 Auto Pack on the original GGUF shards

Run WIZZA.cmd and choose the AtomicChat IQ4_XS model. Leave both GGUF parts together. Automatic routing checks the installed binary with `--wizza-pack-features` before enabling either feature.

* `ple-q4_1` reads Q4_1 rows from the original table. Each block uses two fp16 parameters and 16 packed nibble pairs. It gives the same values as the prior Q5_1 conversion with all extra bits set to zero.
* `projection-views-v1` uses the complete first shard for the 40-layer trunk with one NextN layer. The loader separates fused projection rows by their byte offsets. The NextN weights remain available to the MTP path. A split trunk still uses the original projection writer.
* Direct views include the final mixer (`output_hc_down.weight` and `output_hc_up.weight`) alongside the layer matrices. This keeps the original Q8_0 weights available for verification. New compatibility packs include the same two Q8_0 weights in their projection file (layout 3). Existing layout 2 files still pass validation against the old layout.
* The pack retains converted small dense weights, tokenizer files and expert indexes. Do not remove either original shard. Shared DFlash2 assets are separate.

The Windows side build `bin/wizza-engine-direct.exe` runs for a single supported GPU (SM 75, 86, 89 or 120) and matching expert kernels. Other installations can build the new source into their normal runtime using `native-v2/build.cmd q4_lite`. A runtime without these features uses the compatibility conversion. Switching to that runtime can require additional free disk space. Keep old generated files until you have verified the active launch arguments and any saved profiles.

## Verification

The native startup log should show the original first shard as `--native-dense-gguf`, the second shard as `--ple-gguf` and the Q4_1 direct message for AtomicChat IQ4_XS. A 40+1 direct pack records `projection_views` equal to 1. The CLI can verify indexes without changing them.

```powershell
python tools/check_qwen4_auto.py
python tools/check_pack_index.py $firstShard
python tools/wizza_autopack.py --gguf $firstShard --verify-index
```

For a verified existing 40+1 pack, `--upgrade-index --direct-views` rechecks the dense payload and source before updating the manifest. This operation leaves all original and generated weight files intact. Use it only with a capable runtime. An older launcher may require a fresh pack.


For the two-shard AtomicChat AD-IQ4_XS on the RTX 4070 SUPER in Focus mode with Q8 hyper-connections enabled, expect 497 native projection matrices (1787.66 MiB) in the engine log. An earlier direct reader loaded 495 and used the dense fallback for the two final mixer weights. Other models or settings can give different counts. Replacing the direct executable takes effect on the next engine start, with no need to rebuild a valid view pack.
