"""Convert the pinned TensorFold BF16 drafter. The target GGUF is read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import gguf as g
import numpy as np

REVISION = "58774b4a72a121a0ed1dfdb33de1504649b11a3f"
SOURCE_SHA256 = "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"
Q = g.GGMLQuantizationType


def checkpoint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != SOURCE_SHA256:
            raise ValueError(f"Unexpected tensor file. Use TensorFold revision {REVISION}")
        stream.seek(0)
        size = struct.unpack("<Q", stream.read(8))[0]
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    if len(tensors) != 81 or any(t["dtype"] != "BF16" for t in tensors.values()):
        raise ValueError("Expected 81 BF16 tensors")
    return 8 + size, tensors


def add_metadata(writer, target, dc, quant):
    reader = g.GGUFReader(target)
    for key, expected in {
        "general.architecture": "nemochonk", "nemochonk.vocab_size": 262144,
        "nemochonk.block_count": 40, "nemochonk.embedding_length": 3072,
    }.items():
        if reader.fields[key].contents() != expected:
            raise ValueError(f"Incompatible target field {key}")
    if dc["tap_mode"] != "block_readout" or dc["target_layer_ids"] != [0, 10, 19, 29, 39]:
        raise ValueError("Unexpected layer readout profile")
    writer.add_name("TensorFold NemoChonk DFlash2")
    writer.add_block_count(5)
    writer.add_embedding_length(3072)
    writer.add_context_length(1048576)
    writer.add_feed_forward_length(12288)
    writer.add_head_count(24)
    writer.add_head_count_kv(8)
    writer.add_vocab_size(262144)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_freq_base(10000.0)
    writer.add_key_length(128)
    writer.add_value_length(128)
    writer.add_causal_attention(False)
    writer.add_sliding_window(4096)
    writer.add_sliding_window_pattern([True] * 4 + [False])
    writer.add_rope_pattern([True] * 4 + [False])
    # A post-block readout corresponds to the following layer's input slot.
    writer.add_target_layers([i + 1 for i in dc["target_layer_ids"]])
    writer.add_mask_token_id(dc["mask_token_id"])
    for key in ("block_size", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
        getattr(writer, "add_" + key)(dc[key])
    writer.add_file_type({"q8_0": 7, "q4_0": 2}[quant])
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer.ggml.") or "mask_token_id" in key:
            continue
        if field.types[0] == g.GGUFValueType.ARRAY and field.types[1] == g.GGUFValueType.STRING:
            values = [field.parts[i].tobytes() for i in field.data]
        else:
            values = field.contents()
        writer.add_key_value(key, values, *field.types)


def quant_q4_0(x):
    # Signed scale and half-block nibble order used by ggml's reference Q4_0.
    blocks = x.reshape(-1, 32)
    pos = np.abs(blocks).argmax(axis=1)[:, None]
    scale = np.take_along_axis(blocks, pos, axis=1) / -8
    q = np.clip(np.floor(blocks / np.where(scale == 0, 1, scale) + 8.5), 0, 15).astype("uint8")
    packed = np.concatenate([scale.astype("<f2").view("uint8"), q[:, :16] | (q[:, 16:] << 4)], axis=1)
    return packed.reshape(x.shape[0], -1)


def convert(folder, target, quant, output):
    tensor_file = folder / "model.safetensors"
    offset, tensors = checkpoint(tensor_file)
    if output.exists() or output.resolve() == target.resolve():
        raise FileExistsError(f"Choose a new output path. File exists at {output}")
    tmp = output.with_suffix(f".{os.getpid()}.partial")
    writer = g.GGUFWriter(tmp, "dflash")
    dc = json.loads((folder / "config.json").read_bytes())["dflash_config"]
    add_metadata(writer, target, dc, quant)
    mapping = g.get_tensor_name_map(g.MODEL_ARCH.DFLASH, 5)
    for key, meta in tensors.items():
        src = "model." + key + (".weight" if key.endswith("codebook") else "")
        name = mapping.get_name(src, try_suffixes=(".weight",))
        if not name:
            raise ValueError(f"Unmapped tensor {key}")
        raw = np.memmap(tensor_file, mode="r", dtype="<u2", offset=offset + meta["data_offsets"][0],
                        shape=tuple(meta["shape"]))
        qt = getattr(Q, quant.upper()) if raw.ndim == 2 else Q.F32
        if name.startswith("selector_") and quant == "q4_0":
            qt = Q.Q8_0
        array = (raw.astype(np.uint32) << 16).view(np.float32)
        data = quant_q4_0(array) if qt == Q.Q4_0 else g.quantize(array, qt)
        writer.add_tensor(name, data, raw_dtype=qt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    check = g.GGUFReader(tmp)
    if len(check.tensors) != 81:
        raise ValueError("Incomplete GGUF")
    del check
    tmp.rename(output)
    print(output, output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local TensorFold checkpoint directory")
    parser.add_argument("target", type=Path, help="Local AtomicChat target GGUF")
    parser.add_argument("--quant", choices=["q4_0", "q8_0"], default="q4_0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    convert(args.folder, args.target, args.quant,
            args.output or args.folder / f"dflash-NemoChonk-{args.quant}.gguf")
