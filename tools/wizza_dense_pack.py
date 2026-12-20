"""Index a single GGUF and optionally produce lossless IQ2_XS planes for CUDA experiments.

The sidecar is not a GGUF. Keep the original for all normal Wizza runtimes.
No quantization or tensor skipping. NumPy is needed only when writing planes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wizza_autopack import WizzaGgufFile


def matrix(t):
    # WizzaGgufFile pads GGUF shapes with trailing ones up to four dimensions.
    return len(t.dims) >= 2 and t.dims[1] > 1 and all(n == 1 for n in t.dims[2:])


def pack_tensor(src, dest, tensor, offset):
    import numpy as np

    if tensor.type_name != "IQ2_XS" or not matrix(tensor) or tensor.dims[0] % 256:
        raise ValueError(f"Expected a 2-D IQ2_XS matrix: {tensor.name}")
    count = tensor.elements // 256
    if count * 74 != tensor.nbytes:
        raise ValueError("IQ2_XS block size mismatch")
    src.seek(offset)
    original = src.read(count * 74)
    if len(original) != tensor.nbytes:
        raise EOFError(tensor.name)
    x = np.frombuffer(original, dtype=np.uint8).reshape(count, 74)
    # Aligned start per plane, including matrices with an odd number of blocks.
    layout = {}
    for name, first, last in (("codes", 2, 66), ("scales", 66, 74), ("d", 0, 2)):
        dest.write(b"\0" * (-dest.tell() % 128))
        start = dest.tell()
        dest.write(x[:, first:last].tobytes(order="C"))
        layout[name] = dict(offset=start, size=dest.tell() - start, width=last-first)
    end = dest.tell()
    # Invert the written mapping using the recorded offsets, not the in-memory slices.
    y = np.empty_like(x)
    for name, first, last in (("d", 0, 2), ("codes", 2, 66), ("scales", 66, 74)):
        part = layout[name]
        dest.seek(part["offset"])
        data = dest.read(part["size"])
        y[:, first:last] = np.frombuffer(data, dtype=np.uint8).reshape(count, last-first)
    if not np.array_equal(x, y):
        raise ValueError("Round trip failed for " + tensor.name)
    dest.seek(end)
    return {"blocks": count, "planes": layout, "source_sha256": hashlib.sha256(original).hexdigest()}


def build(model: Path, out: Path, names: list[str], all_iq2: bool):
    g = WizzaGgufFile(model)
    eligible = {t.name for t in g.tensors if t.type_name == "IQ2_XS" and matrix(t)}
    selected = eligible if all_iq2 else set(names)
    if not selected <= eligible:
        raise ValueError(f"Missing or incompatible tensor(s) {sorted(selected-eligible)}")
    rows = []
    last = g.data_start
    for t in sorted(g.tensors, key=lambda t: t.offset):
        off = g.data_start + t.offset
        if off < last or off + t.nbytes > g.file_size:
            raise ValueError(f"Invalid tensor range {t.name}")
        last = off + t.nbytes
        rows.append(dict(name=t.name, dims=t.dims, quant=t.type_name, offset=off, size=t.nbytes))
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError("Duplicate GGUF tensor name")
    out.mkdir(parents=True, exist_ok=False)
    with model.open("rb") as src:
        meta = dict(version=1, source=model.name, file_size=g.file_size, data_start=g.data_start,
                    directory_sha256=hashlib.sha256(src.read(g.data_start)).hexdigest(),
                    architecture=g.metadata.get("general.architecture"), tensors=rows)
        if selected:
            meta["layout"] = "IQ2_XS planes, 256 weights/block, little endian"
            meta["payload"] = "planes.bin"
            by_name = {t.name: t for t in g.tensors}
            with (out / meta["payload"]).open("xb+") as dest:
                for row in rows:
                    if row["name"] in selected:
                        row["packed"] = pack_tensor(src, dest, by_name[row["name"]], row["offset"])
                meta["payload_bytes"] = dest.tell()
    # Publish the index last. An interrupted pack never has a complete index.
    temp = out / "index.tmp"
    temp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    temp.rename(out / "index.json")
    print(f"Indexed {len(rows)} tensors, {len(eligible)} eligible IQ2_XS matrices, {len(selected)} packed and verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("new_folder", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tensor", action="append", default=[], help="Repeat for each matrix to pack")
    group.add_argument("--all-iq2", action="store_true", help="Write all 2-D IQ2_XS matrices to a sidecar")
    args = parser.parse_args()
    build(args.gguf, args.new_folder, args.tensor, args.all_iq2)
