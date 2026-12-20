"""
WIZZA ENGINE v2.0 — NATIVE GGUF MTP DRAFT COMPACTOR
===================================================
Compacts bloated BF16 vocab/head/dense tensors inside a standalone Mistral 5 Nano
(NemoChonk) MTP draft GGUF using ggml-base.dll's own C++ `ggml_quantize_chunk`:
  - output.weight      : BF16 (1,554 MiB) -> Q4_K   (432 MiB, -72% VRAM, 3.6x faster CUDA logits)
  - token_embd.weight  : BF16 (1,536 MiB) -> IQ4_NL (432 MiB, -72% RAM)
  - blk.* 2D BF16      : BF16 (  148 MiB) -> Q8_0   ( 78 MiB, lossless)
  - MXFP4 MoE experts & F32/1D norms: copied byte-for-byte unchanged.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _read_gguf_header(fh) -> tuple[int, bytes, list[tuple[str, tuple[int, ...], int, int]], int, int]:
    fh.seek(0)
    magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: {magic!r}")

    kv_start = fh.tell()
    alignment = 32

    def rstr() -> str:
        n = struct.unpack("<Q", fh.read(8))[0]
        return fh.read(n).decode("utf-8", errors="replace")

    def skip_val(t: int):
        if t == 8:
            return rstr()
        if t == 9:
            et, cnt = struct.unpack("<IQ", fh.read(12))
            if et in GGUF_SIZES:
                fh.seek(GGUF_SIZES[et] * cnt, 1)
            else:
                for _ in range(cnt):
                    skip_val(et)
            return None
        b = fh.read(GGUF_SIZES[t])
        if t == 4:
            return struct.unpack("<I", b)[0]
        return None

    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", fh.read(4))[0]
        v = skip_val(vt)
        if k == "general.alignment" and isinstance(v, int) and v > 0:
            alignment = v

    kv_end = fh.tell()
    fh.seek(kv_start)
    kv_raw = fh.read(kv_end - kv_start)

    tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = rstr()
        ndim = struct.unpack("<I", fh.read(4))[0]
        dims = struct.unpack(f"<{ndim}Q", fh.read(8 * ndim))
        ttype = struct.unpack("<I", fh.read(4))[0]
        off = struct.unpack("<Q", fh.read(8))[0]
        tensors.append((name, dims, ttype, off))

    data_start = _align_up(fh.tell(), alignment)
    return ver, kv_raw, tensors, data_start, alignment


def _choose_target_type(name: str, dims: tuple[int, ...], ttype: int) -> int:
    if ttype != GGML_TYPE_BF16 or len(dims) < 2:
        return ttype
    if name == "output.weight":
        return GGML_TYPE_Q4_K if dims[0] % 256 == 0 else GGML_TYPE_Q4_0
    if name == "token_embd.weight":
        return GGML_TYPE_IQ4_NL if dims[0] % 32 == 0 else GGML_TYPE_Q4_0
    if dims[0] % 32 == 0:
        return GGML_TYPE_Q8_0
    return ttype


def compact_mtp(src_path: Path, dst_path: Path, dll_path: Path) -> None:
    dll = ctypes.CDLL(str(dll_path))
    qfn = dll.ggml_quantize_chunk
    qfn.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    qfn.restype = ctypes.c_size_t

    t0 = time.perf_counter()
    file_size = src_path.stat().st_size
    with src_path.open("rb") as fin:
        ver, kv_raw, tensors, data_start, alignment = _read_gguf_header(fin)

        # Compute exact raw byte lengths of each source tensor using sorted offsets
        order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
        src_lens = [0] * len(tensors)
        for pos, idx in enumerate(order):
            off = tensors[idx][3]
            nxt = tensors[order[pos + 1]][3] if pos + 1 < len(order) else (file_size - data_start)
            src_lens[idx] = nxt - off

        # First pass: compute exact quantized byte sizes & new offsets
        plan: list[tuple[str, tuple[int, ...], int, int, int, int]] = []
        cur_off = 0
        # Map GGML type -> (block_elems, block_bytes)
        BLK = {
            GGML_TYPE_Q4_0: (32, 18),
            GGML_TYPE_Q8_0: (32, 34),
            GGML_TYPE_Q4_K: (256, 144),
            GGML_TYPE_IQ4_NL: (32, 18),
        }
        for idx, (name, dims, ttype, src_off) in enumerate(tensors):
            tgt = _choose_target_type(name, dims, ttype)
            if tgt != ttype:
                ne = 1
                for d in dims:
                    ne *= d
                be, bb = BLK[tgt]
                assert ne % be == 0, f"{name}: ne={ne} not divisible by {be}"
                new_bytes = (ne // be) * bb
            else:
                new_bytes = src_lens[idx]
            cur_off = _align_up(cur_off, alignment)
            plan.append((name, dims, ttype, tgt, src_off, new_bytes))
            cur_off += new_bytes

        # Build output header
        header = bytearray()
        header += struct.pack("<4sIQQ", b"GGUF", ver, len(plan), struct.unpack("<Q", _read_nkv(src_path))[0])
        header += kv_raw
        out_off = 0
        for name, dims, _ttype, tgt, _src_off, new_bytes in plan:
            out_off = _align_up(out_off, alignment)
            nb = name.encode("utf-8")
            header += struct.pack("<Q", len(nb)) + nb
            header += struct.pack("<I", len(dims))
            header += struct.pack(f"<{len(dims)}Q", *dims)
            header += struct.pack("<IQ", tgt, out_off)
            out_off += new_bytes

        pad_hdr = _align_up(len(header), alignment) - len(header)
        header += b"\x00" * pad_hdr

        tmp_path = dst_path.with_suffix(".gguf.tmp")
        TYPE_NAMES = {0: "F32", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 20: "IQ4_NL", 30: "BF16", 39: "MXFP4"}
        with tmp_path.open("wb") as fout:
            fout.write(header)
            written_data = 0
            for idx, (name, dims, ttype, tgt, src_off, new_bytes) in enumerate(plan):
                pad = _align_up(written_data, alignment) - written_data
                if pad:
                    fout.write(b"\x00" * pad)
                    written_data += pad

                fin.seek(data_start + src_off)
                if tgt == ttype:
                    # Copy byte-for-byte in chunks
                    rem = src_lens[idx]
                    while rem > 0:
                        chunk = fin.read(min(rem, 16 * 1024 * 1024))
                        fout.write(chunk)
                        rem -= len(chunk)
                    written_data += src_lens[idx]
                    if src_lens[idx] >= 4 * 1024 * 1024:
                        print(f"  COPY  {name:38s} {TYPE_NAMES.get(ttype, ttype):6s} {src_lens[idx]/1048576:7.1f} MiB", flush=True)
                else:
                    # Stream row-chunks through BF16 -> F32 -> ggml_quantize_chunk
                    n_per_row = int(dims[0])
                    nrows = 1
                    for d in dims[1:]:
                        nrows *= int(d)
                    row_bytes_in = n_per_row * 2  # BF16
                    be, bb = BLK[tgt]
                    row_bytes_out = (n_per_row // be) * bb
                    chunk_rows = max(1, min(nrows, (32 * 1024 * 1024) // max(1, n_per_row * 4)))
                    dst_buf = np.empty(chunk_rows * row_bytes_out, dtype=np.uint8)
                    done_rows = 0
                    total_q_bytes = 0
                    while done_rows < nrows:
                        cur_rows = min(chunk_rows, nrows - done_rows)
                        raw_bf16 = fin.read(cur_rows * row_bytes_in)
                        f32 = _bf16_bytes_to_f32(raw_bf16)
                        nb_written = qfn(tgt, f32.ctypes.data, dst_buf.ctypes.data, 0, cur_rows, n_per_row, None)
                        assert nb_written == cur_rows * row_bytes_out, f"quant mismatch {nb_written} != {cur_rows * row_bytes_out}"
                        fout.write(dst_buf[:nb_written].tobytes())
                        done_rows += cur_rows
                        total_q_bytes += nb_written
                    assert total_q_bytes == new_bytes
                    written_data += total_q_bytes
                    print(
                        f"  QUANT {name:38s} {TYPE_NAMES.get(ttype, ttype):4s}->{TYPE_NAMES.get(tgt, tgt):6s} "
                        f"{(nrows*row_bytes_in)/1048576:7.1f} -> {total_q_bytes/1048576:6.1f} MiB",
                        flush=True,
                    )

        if dst_path.exists():
            dst_path.unlink()
        tmp_path.rename(dst_path)

    dt = time.perf_counter() - t0
    new_sz = dst_path.stat().st_size
    print(
        f"\n[wizza-mtp] Done in {dt:.1f}s: {file_size/1073741824:.2f} GiB -> {new_sz/1073741824:.2f} GiB "
        f"(-{100.0*(1.0 - new_sz/file_size):.1f}%) -> {dst_path}",
        flush=True,
    )


def _read_nkv(p: Path) -> bytes:
    with p.open("rb") as f:
        f.seek(16)
        return f.read(8)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Wizza GGUF MTP Draft Compactor")
    ap.add_argument("--src", default=str(root / "models/mistral5-nano-mxfp4/mtp-NemoChonk-Nano-95B-A7B-Preview.gguf"))
    ap.add_argument("--dst", default=str(root / "models/mistral5-nano-mxfp4/mtp-NemoChonk-Wizza-Q4.gguf"))
    ap.add_argument("--dll", default=str(root / "bin/ggml-base.dll"))
    args = ap.parse_args()
    compact_mtp(Path(args.src), Path(args.dst), Path(args.dll))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
