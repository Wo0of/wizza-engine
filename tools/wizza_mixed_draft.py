"""Build a Flash Next DF2P candidate by promoting whole fused groups from original BF16."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

SOURCE = 'd6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def group(name):
    # Each fused CUDA launch requires one weight format for all of its segments.
    prefix, leaf, _ = name.rsplit('.', 2) if name.count('.') >= 2 else ('', '', '')
    if leaf in ('q_proj', 'k_proj', 'v_proj'):
        return prefix + '.qkv'
    if leaf in ('gate_proj', 'up_proj'):
        return prefix + '.gate_up'
    return name


def q8(blocks):
    scale = np.max(np.abs(blocks), axis=1) / 127.
    q = np.rint(blocks / np.where(scale == 0, 1, scale)[:, None]).clip(-127, 127).astype('i1')
    buf = np.empty((len(q), 34), dtype='u1')
    buf[:, :2] = scale.astype('<f2').view('u1').reshape(-1, 2)
    buf[:, 2:] = q.view('u1')
    return buf, q * scale.astype('<f2').astype('f')[:, None]


def build(source, base, dest, budget):
    if not 1 <= budget <= 256 or dest.exists():
        raise ValueError('Choose a new output file and 1..256 MiB of extra weight storage')
    if digest(source) != SOURCE:
        raise ValueError('Expected official incoai Flash Next DFlash2 BF16 revision a22a1744')
    with source.open('rb') as f:
        off = struct.unpack('<Q', f.read(8))[0]
        tensors = json.loads(f.read(off))
        origin = 8 + off
    with base.open('rb') as f:
        magic, version, n = struct.unpack('<4sII', f.read(12))
        if (magic, version) != (b'DF2P', 1) or n > 1 << 20:
            raise ValueError('Invalid Q4 pack')
        lines = f.read(n).decode('ascii').splitlines()
    cfg = [s for s in lines if s.startswith('cfg ')]
    if 'cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744' not in cfg:
        raise ValueError('Different draft checkpoint')
    scores = defaultdict(lambda: [0., 0])
    entries, matrices = [], {}
    for line in lines:
        if not line.startswith('t '):
            continue
        _, name, kind, r, c, start, size = line.split()
        r, c, start, size = map(int, (r, c, start, size))
        t = tensors[name]
        if np.prod(t['shape']) != r*c or kind not in ('q4_0', 'f32') or start+size+12+n > base.stat().st_size:
            raise ValueError(name)
        entries.append((name, kind, r, c, 12+n+start, size))
        if kind != 'q4_0' or name.endswith('_codebook'):
            continue
        if size*32 != 18*r*c or t['dtype'] != 'BF16' or t['shape'] != [r,c]:
            raise ValueError(name)
        full = np.memmap(source, dtype='<u2', mode='r', offset=origin+t['data_offsets'][0], shape=(r*c//32,32))
        matrices[name] = full
        old = np.memmap(base, dtype='u1', mode='r', offset=12+n+start, shape=(r*c//32,18))
        # Uniformly sample the same blocks of each original tensor and the installed Q4.
        step = max(1, len(old)//4096)
        x = (full[::step].astype('<u4') << 16).view('<f4')
        v = old[::step].copy()
        scale = v[:, :2].copy().view('<f2').astype('f')
        decoded = (np.concatenate([v[:, 2:] & 15, v[:, 2:] >> 4], axis=1).astype('f') - 8) * scale
        _, recons = q8(x)
        error4 = float(np.mean((decoded-x)**2))
        signal = float(np.mean(x*x))
        if not np.isfinite(error4) or error4 > .12 * signal:
            raise ValueError('Pack does not match the original weights: '+name)
        score = scores[group(name)]
        score[0] += (error4 - float(np.mean((recons-x)**2))) * r*c / max(signal, 1e-16)
        score[1] += r*c//2
    if set(tensors) != {e[0] for e in entries} or len(entries) != len(tensors):
        raise ValueError('Incomplete or duplicate tensor directory')
    left = budget << 20
    chosen = []
    for key, (gain, extra) in sorted(scores.items(), key=lambda item: -item[1][0]/item[1][1]):
        if gain > 0 and extra <= left:
            chosen.append(key)
            left -= extra
    if not chosen:
        raise ValueError('No complete group fits')
    result, pos = [], 0
    for name, kind, r,c, start,size in entries:
        pos = (pos+255) & ~255
        if group(name) in chosen:
            kind, size = 'q8_0', r*c//32*34
        result.append(f't {name} {kind} {r} {c} {pos} {size}')
        pos += size
    header = ('\n'.join(cfg+result+['end'])+'\n').encode('ascii')
    header += b' ' * (-(len(header)+12) % 4096)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    try:
        with tmp, base.open('rb') as original:
            tmp.write(struct.pack('<4sII',b'DF2P',1,len(header)) + header)
            for row, (name,kind,r,c,start,size) in zip(result,entries):
                tmp.seek(12+len(header)+int(row.split()[-2]))
                if group(name) in chosen:
                    for i in range(0,len(matrices[name]),32768):
                        x = (matrices[name][i:i+32768].astype('<u4') << 16).view('<f4')
                        tmp.write(q8(x)[0].tobytes())
                else:
                    original.seek(start)
                    buf = original.read(size)
                    if len(buf) != size:
                        raise ValueError('Truncated input')
                    tmp.write(buf)
            if tmp.tell()!=12+len(header)+pos:
                raise ValueError('Output length mismatch')
        os.replace(tmp.name,dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dict(sha256=digest(dest), base=digest(base), source=SOURCE, groups=chosen,
                extra_bytes=dest.stat().st_size-base.stat().st_size)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['source','base','out']:
        parser.add_argument(arg,type=Path)
    parser.add_argument('--extra-mib',type=int,default=32)
    args=parser.parse_args()
    print(json.dumps(build(args.source,args.base,args.out,args.extra_mib),indent=2))
