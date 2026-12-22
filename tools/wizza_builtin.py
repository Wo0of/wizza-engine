"""Versioned offline Qwen4 drafter. Never extract paths supplied by an archive."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import zipfile

BUNDLE = Path("bin/qwen4-dflash2-v1.zip")
FILES = {
    "dflash2/dflash2-q4.pack": (222655488, "d6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629"),
    "dflash2/config.json": (2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    "draft_vocab.bin": (288232, "2305995bfeec7d756fd9df97d49b1c63582e9b7451edfd0a8606fde1e8d0ff3a"),
    "expert-profile.bin": (81944, "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c"),
}


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def matches(path, spec):
    return path.is_file() and path.stat().st_size == spec[0] and digest(path) == spec[1]


def build(root, source, *, bundle=BUNDLE, files=None, label="Qwen4"):
    files = FILES if files is None else files
    # Run once when assembling the runtime, before removing any model folders.
    target = root / bundle
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp) / target.name
        times = {}
        with zipfile.ZipFile(work, "w", compression=zipfile.ZIP_STORED) as z:
            for name, spec in files.items():
                src = source / name
                if not matches(src, spec):
                    raise ValueError(f"Missing or incompatible {label} v1 asset: {src}")
                times[name] = src.stat().st_mtime_ns
                z.write(src, name)
            z.writestr("timestamps.json", json.dumps(times))
        with zipfile.ZipFile(work) as z:
            if z.testzip():
                raise ValueError("DFlash2 runtime verification failed")
        work.replace(target)
    return target


def restore(root, dest, records, *, bundle=BUNDLE, files=None, label="Qwen4"):
    """Repair missing stock assets, validating the whole staged set before publishing it."""
    files = FILES if files is None else files
    archive = root / bundle
    if not archive.is_file():
        return False
    repair = []
    for name, spec in files.items():
        p = dest / name
        row = records.get(name)
        if p.is_file():
            stat = p.stat()
            if (isinstance(row, dict) and row.get("sha256") == spec[1]
                    and stat.st_size == spec[0] and stat.st_mtime_ns == row.get("mtime_ns")):
                continue
            if matches(p, spec):
                continue
        repair.append(name)
    if not repair:
        return False
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp)
        with zipfile.ZipFile(archive) as z:
            if z.getinfo("timestamps.json").file_size > 4096:
                raise ValueError("Invalid DFlash2 bundle metadata")
            times = json.loads(z.read("timestamps.json"))
            if not isinstance(times, dict):
                raise ValueError("Missing asset timestamps")
            for name in repair:
                p = stage / name
                p.parent.mkdir(parents=True, exist_ok=True)
                info = z.getinfo(name)
                if info.file_size != files[name][0] or info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError("Incompatible built-in DFlash2 asset: " + name)
                with z.open(info) as src, p.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)
                if not matches(p, files[name]):
                    raise ValueError("Failed SHA-256 for " + name)
                # Keep the CPU calibration fingerprint stable after rebuilding the cache.
                stamp = times.get(name)
                if type(stamp) is int and 0 < stamp < 2**63:
                    os.utime(p, ns=(stamp, stamp))
        for name in repair:
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"Invalid {label} cache path")
            if target.exists():
                # Keep any previous user files outside the disposable cache.
                if matches(target, files[name]):
                    continue
                folder = root / "backups" / (label.lower().replace(" ", "") + "-sidecars")
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=folder, suffix="-"+target.name, delete=False) as prev:
                    with target.open("rb") as src:
                        shutil.copyfileobj(src, prev)
                print(f"[wizza] Preserved previous helper at {prev.name}", flush=True)
            (stage / name).replace(target)
    print(f"[wizza] Built-in {label} DFlash2 restored offline ({len(repair)} files, SHA-256 verified)", flush=True)
    return True


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(build(root, root / "models/_shared/qwen4-35b-a3b"))
