"""Stage a separate, complete Windows CUDA 12 worker for Universal Dense AutoPack."""
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile


def install(source: Path, root: Path):
    dest = root / "bin/universal-cuda12"
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    required = ["llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll",
                "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "ggml-cpu-x64.dll",
                "mtmd.dll", "libomp.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"]
    names = set(required)
    for pat in ("ggml-cpu-*.dll", "LICENSE*", "COPYING*"):
        names.update(p.name for p in source.glob(pat) if p.is_file())
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / dest.name
        stage.mkdir()
        hashes = {}
        for name in sorted(names):
            target = stage / name
            shutil.copyfile(source / name, target)
            h = hashlib.sha256()
            with target.open("rb") as f:
                for b in iter(lambda: f.read(4 << 20), b""):
                    h.update(b)
            hashes[name] = h.hexdigest()
        version = subprocess.check_output([str(stage / "llama-server.exe"), "--version"],
                                          stderr=subprocess.STDOUT, text=True, timeout=30)
        if "59b716523" not in version:
            raise ValueError("Expected the matching b12973 Windows x64 CUDA 12 worker")
        (stage / "worker.json").write_text(json.dumps(dict(build=12973, sha256=hashes), indent=2))
        stage.rename(dest)
        print(dest, version)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    install(ap.parse_args().source.resolve(), Path(__file__).resolve().parents[1])
