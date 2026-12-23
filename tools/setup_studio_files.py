"""Restore optional Studio assets on this Windows installation. Never downloads an LLM."""
from pathlib import Path
import hashlib
import argparse
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
vision = root / "cache" / "vision"
docs = root / "cache" / "studio-docs"
projector = vision / "mmproj-Qwen4-35B-A3B-F16.gguf"
digest = "2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855"
repo = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
revision = "e2b8f44da7572a0aab765d53989773b6e73eac43"


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            sha.update(block)
    return sha.hexdigest()


def run(*args):
    subprocess.run(args, check=True)


def install():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents-only", action="store_true")
    documents_only = parser.parse_args().documents_only
    # Keep the reader modules local, including for WIZZA.cmd with user site disabled.
    packages = {"pypdfium2": "pypdfium2==5.16.0", "defusedxml": "defusedxml==0.7.1"}
    if not documents_only:
        packages["PIL"] = "Pillow>=12.0,<13"
    missing = [dep for name, dep in packages.items() if not (docs / name / "__init__.py").is_file()]
    if missing:
        run(sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--target", docs,
            "--upgrade", "--no-compile", *missing)
    print("PDF and Office text readers ready.")
    if documents_only:
        return
    encoder = "strata-vision.exe" if sys.platform == "win32" else "strata-vision"
    if not any((loc / encoder).is_file() for loc in (root / "bin", vision)):
        sys.exit("Missing CPU vision encoder. Extract the Windows x64 .7z from the GitHub release.")
    vision.mkdir(exist_ok=True, parents=True)
    if not projector.exists():
        part = projector.with_suffix(".gguf.part")
        print("Fetching AtomicChat's F16 Qwen4 projector (899 MB).", flush=True)
        if not part.exists() or checksum(part) != digest:
            run("curl.exe" if sys.platform == "win32" else "curl", "-fsSL", "--retry", "3", "-C", "-", "-o", part,
                f"https://huggingface.co/{repo}/resolve/{revision}/{projector.name}")
        if checksum(part) != digest:
            sys.exit("Projector verification failed. Move the .gguf.part file aside and retry.")
        part.rename(projector)
    elif checksum(projector) != digest:
        sys.exit(f"Unexpected checksum, leaving {projector} untouched.")
    print("Studio attachments ready. Restart Wizza if you restored missing assets.")


if __name__ == "__main__":
    install()
