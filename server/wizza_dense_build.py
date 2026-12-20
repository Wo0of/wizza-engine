"""Optional offline native build for a missing Muse SM. Never fetch code at startup."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


def build_env():
    """Locate MSVC without requiring the launcher to inherit a developer shell."""
    env = os.environ.copy()
    if sys.platform != "win32" or shutil.which("cl"):
        return env
    locator = Path(env.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not locator.is_file():
        return None
    try:
        install = subprocess.check_output([str(locator), "-latest", "-products", "*", "-property",
            "installationPath", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"],
            text=True, timeout=10).strip()
        if not install:
            return None
        vcvars = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
        if not vcvars.is_file():
            return None
        output = subprocess.check_output([env["COMSPEC"], "/d", "/u", "/c",
            "call vcvars64.bat >nul && set"], cwd=vcvars.parent, timeout=45, encoding="utf-16-le")
        for line in output.splitlines():
            k, sep, value = line.partition("=")
            if k and sep:
                env[k.upper()] = value
        return env if shutil.which("cl", path=env["PATH"]) else None
    except (OSError, subprocess.SubprocessError, UnicodeError, KeyError):
        return None


def try_local_build(root: Path, gpu, report, notify=print):
    source = root / "cache" / "dense-source.tar.gz"
    script = root / "native-muse" / "build_dense.py"
    dest = root / "bin" / f"muse-auto-v2-sm{gpu.cc}"
    if (not source.is_file() or not script.is_file() or dest.exists()
            or os.getenv("WIZZA_DENSE_BUILD", "auto") == "0"):
        return False
    if not all(shutil.which(tool) for tool in ("nvcc", "cmake", "ninja", "git", "tar", "nvidia-smi")):
        report.warnings.append("Offline Dense build needs CUDA Toolkit, CMake, Ninja, Git and tar.")
        return False
    env = build_env()
    if env is None:
        report.warnings.append("Open WIZZA.cmd in a VS x64 developer shell to build a new CUDA worker.")
        return False
    if shutil.disk_usage(source.parent).free < 6 * (1 << 30):
        report.warnings.append("Insufficient scratch space for a local Dense build.")
        return False
    # One process compiles at a time. The builder validates the source SHA,
    # compiler target, graph outputs and dispatches before the folder is published.
    lock = source.parent / f"muse-sm{gpu.cc}.lock"
    log = lock.with_suffix(".log")
    try:
        lock.mkdir()
    except OSError:
        return False
    try:
        notify(f"Building and checking Dense v2 for SM{gpu.cc}. First start may take several minutes. {log}")
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp, log.open("wb") as out:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu.index)
            subprocess.run([sys.executable, "-B", str(script), str(Path(tmp) / "build"),
                            "--archive", str(source), "--sm", str(gpu.cc), "--device", str(gpu.index),
                            "--install"], cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        return True
    except (OSError, subprocess.SubprocessError):
        report.warnings.append(f"Dense CUDA build failed. See {log}")
        return False
    finally:
        lock.rmdir()
