"""Gate native activation on an exact before/after test on the local device."""
from pathlib import Path
import os
import subprocess
import hashlib
import tempfile
import re
import sys

HERE = Path(__file__).resolve().parent


def validate(exe: Path, library: Path, reference: Path | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        results = []
        for enabled in (False, True):
            folder = library if enabled or reference is None else reference
            env = dict(os.environ, WIZZA_DENSE_PACK=str(int(enabled)),
                       WIZZA_DENSE_V2=str(int(enabled)), WIZZA_DENSE_TRACE="1")
            for key in ("PATH", "LD_LIBRARY_PATH"):
                env[key] = os.pathsep.join([str(folder), str(HERE.parents[1] / "bin"), env.get(key, "")])
            out = Path(tmp) / "values.bin"
            proc = subprocess.run([str(exe.resolve()), str(out)], env=env, check=True, cwd=tmp,
                                  capture_output=True, text=True, timeout=300)
            rows = [line.split() for line in proc.stdout.splitlines() if re.fullmatch(
                r"\S+ \d+ [01] [01] [0-9.]+", line)]
            if len(rows) != 220 or any(int(r[3]) != int(enabled) for r in rows):
                raise RuntimeError("Missing native pack cases")
            if out.stat().st_size != 10768384*4:
                raise RuntimeError("Incomplete numerical test")
            results.append(hashlib.sha256(out.read_bytes()).hexdigest())
        if results[0] != results[1]:
            raise RuntimeError("Native Dense changed graph outputs")
        paths = {"MMVQ": set(), "MMQ": set()}
        for case in proc.stderr.split("case ")[1:]:
            for path in paths:
                if "wizza-packed " + path + " " in case:
                    paths[path].add(case.split()[0])
        if any(len(v) != 22 for v in paths.values()):
            raise RuntimeError("Expected 22 real device dispatches per family")
        return dict(graph_cases=len(rows), floats=10768384, sha256=results[1], types=sorted(paths["MMQ"]))


def qualify(work: Path):
    build = work / "build"
    src = HERE / "universal_graph.cpp"
    include = work / "src/ggml/include"
    libs = build / "ggml/src"
    if sys.platform == "win32":
        exe = work / "universal_graph.exe"
        command = ["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/MD", "/I"+str(include), str(src),
                   str(libs/"ggml-base.lib"), str(libs/"ggml-cuda/ggml-cuda.lib")]
    else:
        exe = work / "universal_graph"
        command = ["c++", "-std=c++17", "-O2", "-I"+str(include), str(src), "-o", str(exe),
                   "-L"+str(build/"bin"), "-lggml-cuda", "-lggml-base"]
    subprocess.run(command, cwd=work, check=True)
    return validate(exe, build/"bin")
