"""
WIZZA ENGINE v2.3 — INTERACTIVE GREEN-LIME USER LAUNCHER
========================================================
100% Pure Python stdlib launcher called by WIZZA.cmd.
Avoids Windows cmd.exe UTF-8 / goto byte-offset bugs on every locale while rendering
smooth 24-bit TrueColor Green -> Neon Lime UI with live GPU & Smart Auto-Tuner status.
"""
from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

WIZZA_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from wizza_autotune import auto_tune_config, format_autotune_lines, probe_hardware
from wizza_engine import WizzaNvml
from wizza_router import build_auto_config, discover_models

# ---------------------------------------------------------------------------
# TrueColor Green -> Neon Lime Console Helpers
# ---------------------------------------------------------------------------
RST = "\x1b[0m"


def _enable_ansi() -> bool:
    if sys.platform != "win32":
        return True
    try:
        k32 = ctypes.windll.kernel32
        # Disable Windows Console QuickEdit Mode (0x0040) with ENABLE_EXTENDED_FLAGS (0x0080)
        # so clicking inside the CMD window never freezes output or blocks child server requests.
        h_in = k32.GetStdHandle(-10)
        if h_in and h_in != ctypes.c_void_p(-1).value:
            in_mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h_in, ctypes.byref(in_mode)):
                k32.SetConsoleMode(h_in, (in_mode.value & ~0x0040) | 0x0080)
        ok = False
        for std_id in (-11, -12):
            h = k32.GetStdHandle(std_id)
            if not h or h == ctypes.c_void_p(-1).value:
                continue
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                if k32.SetConsoleMode(h, mode.value | 0x0004):
                    ok = True
        return ok
    except Exception:
        return False


def _rgb(r: int, g: int, b: int, bold: bool = False) -> str:
    return f"\x1b[{'1;' if bold else ''}38;2;{r};{g};{b}m"


def _grad(
    text: str,
    stops: tuple[tuple[int, int, int], ...] = ((0, 195, 95), (85, 245, 50), (210, 255, 30)),
    bold: bool = False,
    color: bool = True,
) -> str:
    if not color or not text:
        return text
    n = len(text)
    if n == 1:
        r, g, b = stops[0]
        return f"{_rgb(r, g, b, bold)}{text}{RST}"
    segs = len(stops) - 1
    out: list[str] = []
    denom = float(max(1, n - 1))
    for i, ch in enumerate(text):
        if ch == " ":
            out.append(" ")
            continue
        pos = (i / denom) * segs
        idx = min(segs - 1, int(pos))
        t = pos - idx
        c0, c1 = stops[idx], stops[idx + 1]
        r = int(c0[0] + (c1[0] - c0[0]) * t + 0.5)
        g = int(c0[1] + (c1[1] - c0[1]) * t + 0.5)
        b = int(c0[2] + (c1[2] - c0[2]) * t + 0.5)
        out.append(f"{_rgb(r, g, b, bold)}{ch}")
    out.append(RST)
    return "".join(out)


def _c(text: str, rgb: tuple[int, int, int], bold: bool = False, color: bool = True) -> str:
    if not color:
        return text
    return f"{_rgb(*rgb, bold=bold)}{text}{RST}"


def _port_open(host: str = "127.0.0.1", port: int = 8090) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.35):
            return True
    except OSError:
        return False


def _set_title(title: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except Exception:
            pass


def _clear_screen() -> None:
    if sys.stdout.isatty():
        os.system("cls" if sys.platform == "win32" else "clear")


def _stop_engine(color: bool) -> int:
    ctl = WIZZA_ROOT / "tools" / "wizza_ctl.py"
    if not ctl.is_file():
        print(_c("[wizza] ERROR: tools/wizza_ctl.py not found.", (255, 85, 85), True, color))
        return 1
    rc = subprocess.run([sys.executable, str(ctl), "stop"], cwd=str(WIZZA_ROOT)).returncode
    return rc


def _stop_if_running(label: str, color: bool) -> None:
    if _port_open("127.0.0.1", 8090):
        print(
            f"\n{_grad('[wizza]', bold=True, color=color)} "
            + _c(f"Stopping existing engine on port 8090 before starting {label}...", (255, 215, 60), True, color),
            flush=True,
        )
        _stop_engine(color)
        for _ in range(20):
            if not _port_open("127.0.0.1", 8090):
                break
            time.sleep(0.25)


def _launch_mode(mode: str, color: bool, extra_args: list[str] | None = None, extra_env: dict[str, str] | None = None) -> int:
    cfg_map = {
        "focus": ("FOCUS", WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"),
        "turbo": ("TURBO", WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"),
        "hyper": ("HYPER", WIZZA_ROOT / "config" / "wizza-qwen4-hyper.json"),
        "lossless": ("LOSSLESS", WIZZA_ROOT / "config" / "wizza-qwen4-lossless.json"),
        "flashnext": ("QWEN 3.8 FLASH-NEXT", WIZZA_ROOT / "config" / "wizza-qwen38-flashnext.json"),
        "mistral5": ("MISTRAL 5 NANO", WIZZA_ROOT / "config" / "wizza-mistral5-nano.json"),
        "muse": ("MUSE GLIMMER 1.5 30B", WIZZA_ROOT / "config" / "wizza-muse-glimmer-30b.json"),
    }
    label, cfg_path = cfg_map[mode]
    if not cfg_path.is_file():
        return _launch_auto(mode, color)

    _stop_if_running(label, color)
    _set_title(f"WIZZA ENGINE v2.3 - {label} LIVE CONSOLE (http://127.0.0.1:8090/)")
    env = dict(os.environ)
    env["WIZZA_COLOR"] = "1" if color else "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)

    cmd = [sys.executable, str(WIZZA_ROOT / "server" / "wizza_server.py"), "--config", str(cfg_path)]
    if extra_args:
        cmd.extend(extra_args)
    try:
        rc = subprocess.call(cmd, cwd=str(WIZZA_ROOT), env=env)
    except KeyboardInterrupt:
        rc = 0
    return rc


def _launch_auto(target: str, color: bool, mode: str = "hyper") -> int:
    try:
        cfg, _cp, route_msg = build_auto_config(target, WIZZA_ROOT, mode=mode)
    except Exception as exc:
        print(_c(f"[wizza] ERROR: {exc}", (255, 85, 85), True, color))
        return 1
    label = str(cfg.get("model_name") or target).upper()
    print(f"\n{_grad('[wizza]', bold=True, color=color)} {_c(route_msg, (165, 255, 115), True, color)}", flush=True)
    _stop_if_running(label, color)
    _set_title(f"WIZZA ENGINE v2.3 - {label} (AUTO-ROUTER)")
    env = dict(os.environ)
    env["WIZZA_COLOR"] = "1" if color else "0"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, str(WIZZA_ROOT / "server" / "wizza_server.py"), "--model", str(target), "--mode", mode]
    try:
        return subprocess.call(cmd, cwd=str(WIZZA_ROOT), env=env)
    except KeyboardInterrupt:
        return 0


def _print_discovered_models(color: bool) -> list[Any]:
    models = discover_models(WIZZA_ROOT)
    bar = "─" * 88
    print("\n  " + _grad(bar, bold=True, color=color))
    print("  " + _grad("WIZZA UNIFIED AUTO-ROUTER — INSTALLED MODELS (models/)", bold=True, color=color))
    print("  " + _grad(bar, bold=True, color=color))
    if not models:
        print("  " + _c("No models found in models/. Drop any .gguf file or Wizza pack into models/.", (255, 215, 60), False, color))
    for i, dm in enumerate(models, start=1):
        route_tag = _c("HYPERCORE", (205, 255, 35), True, color) if dm.backend == "hypercore" else _c("UNIVERSAL", (125, 235, 255), True, color)
        feats = " · ".join(dm.features)
        print(
            f"  {_c(f'[{i}]', (185, 255, 85), True, color)} {route_tag}  "
            f"{_c(dm.key, (235, 255, 235), True, color):34s} "
            f"{_c(f'{dm.total_gib:5.1f} GiB', (165, 245, 150), False, color)}  "
            f"{_c(f'arch={dm.arch}', (130, 195, 145), False, color)}  "
            f"{_c(feats, (115, 215, 185), False, color)}"
        )
    print("  " + _c("Tip: Drop any .gguf in models/ or run:  WIZZA.cmd run <path-to-any.gguf>", (120, 185, 130), False, color))
    print("  " + _grad(bar, bold=True, color=color) + "\n")
    return models


def _interactive_auto_load(color: bool) -> int:
    models = _print_discovered_models(color)
    prompt = "  " + _c("Pick model number [1-N] or paste any .gguf path (Enter = back): ", (185, 255, 75), True, color)
    try:
        raw = input(prompt).lstrip("\ufeff").strip()
    except (EOFError, KeyboardInterrupt):
        return 0
    if not raw:
        return 0
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(models):
            return _launch_auto(str(models[idx].root_dir if models[idx].root_dir != (WIZZA_ROOT / "models") else models[idx].primary_gguf), color)
        print(_c("[wizza] Invalid selection.", (255, 85, 85), True, color))
        return 1
    return _launch_auto(raw, color)


def _print_all_presets_check(color: bool) -> None:
    hw = probe_hardware(WIZZA_ROOT)
    bar = "─" * 88
    print("\n  " + _grad(bar, bold=True, color=color))
    print("  " + _grad("WIZZA SMART AUTO-HARDWARE TUNER — DIAGNOSTIC REPORT", bold=True, color=color))
    print("  " + _grad(bar, bold=True, color=color))
    presets = [
        ("focus", WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"),
        ("turbo", WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"),
        ("hyper", WIZZA_ROOT / "config" / "wizza-qwen4-hyper.json"),
        ("lossless", WIZZA_ROOT / "config" / "wizza-qwen4-lossless.json"),
        ("flashnext", WIZZA_ROOT / "config" / "wizza-qwen38-flashnext.json"),
        ("mistral5", WIZZA_ROOT / "config" / "wizza-mistral5-nano.json"),
        ("muse", WIZZA_ROOT / "config" / "wizza-muse-glimmer-30b.json"),
    ]
    for i, (name, cp) in enumerate(presets):
        if not cp.is_file():
            continue
        raw = json.loads(cp.read_text(encoding="utf-8-sig"))
        _t, rep = auto_tune_config(raw, WIZZA_ROOT, cfg_path=cp, hw=hw)
        if i == 0:
            for ln in format_autotune_lines(rep)[:2]:
                print("  " + _c(ln, (115, 245, 130), False, color))
            print("  " + _c("─" * 88, (70, 120, 80), False, color))
        tag = _c(f"[{name.upper():9s}]", (205, 255, 35) if name in ("focus", "turbo", "flashnext") else (85, 245, 140), True, color)
        print(
            f"  {tag} {rep.drafter_label:24s} | KV {rep.kv_mode:4s} ({rep.max_context // 1024:3d}K) | "
            f"Prefill {rep.prefill_chunk:10s} (ring={rep.prefill_ring}) | {rep.gdn_tc_label}"
        )
        for ch in rep.changes:
            print("             " + _c(f"+ {ch}", (160, 235, 140), False, color))
        for w in rep.warnings:
            print("             " + _c(f"! {w}", (255, 215, 60), True, color))
    print("  " + _grad(bar, bold=True, color=color))
    _print_discovered_models(color)


def _print_status(color: bool) -> None:
    online = _port_open("127.0.0.1", 8090)
    tag = _grad("[wizza]", bold=True, color=color)
    if online:
        print(f"{tag} " + _c("ONLINE", (205, 255, 35), True, color) + "  " + _c("http://127.0.0.1:8090/", (115, 255, 165), True, color))
    else:
        print(f"{tag} " + _c("STOPPED (port 8090 free)", (110, 155, 115), False, color))

    hw = probe_hardware(WIZZA_ROOT)
    cp = WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"
    if not cp.is_file():
        cp = WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"
    raw = json.loads(cp.read_text(encoding="utf-8-sig")) if cp.is_file() else {}
    _t, rep = auto_tune_config(raw, WIZZA_ROOT, cfg_path=cp, hw=hw)
    for ln in format_autotune_lines(rep):
        print(ln)


def _render_menu(color: bool) -> None:
    _set_title("WIZZA ENGINE v2.3 - SMART LAUNCHER")
    online = _port_open("127.0.0.1", 8090)
    hw = probe_hardware(WIZZA_ROOT)
    cp = WIZZA_ROOT / "config" / "wizza-qwen4-focus.json"
    if not cp.is_file():
        cp = WIZZA_ROOT / "config" / "wizza-qwen4-turbo.json"
    raw = json.loads(cp.read_text(encoding="utf-8-sig")) if cp.is_file() else {}
    _t, rep = auto_tune_config(raw, WIZZA_ROOT, cfg_path=cp, hw=hw)

    g = hw.device(rep.primary_gpu_index) or hw.primary_gpu
    therm = ""
    nv = WizzaNvml(rep.primary_gpu_index)
    if nv.ok():
        live = nv.read()
        used_g = (live.get("mem_used") or 0) / 1073741824.0
        tot_g = (live.get("mem_total") or 1) / 1073741824.0
        temp = live.get("temp")
        pwr = live.get("power")
        if temp is not None and pwr is not None:
            therm = f"  |  VRAM {used_g:.1f}/{tot_g:.1f} GiB  ·  {int(temp)}°C  {pwr:.0f}W"

    logo = [
        "  ██╗    ██╗██╗███████╗███████╗ █████╗     ███████╗███╗   ██╗ ██████╗ ██╗███╗   ██╗███████╗",
        "  ██║    ██║██║╚══███╔╝╚══███╔╝██╔══██╗    ██╔════╝████╗  ██║██╔════╝ ██║████╗  ██║██╔════╝",
        "  ██║ █╗ ██║██║  ███╔╝   ███╔╝ ███████║    █████╗  ██╔██╗ ██║██║  ███╗██║██╔██╗ ██║█████╗  ",
        "  ██║███╗██║██║ ███╔╝   ███╔╝  ██╔══██║    ██╔══╝  ██║╚██╗██║██║   ██║██║██║╚██╗██║██╔══╝  ",
        "  ╚███╔███╔╝██║███████╗███████╗██║  ██║    ███████╗██║ ╚████║╚██████╔╝██║██║ ╚████║███████╗",
        "   ╚══╝╚══╝ ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝    ╚══════╝╚═╝  ╚═══╝ ╚═════╝ ╚═╝╚═╝  ╚═══╝╚══════╝",
    ]
    bar = "  " + ("═" * 89)
    sub = "  " + ("─" * 89)

    print("")
    print(_grad(bar, bold=True, color=color))
    for i, ln in enumerate(logo):
        # Smooth vertical + horizontal green-to-lime sweep
        t = i / max(1, len(logo) - 1)
        s0 = (int(0 + 55 * t), int(185 + 50 * t), int(95 - 45 * t))
        s1 = (int(70 + 75 * t), int(235 + 20 * t), int(55 - 25 * t))
        s2 = (int(175 + 45 * t), 255, int(35 - 10 * t))
        print(_grad(ln, (s0, s1, s2), bold=True, color=color))
    print(
        "  "
        + _grad("  HYPERCORE v2.3  //  PURE WIZZA  //  AUTO-PACK + SMART AUTO-TUNER  (ZERO-CONFIG PORTABLE)", bold=True, color=color)
    )
    print(_grad(bar, bold=True, color=color))

    status_txt = (
        _c("● ONLINE", (205, 255, 35), True, color) + "  " + _c("http://127.0.0.1:8090/", (115, 255, 165), True, color)
        if online
        else _c("○ STOPPED", (130, 170, 135), True, color) + "  " + _c("(port 8090 ready)", (95, 135, 100), False, color)
    )
    print(f"    {_c('STATUS', (85, 245, 140), True, color)}   {status_txt}")
    if g is not None:
        extra = f" (+{len(rep.multi_gpu_indices)} peer GPU)" if rep.multi_gpu_indices else ""
        print(
            f"    {_c('GPU   ', (85, 245, 140), True, color)}   "
            f"{_c(g.name, (195, 255, 95), True, color)} "
            f"{_c(f'[{g.arch_label}]', (105, 245, 140), False, color)}{extra}"
            f"{_c(therm, (145, 230, 145), False, color)}"
        )
    print(
        f"    {_c('SYSTEM', (85, 245, 140), True, color)}   "
        f"{_c(f'{hw.cpu_brand} ({hw.logical_cores}T)', (210, 245, 215), False, color)}  |  "
        f"{_c(f'RAM {hw.ram_total_gib:.1f} GiB', (145, 245, 135), True, color)}  |  "
        f"{_c(f'CUDA {rep.cuda_source}', (185, 255, 85), False, color)}"
    )
    print(
        f"    {_c('AUTO  ', (205, 255, 35), True, color)}   "
        f"{_c(f'Tier {rep.vram_tier} / {rep.ram_tier}', (215, 255, 65), True, color)}  ·  "
        f"{_c(f'KV {rep.kv_mode} ({rep.max_context // 1024}K)', (115, 245, 145), False, color)}  ·  "
        f"{_c(f'Prefill {rep.prefill_chunk}', (115, 245, 145), False, color)}"
    )
    print(_c(sub, (65, 120, 75), False, color))
    print("")
    print(
        f"    {_c('[1]', (215, 255, 30), True, color)} {_c('START FOCUS', (215, 255, 30), True, color)}      "
        f"{_c('(Recommended · Fastest)', (165, 255, 95), False, color)}  "
        f"{_c('Qwen4 Indexed Q8_0 DFlash2 · Zero Bias · Prefill-Warm · 167-220 tok/s', (120, 195, 130), False, color)}"
    )
    print(
        f"    {_c('[2]', (120, 250, 75), True, color)} {_c('START TURBO', (120, 250, 75), True, color)}      "
        f"{_c('(Hybrid MTP+DFlash2)   ', (125, 230, 120), False, color)}  "
        f"{_c('Qwen4 Hybrid Auto-Lang · Cache-Biased Router + GDN-TC NP=1', (120, 195, 130), False, color)}"
    )
    print(
        f"    {_c('[3]', (75, 235, 145), True, color)} {_c('START LOSSLESS', (75, 235, 145), True, color)}   "
        f"{_c('(100% Bit-Exact GDN)   ', (100, 220, 155), False, color)}  "
        f"{_c('Qwen4 DFlash2 Solo · Zero Approximation (Exact GDN + Exact Router)', (120, 195, 130), False, color)}"
    )
    print(
        f"    {_c('[4]', (215, 255, 95), True, color)} {_c('START FLASH-NEXT', (215, 255, 95), True, color)} "
        f"{_c('(Qwen3.8 IQ2_XS)       ', (175, 245, 120), False, color)}  "
        f"{_c('HyperCore CUDA · PLE-SSD + DFlash2 Q4', (120, 195, 130), False, color)}"
    )
    print(
        f"    {_c('[5]', (160, 245, 255), True, color)} {_c('START MISTRAL 5', (160, 245, 255), True, color)}  "
        f"{_c('(95B-A7B Uncensored)   ', (120, 225, 245), False, color)}  "
        f"{_c('Universal GGUF · IQ2_XXS · In-Graph MoE Cache (~50 tok/s Lossless)', (115, 185, 200), False, color)}"
    )
    print(
        f"    {_c('[6]', (175, 255, 110), True, color)} {_c('START MUSE 1.5 ', (175, 255, 110), True, color)}  "
        f"{_c('(30B Dense Adaptive)   ', (135, 240, 130), False, color)}  "
        f"{_c('SM89 Adaptive 3/15 · Full-GPU BF16 KV + DFlash-2 (~66-87 tok/s)', (115, 195, 135), False, color)}"
    )
    print(
        f"    {_c('[A]', (190, 255, 145), True, color)} {_c('AUTO-LOAD MODEL', (190, 255, 145), True, color)}  "
        f"{_c('(Any GGUF / Auto-Route)', (145, 235, 155), False, color)}  "
        f"{_c('Scan models/ or pass any .gguf -> Auto HyperCore / Universal', (115, 195, 140), False, color)}"
    )
    print("")
    print(
        f"    {_c('[7]', (155, 255, 95), True, color)} {_c('OPEN WEB STUDIO', (210, 255, 215), True, color)}  "
        f"{_c('Open Chat UI & Live Telemetry in browser (http://127.0.0.1:8090/)', (105, 165, 115), False, color)}"
    )
    print(
        f"    {_c('[8]', (125, 245, 125), True, color)} {_c('HARDWARE CHECK', (210, 255, 215), True, color)}   "
        f"{_c('Inspect GPU / RAM / Auto-Tune & all discovered models', (105, 165, 115), False, color)}"
    )
    print(
        f"    {_c('[9]', (255, 215, 60), True, color)} {_c('STOP ENGINE', (255, 215, 60), True, color)}      "
        f"{_c('Stop running Wizza Engine and free GPU VRAM', (105, 165, 115), False, color)}"
    )
    print(
        f"    {_c('[0]', (255, 95, 95), True, color)} {_c('EXIT', (255, 120, 120), True, color)}             "
        f"{_c('Close launcher', (105, 165, 115), False, color)}"
    )
    print("")
    print(_c(sub, (65, 120, 75), False, color))


def _pause() -> None:
    if sys.stdin.isatty():
        try:
            input("  Press Enter to continue...")
        except (EOFError, KeyboardInterrupt):
            pass


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    ansi_ok = _enable_ansi()
    no_color = bool(os.environ.get("NO_COLOR"))
    force_color = os.environ.get("WIZZA_COLOR", "").strip().lower() in ("1", "true", "yes", "on")
    color = (not no_color) and (force_color or (sys.stdout.isatty() and ansi_ok))

    if args:
        cmd = args[0].strip().lower()
        rest = args[1:]
        if cmd in ("focus", "qwen4"):
            return _launch_mode("focus", color, extra_args=rest)
        if cmd in ("turbo", "hyper", "lossless"):
            return _launch_mode(cmd, color, extra_args=rest)
        if cmd in ("flashnext", "flash-next", "qwen38", "sc117"):
            return _launch_mode("flashnext", color, extra_args=rest)
        if cmd in ("mistral5", "mistral", "nemo"):
            return _launch_mode("mistral5", color, extra_args=rest)
        if cmd in ("muse", "glimmer", "muse-glimmer", "muse15"):
            muse_env: dict[str, str] = {}
            if rest and rest[0].strip().lower() in ("adaptive", "fixed", "stock"):
                muse_env["WIZZA_MUSE_MODE"] = rest[0].strip().lower()
                rest = rest[1:]
            return _launch_mode("muse", color, extra_args=rest, extra_env=muse_env)
        if cmd in ("run", "load", "auto") and len(args) >= 2:
            sub_mode = args[2].strip().lower() if len(args) >= 3 and args[2].strip().lower() in ("focus", "hyper", "turbo", "lossless") else "focus"
            return _launch_auto(args[1], color, mode=sub_mode)
        if cmd in ("pack", "autopack") and len(args) >= 2:
            tools_dir = WIZZA_ROOT / "tools"
            if str(tools_dir) not in sys.path:
                sys.path.insert(0, str(tools_dir))
            from wizza_autopack import _cli_main as autopack_cli

            target = Path(args[1])
            if target.is_dir():
                ggufs = [p for p in sorted(target.rglob("*.gguf")) if not p.name.lower().startswith(("mtp-", "dflash-"))]
                if not ggufs:
                    print(_c(f"  [wizza-pack] ERROR: No .gguf found inside {target}", (255, 95, 95), True, color))
                    return 1
                if (any(flag in rest for flag in ("--verify-index", "--upgrade-index", "--repair-index"))
                        and not any(a == "--out" or a.startswith("--out=") for a in rest)
                        and (target / "pack").is_dir()):
                    args = [*args, "--out", str(target / "pack")]
                target = ggufs[0]
            return autopack_cli(["--gguf", str(target), *args[2:]])
        if cmd in ("models", "list", "ls"):
            _print_discovered_models(color)
            return 0
        if cmd == "calibrate":
            return subprocess.call([sys.executable, str(WIZZA_ROOT / "server/wizza_calibration.py"), *rest], cwd=WIZZA_ROOT)
        if cmd in ("check", "autotune", "hw", "info"):
            _print_all_presets_check(color)
            return 0
        if cmd == "status":
            _print_status(color)
            return 0
        if cmd == "stop":
            return _stop_engine(color)
        if cmd in ("studio", "web", "ui"):
            webbrowser.open("http://127.0.0.1:8090/")
            return 0
        if cmd in ("-h", "--help", "help"):
            print("Usage: WIZZA.cmd [focus|turbo|hyper|lossless|flashnext|mistral5|muse [adaptive|fixed|stock]|models|run <path-or-name>|pack <gguf>|check|calibrate [--adaptive]|status|studio|stop]")
            return 0
        # Direct drop-in: `WIZZA.cmd path\to\model.gguf`
        if Path(args[0]).exists():
            return _launch_auto(args[0], color)

    while True:
        _clear_screen()
        _render_menu(color)
        prompt = "  " + _c("Select option [1-9, A, 0] (Enter = 1 FOCUS): ", (185, 255, 75), True, color)
        try:
            pick = input(prompt).lstrip("\ufeff").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("")
            return 0

        if pick in ("", "1", "focus", "qwen4"):
            rc = _launch_mode("focus", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("2", "turbo"):
            rc = _launch_mode("turbo", color)
            if rc != 0:
                _pause()
            return rc
        if pick == "hyper":
            rc = _launch_mode("hyper", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("3", "lossless"):
            rc = _launch_mode("lossless", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("4", "flashnext", "flash-next", "qwen38"):
            rc = _launch_mode("flashnext", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("5", "mistral5", "mistral", "nemo"):
            rc = _launch_mode("mistral5", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("6", "muse", "glimmer", "muse-glimmer", "muse15"):
            rc = _launch_mode("muse", color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("a", "auto", "load", "run", "models"):
            rc = _interactive_auto_load(color)
            if rc != 0:
                _pause()
            return rc
        if pick in ("7", "studio", "web"):
            webbrowser.open("http://127.0.0.1:8090/")
            continue
        if pick in ("8", "check"):
            _print_all_presets_check(color)
            _pause()
            continue
        if pick in ("9", "stop"):
            print("")
            _stop_engine(color)
            _pause()
            continue
        if pick in ("0", "q", "quit", "exit"):
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
