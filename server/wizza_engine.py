"""
WIZZA ENGINE v2.0 — NATIVE PROCESS BRIDGE, NVML TELEMETRY & LOG PARSER
======================================================================
100% pure Wizza implementation using Python stdlib + ctypes (nvml.dll / kernel32.dll).
Zero dependency on external control packages.
"""
from __future__ import annotations

import collections
import ctypes
import os
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Zero-dependency Windows System & NVIDIA NVML Telemetry
# ---------------------------------------------------------------------------
class WizzaWinSys:
    """Lightweight Windows CPU & RAM telemetry via kernel32.dll."""

    class _MEMSTAT(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

    def __init__(self) -> None:
        self._prev_idle = 0
        self._prev_total = 0
        self._last_cpu = 0.0
        self._lock = threading.Lock()

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cpu_pct": self._last_cpu, "ram_used_gib": 0.0, "ram_total_gib": 64.0, "ram_pct": 0.0}
        if sys.platform != "win32":
            return out
        try:
            k32 = ctypes.windll.kernel32
            ms = self._MEMSTAT()
            ms.dwLength = ctypes.sizeof(self._MEMSTAT)
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                tot = ms.ullTotalPhys / (1024**3)
                used = (ms.ullTotalPhys - ms.ullAvailPhys) / (1024**3)
                out["ram_total_gib"] = round(tot, 2)
                out["ram_used_gib"] = round(used, 2)
                out["ram_pct"] = round(100.0 * used / max(tot, 0.001), 1)
            idle, kern, user = self._FILETIME(), self._FILETIME(), self._FILETIME()
            if k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                ti = (idle.dwHighDateTime << 32) | idle.dwLowDateTime
                tt = ((kern.dwHighDateTime << 32) | kern.dwLowDateTime) + ((user.dwHighDateTime << 32) | user.dwLowDateTime)
                with self._lock:
                    if self._prev_total > 0:
                        di, dt = ti - self._prev_idle, tt - self._prev_total
                        if dt > 0:
                            self._last_cpu = round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)
                    self._prev_idle, self._prev_total = ti, tt
                    out["cpu_pct"] = self._last_cpu
        except Exception:
            pass
        return out


class WizzaNvml:
    """Zero-dependency NVIDIA NVML telemetry reader via ctypes (nvml.dll)."""

    class _MemInfo(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class _Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    def __init__(self, gpu_index: int = 0) -> None:
        self._lib: Any = None
        self._handle: Any = None
        self._name: str = "NVIDIA GPU"
        self._arch: str = "NVIDIA CUDA"
        self._ok = False
        try:
            candidates = [
                r"C:\Windows\System32\nvml.dll",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
                "nvml.dll",
            ]
            for path in candidates:
                if path == "nvml.dll" or os.path.isfile(path):
                    try:
                        self._lib = ctypes.CDLL(path)
                        break
                    except OSError:
                        continue
            if self._lib is None:
                return
            if self._lib.nvmlInit_v2() != 0:
                return
            h = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(gpu_index), ctypes.byref(h)) != 0:
                return
            self._handle = h
            buf = ctypes.create_string_buffer(128)
            if self._lib.nvmlDeviceGetName(self._handle, buf, ctypes.c_uint(128)) == 0:
                self._name = buf.value.decode("utf-8", errors="replace")
            try:
                maj = ctypes.c_int()
                mn = ctypes.c_int()
                if self._lib.nvmlDeviceGetCudaComputeCapability(self._handle, ctypes.byref(maj), ctypes.byref(mn)) == 0:
                    cc = maj.value * 10 + mn.value
                    fam = {
                        75: "Turing",
                        80: "Ampere",
                        86: "Ampere",
                        87: "Ampere Orin",
                        89: "Ada Lovelace",
                        90: "Hopper",
                        100: "Blackwell",
                        120: "Blackwell",
                        121: "Blackwell GB10",
                    }.get(cc, "NVIDIA CUDA")
                    self._arch = f"{fam} (sm_{cc})"
            except Exception:
                pass
            self._ok = True
        except Exception:
            self._ok = False

    def ok(self) -> bool:
        return self._ok

    def name(self) -> str:
        return self._name

    def arch_label(self) -> str:
        return self._arch

    def read(self) -> dict[str, Any]:
        if not self._ok or not self._lib or not self._handle:
            return {}
        out: dict[str, Any] = {}
        try:
            mem = self._MemInfo()
            if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
                out["mem_used"] = int(mem.used)
                out["mem_total"] = int(mem.total)
                out["mem_free"] = int(mem.free)
            util = self._Util()
            if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0:
                out["util"] = int(util.gpu)
            temp = ctypes.c_uint()
            if self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(temp)) == 0:
                out["temp"] = int(temp.value)
            pwr = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr)) == 0:
                out["power"] = pwr.value / 1000.0
            plim = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPowerManagementLimit(self._handle, ctypes.byref(plim)) == 0:
                out["power_limit"] = plim.value / 1000.0
            gen = ctypes.c_uint()
            if self._lib.nvmlDeviceGetCurrPcieLinkGeneration(self._handle, ctypes.byref(gen)) == 0:
                out["pcie_gen"] = int(gen.value)
            max_gen = ctypes.c_uint()
            if self._lib.nvmlDeviceGetMaxPcieLinkGeneration(self._handle, ctypes.byref(max_gen)) == 0:
                out["pcie_gen_max"] = int(max_gen.value)
            width = ctypes.c_uint()
            if self._lib.nvmlDeviceGetCurrPcieLinkWidth(self._handle, ctypes.byref(width)) == 0:
                out["pcie_width"] = int(width.value)
            tx = ctypes.c_uint()
            rx = ctypes.c_uint()
            if self._lib.nvmlDeviceGetPcieThroughput(self._handle, ctypes.c_uint(0), ctypes.byref(tx)) == 0:
                out["pcie_tx_mb"] = tx.value / 1024.0
            if self._lib.nvmlDeviceGetPcieThroughput(self._handle, ctypes.c_uint(1), ctypes.byref(rx)) == 0:
                out["pcie_rx_mb"] = rx.value / 1024.0
        except Exception:
            pass
        return out


# ---------------------------------------------------------------------------
# Incremental Engine Log Telemetry Parser
# ---------------------------------------------------------------------------
class WizzaLogParser:
    """Incrementally parses wizza-engine.exe stderr log for Studio X-Ray telemetry."""

    RE_SERVE = re.compile(
        r"wizza serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms \(([\d.]+) tok/s\), "
        r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)"
    )
    RE_HIT = re.compile(
        r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)"
        r"(?:; (\d+) more read by the GPU over PCIe.*? \(([\d.]+)% of all (\d+) routed\))?"
    )
    RE_SUFFIX = re.compile(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")
    RE_CACHE = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
    RE_KV_INIT = re.compile(r"elastic K/V: (\d+) of (\d+) cells in VRAM \(([\d.]+) of ([\d.]+) GiB\)")
    RE_KV_GROW = re.compile(r"K/V grown to (\d+) cells \(([\d.]+) GiB\).*?\((\d+) of (\d+) slots hold experts\)")
    RE_KV_TRIM = re.compile(r"K/V trimmed to (\d+) cells")
    RE_PCIE = re.compile(r"PCIe probe: ([\d.]+) GB/s host->device")
    RE_MTP = re.compile(r"wizza mtp: draft layer loaded \(([^)]+)\), (\d+) MiB of VRAM")
    RE_MTP_Q4 = re.compile(r"draft head over (\d+) tokens as Q4_0 \(([\d.]+) MiB read per step, was ([\d.]+)\)")
    RE_PROMPT_KERN = re.compile(r"wizza: prompt kernels: (.+)")
    RE_PARK = re.compile(r"conversation cache: parked (\d+) tokens in ([\d.]+) ms; parked=(\d+) bytes=(\d+)")
    RE_RESTORE = re.compile(r"conversation cache: restored (\d+) tokens.*? in ([\d.]+) ms")
    RE_WARM = re.compile(r"window warm-up: ms per width ([^,]+), total (\d+) ms")
    RE_VRAM_FREE = re.compile(r"(\d+) MiB of VRAM free with everything loaded")
    RE_LP = re.compile(r"chunked large pages \((\d+) of (\d+) MiB, ([\d.]+)% on 2097152 B pages\)")
    RE_GRAPH_CAP = re.compile(r"captured the (\d+)-token window.*? in ([\d.]+) ms")

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._offset = 0
        self._lock = threading.Lock()
        self.live_mirror = False
        self._recent_logs: collections.deque[str] = collections.deque(maxlen=64)
        self._decode_samples: collections.deque[float] = collections.deque(maxlen=40)
        self._prefill_samples: collections.deque[float] = collections.deque(maxlen=40)
        self.state: dict[str, Any] = self._fresh_state()

    @staticmethod
    def _fresh_state() -> dict[str, Any]:
        return {
            "expert_slots_total": 10240,
            "expert_slots_active": 0,
            "expert_cache_gib": 0.0,
            "expert_hit_rate_pct": 0.0,
            "expert_pcie_share_pct": 0.0,
            "expert_cpu_share_pct": 0.0,
            "kv_cells_active": 16384,
            "kv_cells_max": 262144,
            "kv_gib": 0.21,
            "kv_max_gib": 2.84,
            "pcie_bw_gbs": 26.9,
            "mtp_format": "native IQ4_NL/IQ4_NL",
            "mtp_vram_mib": 562,
            "mtp_draft_vocab": 72058,
            "mtp_head_mib": 79.2,
            "prompt_kernels_line": "40/40 fused CUDA Q4_K + Q5_K kernels",
            "large_pages_pct": 0.0,
            "vram_free_loaded_mib": 0,
            "warmup_ms": 0,
            "warmup_widths": "",
            "requests_total": 0,
            "last_prompt_tokens": 0,
            "last_reused_tokens": 0,
            "last_prefill_tok_s": 0.0,
            "last_decode_tok_s": 0.0,
            "last_decode_tokens": 0,
            "last_draft_accepted": 0,
            "last_draft_offered": 0,
            "last_draft_accept_pct": 0.0,
            "suffix_windows": 0,
            "suffix_accepted": 0,
            "suffix_offered": 0,
            "conv_parked_count": 0,
            "conv_parked_mib": 0.0,
            "conv_last_restore_ms": 0.0,
            "median_decode_tok_s": 0.0,
            "peak_decode_tok_s": 0.0,
            "peak_prefill_tok_s": 0.0,
            "recent_requests": [],
            "recent_logs": [],
        }

    def poll(self, *, compact: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.log_path.is_file():
                try:
                    sz = self.log_path.stat().st_size
                    if sz < self._offset:
                        self._offset = 0
                    if sz > self._offset:
                        with self.log_path.open("rb") as fh:
                            fh.seek(self._offset)
                            chunk = fh.read()
                            self._offset = fh.tell()
                        for raw in chunk.decode("utf-8", errors="replace").splitlines():
                            self._ingest(raw)
                except OSError:
                    pass
            snap = dict(self.state)
            if not compact:
                snap["recent_logs"] = list(self._recent_logs)
                snap["recent_requests"] = list(self.state["recent_requests"][-12:])
            else:
                snap["recent_logs"] = []
                snap["recent_requests"] = list(self.state["recent_requests"][-6:])
            return snap

    @staticmethod
    def _clean_log_line(line: str) -> str:
        return re.sub(
            r"^wizza(?: ([\w -]+))?: ",
            lambda m: "Wizza · " + (m.group(1) or "Native").capitalize() + "  ",
            line,
        )

    def _ingest(self, line: str) -> None:
        s = self.state
        stripped = line.strip()
        if not stripped:
            return
        if "[wizza] " in line and "engine started:" in line:
            self._recent_logs.clear()
            self._decode_samples.clear()
            self._prefill_samples.clear()
            self.state = self._fresh_state()
            s = self.state
            self._recent_logs.append("Wizza HyperCore v2.0 native engine booted")
            return

        if any(k in stripped for k in ("wizza ", "wizza:", "wizza-", "decode expert cache", "expert cache ", "elastic K/V", "DFlash2", "large pages")):
            self._recent_logs.append(self._clean_log_line(stripped))

        m = self.RE_SERVE.search(stripped)
        if m:
            prompt_tot, reused, read_n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            pf_ms, pf_tps = float(m.group(4)), float(m.group(5))
            gen_n, dec_ms, dec_tps = int(m.group(6)), float(m.group(7)), float(m.group(8))
            acc, off = int(m.group(9)), int(m.group(10))
            s["requests_total"] += 1
            s["last_prompt_tokens"] = prompt_tot
            s["last_reused_tokens"] = reused
            s["last_prefill_tok_s"] = round(pf_tps, 1)
            s["last_decode_tok_s"] = round(dec_tps, 1)
            s["last_decode_tokens"] = gen_n
            s["last_draft_accepted"] = acc
            s["last_draft_offered"] = off
            s["last_draft_accept_pct"] = round(100.0 * acc / off, 1) if off > 0 else 0.0
            if gen_n >= 8 and dec_tps > 1.0:
                self._decode_samples.append(dec_tps)
                s["median_decode_tok_s"] = round(statistics.median(self._decode_samples), 2)
                s["peak_decode_tok_s"] = round(max(self._decode_samples), 2)
            if read_n >= 8 and pf_tps > 1.0:
                self._prefill_samples.append(pf_tps)
                s["peak_prefill_tok_s"] = round(max(self._prefill_samples), 1)
            s["recent_requests"].append({
                "ts": time.strftime("%H:%M:%S"),
                "prompt": prompt_tot,
                "reused": reused,
                "prefill_ms": round(pf_ms, 1),
                "prefill_tok_s": round(pf_tps, 1),
                "generated": gen_n,
                "decode_ms": round(dec_ms, 1),
                "decode_tok_s": round(dec_tps, 1),
                "draft_pct": s["last_draft_accept_pct"],
            })
            if len(s["recent_requests"]) > 24:
                s["recent_requests"] = s["recent_requests"][-24:]
            return

        m = self.RE_HIT.search(stripped)
        if m:
            hit_pct = float(m.group(1))
            pcie_pct = float(m.group(5)) if m.group(5) is not None else 0.0
            s["expert_hit_rate_pct"] = hit_pct
            s["expert_pcie_share_pct"] = pcie_pct
            s["expert_cpu_share_pct"] = round(max(0.0, 100.0 - hit_pct - pcie_pct), 1)
            return

        m = self.RE_SUFFIX.search(stripped)
        if m:
            s["suffix_windows"], s["suffix_accepted"], s["suffix_offered"] = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return

        m = self.RE_CACHE.search(stripped)
        if m:
            s["expert_slots_active"] = int(m.group(1))
            s["expert_cache_gib"] = float(m.group(2))
            return

        m = self.RE_KV_INIT.search(stripped)
        if m:
            s["kv_cells_active"], s["kv_cells_max"] = int(m.group(1)), int(m.group(2))
            s["kv_gib"], s["kv_max_gib"] = float(m.group(3)), float(m.group(4))
            return

        m = self.RE_KV_GROW.search(stripped)
        if m:
            s["kv_cells_active"], s["kv_gib"], s["expert_slots_active"] = int(m.group(1)), float(m.group(2)), int(m.group(3))
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  KV      grown to {int(m.group(1)):,} cells ({m.group(2)} GiB)  |  "
                    f"{m.group(3)}/{m.group(4)} expert slots active",
                    flush=True,
                )
            return

        m = self.RE_KV_TRIM.search(stripped)
        if m:
            s["kv_cells_active"] = int(m.group(1))
            if self.live_mirror:
                print(f"[wizza] {time.strftime('%H:%M:%S')}  KV      trimmed to {int(m.group(1)):,} cells", flush=True)
            return

        m = self.RE_PCIE.search(stripped)
        if m:
            s["pcie_bw_gbs"] = float(m.group(1))
            return

        m = self.RE_MTP.search(stripped)
        if m:
            s["mtp_format"], s["mtp_vram_mib"] = m.group(1), int(m.group(2))
            return

        m = self.RE_MTP_Q4.search(stripped)
        if m:
            s["mtp_draft_vocab"], s["mtp_head_mib"] = int(m.group(1)), float(m.group(2))
            return

        m = self.RE_PROMPT_KERN.search(stripped)
        if m:
            s["prompt_kernels_line"] = m.group(1).strip()
            return

        m = self.RE_LP.search(stripped)
        if m:
            s["large_pages_pct"] = float(m.group(3))
            return

        m = self.RE_PARK.search(stripped)
        if m:
            s["conv_parked_count"] = int(m.group(3))
            s["conv_parked_mib"] = round(int(m.group(4)) / 1048576.0, 1)
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  CACHE   conversation parked: {m.group(1)} tok in {m.group(2)} ms "
                    f"({s['conv_parked_mib']:.1f} MiB total, {m.group(3)} parked)",
                    flush=True,
                )
            return

        m = self.RE_RESTORE.search(stripped)
        if m:
            s["conv_last_restore_ms"] = float(m.group(2))
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  CACHE   conversation restored: {m.group(1)} tok in {m.group(2)} ms",
                    flush=True,
                )
            return

        m = self.RE_GRAPH_CAP.search(stripped)
        if m:
            if self.live_mirror:
                print(
                    f"[wizza] {time.strftime('%H:%M:%S')}  GRAPH   captured {m.group(1)}-token CUDA verify graph in {m.group(2)} ms",
                    flush=True,
                )
            return

        m = self.RE_WARM.search(stripped)
        if m:
            s["warmup_widths"], s["warmup_ms"] = m.group(1).strip(), int(m.group(2))
            return

        m = self.RE_VRAM_FREE.search(stripped)
        if m:
            s["vram_free_loaded_mib"] = int(m.group(1))


# ---------------------------------------------------------------------------
# Native wizza-engine.exe --serve Subprocess Bridge
# ---------------------------------------------------------------------------
class EngineError(RuntimeError):
    pass


class WizzaEngineBridge:
    """Manages the resident wizza-engine.exe --serve process over stdin/stdout pipe."""

    _PATH_FLAGS = {
        "--pack",
        "--native",
        "--native-dense-gguf",
        "--ple-gguf",
        "--expert-profile",
        "--mtp",
        "--mtp-draft-vocab",
        "--draft-model",
        "--conversation-spill-dir",
    }

    @staticmethod
    def _resolve_path(val: str, root: Path) -> str:
        p = Path(val)
        return str(p if p.is_absolute() else (root / p).resolve())

    def __init__(self, cfg: dict[str, Any], log_path: Path) -> None:
        self.cfg = cfg
        root = Path(__file__).resolve().parents[1]
        self.exe = self._resolve_path(str(cfg["exe"]), root)
        raw_args = list(cfg.get("args") or [])
        resolved_args: list[str] = []
        i = 0
        while i < len(raw_args):
            tok = str(raw_args[i])
            resolved_args.append(tok)
            if tok in self._PATH_FLAGS and i + 1 < len(raw_args):
                resolved_args.append(self._resolve_path(str(raw_args[i + 1]), root))
                i += 2
                continue
            i += 1
        self.args = resolved_args
        raw_cwd = str(cfg.get("cwd") or ".")
        self.cwd = self._resolve_path(raw_cwd, root)
        self.log_path = log_path
        self.max_context = self._parse_max_ctx(self.args)
        self.env_cfg: dict[str, str] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        self.lib_dirs: list[str] = list(cfg.get("lib_dirs") or [])
        self.auto_lang_drafter = self.env_cfg.get("WIZZA_DRAFT_AUTO_LANG") == "1"

        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._pump_thr: threading.Thread | None = None
        self._req_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self.loaded = False
        self.closing = False
        self.gen_id = 0
        self.info: dict[str, str] = {}
        self.last_done: dict[str, Any] = {}
        self._queued = 0
        self._requests_hist: collections.deque[dict[str, Any]] = collections.deque(maxlen=24)
        self._live: dict[str, Any] = {
            "state": "loading",
            "queued": 0,
            "prompt_tokens": 0,
            "prompt_read": 0,
            "prompt_total": 0,
            "reused": 0,
            "generated": 0,
            "elapsed_s": 0.0,
            "max_tokens": 0,
            "tok_s": None,
            "prefill_tok_s_mean": None,
            "phase": None,
        }

    @staticmethod
    def _parse_max_ctx(args: list[str]) -> int:
        for flag in ("--max-context", "--max-ctx", "--context"):
            if flag in args:
                idx = args.index(flag)
                if idx + 1 < len(args):
                    try:
                        return int(args[idx + 1])
                    except ValueError:
                        pass
        return 262144

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.env_cfg)
        dirs = [d for d in self.lib_dirs if os.path.isdir(d)]
        if dirs:
            env["PATH"] = os.pathsep.join(dirs + ([env["PATH"]] if env.get("PATH") else []))
        return env

    def _narrate_startup(self, start_offset: int, done_ev: threading.Event) -> None:
        t0 = time.monotonic()
        last_say = t0
        said: set[str] = set()
        pos = start_offset

        def say(key: str, msg: str) -> None:
            nonlocal last_say
            if key not in said:
                said.add(key)
                last_say = time.monotonic()
                print(msg, flush=True)

        def _scan_once() -> None:
            nonlocal pos
            if not self.log_path.is_file():
                return
            with self.log_path.open("rb") as fh:
                fh.seek(pos)
                chunk = fh.read()
            if b"\n" not in chunk:
                return
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", errors="replace").splitlines():
                s = line.strip()
                if "native projection matrices" in s:
                    say("dense", f"[wizza] boot 2/6  dense weights ready: {s.split('generate:', 1)[-1].strip()}")
                elif "wizza mtp: draft layer loaded" in s:
                    detail = s.split("loaded ", 1)[1].strip()
                    say("mtp", f"[wizza] boot 2/6  HyperMTP draft layer ready: {detail}")
                elif "PLE on" in s:
                    say("ple", "[wizza] boot 2/6  Q5_1 PLE mmap attached + loading 17.8 GiB expert arena ...")
                elif "chunked large pages" in s:
                    info = s.split("expert arena:", 1)[-1].strip()
                    say("lp", f"[wizza] boot 3/6  2MB Large Pages active: {info}")
                elif " loaded " in s and "GiB at" in s:
                    detail = s.split(" loaded ", 1)[1].strip()
                    say("loaded", f"[wizza] boot 3/6  experts loaded: {detail} ({time.monotonic() - t0:.1f} s)")
                elif "expert cache " in s and " slots, " in s and "auto" not in s:
                    detail = s.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[wizza] boot 4/6  GPU MoE cache filled: {detail} (R4 GPU hit path ON)")
                elif "elastic K/V:" in s:
                    detail = s.split("elastic K/V:", 1)[1].split(";")[0].strip()
                    say("kv", f"[wizza] boot 5/6  Elastic INT8 K/V ready: {detail}")
                elif "DFlash2 drafter on" in s:
                    say("df2", "[wizza] boot 6/6  DFlash2 Q4 drafter + CUDA graphs captured (window <= 8)")
                elif "WIZZA_VERIFY_DEVICE_HITS=1" in s:
                    say("dh", "[wizza] boot 6/6  DeviceHits ON (--pcie-frac 0, zero PCIe flag spins)")
                elif "MiB of VRAM free with everything loaded" in s:
                    detail = s.split("serve:", 1)[-1].strip()
                    say("vram", f"[wizza] boot 6/6  {detail} (boot {time.monotonic() - t0:.1f} s)")

        say("weights", "[wizza] boot 1/6  reading trunk dense & Q8_0 weights into VRAM ...")
        while not done_ev.wait(0.20):
            try:
                _scan_once()
            except OSError:
                pass
            if time.monotonic() - last_say > 10.0:
                last_say = time.monotonic()
                print(f"[wizza] still initializing ({time.monotonic() - t0:.0f} s) ...", flush=True)
        try:
            _scan_once()
        except OSError:
            pass

    def _stdout_pump(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                self._lines.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def start(self, ready_timeout_s: float = 300.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        start_offset = self.log_path.stat().st_size if self.log_path.is_file() else 0
        self._log_fh = self.log_path.open("a", encoding="utf-8", errors="replace", buffering=1)
        cmd = [self.exe, "--serve", *self.args]
        self._log_fh.write(f"[wizza] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {' '.join(cmd)}\n")
        self._log_fh.flush()

        print(f"[wizza-hypercore] Launching native HyperCore v2.0 ({len(self.args)} precision args)", flush=True)
        self._lines = queue.Queue()
        creation = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.cwd,
            env=self._build_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_fh,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation,
        )
        self._pump_thr = threading.Thread(target=self._stdout_pump, args=(self.proc,), name="wizza-pump", daemon=True)
        self._pump_thr.start()

        done_ev = threading.Event()
        narr = threading.Thread(target=self._narrate_startup, args=(start_offset, done_ev), name="wizza-narr", daemon=True)
        narr.start()

        deadline = time.monotonic() + ready_timeout_s
        try:
            while time.monotonic() < deadline:
                try:
                    line = self._lines.get(timeout=0.5)
                except queue.Empty:
                    if self.proc.poll() is not None:
                        raise EngineError(f"wizza-engine.exe exited during boot (code {self.proc.returncode})")
                    continue
                if line is None:
                    raise EngineError(f"wizza-engine.exe closed stdout during boot (code {self.proc.poll()})")
                if line.startswith("INFO "):
                    for part in line[5:].split():
                        if "=" in part:
                            k, v = part.split("=", 1)
                            self.info[k] = v
                elif line.startswith("READY"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        self.max_context = int(parts[1])
                    self.loaded = True
                    self.gen_id += 1
                    with self._state_lock:
                        self._live["state"] = "idle"
                    return
                elif line.startswith("ERR "):
                    raise EngineError(f"Engine boot error: {line[4:]}")
            raise TimeoutError(f"wizza-engine.exe did not emit READY within {ready_timeout_s:.0f}s")
        finally:
            done_ev.set()
            narr.join(timeout=1.5)

    def stop(self) -> None:
        self.closing = True
        self.loaded = False
        p = self.proc
        self.proc = None
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            try:
                p.wait(timeout=5.0)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=3.0)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def _send_line(self, text: str) -> None:
        p = self.proc
        if p is None or p.stdin is None or p.poll() is not None:
            raise EngineError("wizza-engine.exe is not running")
        with self._write_lock:
            p.stdin.write(text + "\n")
            p.stdin.flush()

    @staticmethod
    def _format_sampling_keys(sampling: dict[str, Any]) -> str:
        keys: list[str] = []
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
            keys.append(f"temperature={float(t)!r}")
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) < 1.0:
            keys.append(f"top_p={float(tp)!r}")
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            keys.append(f"top_k={tk if 1 <= tk <= 64 else 64}")
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0:
            keys.append(f"min_p={float(mp)!r}")
        pen_on = False
        for src_k, wire_k, neutral in (
            ("repetition_penalty", "penalty_repeat", 1.0),
            ("frequency_penalty", "penalty_freq", 0.0),
            ("presence_penalty", "penalty_present", 0.0),
        ):
            v = sampling.get(src_k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != neutral:
                keys.append(f"{wire_k}={float(v)!r}")
                pen_on = True
        if pen_on:
            pln = sampling.get("penalty_last_n")
            keys.append(f"penalty_last_n={pln if isinstance(pln, int) and pln > 0 else 64}")
        seed = sampling.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
            keys.append(f"seed={seed}")
        draft = sampling.get("draft")
        if draft in ("mtp", "dflash2"):
            keys.append(f"draft={draft}")
        lb = sampling.get("logit_bias")
        if isinstance(lb, dict) and lb:
            pairs = []
            for k, v in lb.items():
                try:
                    pairs.append(f"{int(k)}:{float(v):.4f}")
                except (ValueError, TypeError):
                    pass
            if pairs:
                keys.append("logit_bias=" + ",".join(pairs))
        return (" " + " ".join(keys)) if keys else ""

    def choose_drafter(self, prompt_tail_text: str) -> str | None:
        if not self.auto_lang_drafter:
            return None
        thai_n = sum(1 for ch in prompt_tail_text if "\u0e00" <= ch <= "\u0e7f")
        return "mtp" if thai_n >= 4 else "dflash2"

    def model_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            view = dict(self._live)
            view["queued"] = self._queued
            view["gen"] = self.gen_id
            view["requests"] = list(self._requests_hist)[:6]
            view["sampled_at"] = time.time()
            return view

    def note_reasoning_recovery(self) -> None:
        with self._state_lock:
            if self._requests_hist:
                self._requests_hist[0]["reasoning_recoveries"] = (
                    int(self._requests_hist[0].get("reasoning_recoveries") or 0) + 1
                )

    def generate(
        self,
        prompt_ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        cancel_ev: threading.Event | None = None,
        *,
        prompt_tail_text: str = "",
    ) -> Iterator[int]:
        """Stream generated token IDs from wizza-engine.exe (FIFO serialized)."""
        if not self.loaded or self.proc is None or self.proc.poll() is not None:
            raise EngineError("Engine is not ready")

        with self._state_lock:
            self._queued += 1
        try:
            with self._req_lock:
                with self._state_lock:
                    self._queued = max(0, self._queued - 1)
                if cancel_ev is not None and cancel_ev.is_set():
                    return

                samp = dict(sampling or {})
                chosen_draft = samp.get("draft")
                if not chosen_draft:
                    auto_d = self.choose_drafter(prompt_tail_text)
                    if auto_d:
                        samp["draft"] = auto_d
                        chosen_draft = auto_d

                max_new = max(1, min(int(max_new), max(1, self.max_context - len(prompt_ids) - 8)))
                keys_str = self._format_sampling_keys(samp)
                ids_csv = ",".join(str(int(t)) for t in prompt_ids)
                req_line = f"GEN {max_new}{keys_str} {ids_csv}"

                temp_val = float(samp.get("temperature") or 0.0)
                samp_parts = [f"temp={temp_val:g}" + (" (greedy)" if temp_val <= 0.0 else "")]
                if temp_val > 0.0:
                    if samp.get("top_p") is not None:
                        samp_parts.append(f"top_p={float(samp['top_p']):g}")
                    if samp.get("top_k") is not None:
                        samp_parts.append(f"top_k={int(samp['top_k'])}")
                    if float(samp.get("presence_penalty") or 0.0) != 0.0:
                        samp_parts.append(f"pen={float(samp['presence_penalty']):g}")
                draft_lbl = "MTP (Thai)" if chosen_draft == "mtp" else ("DFlash2 Q4" if chosen_draft == "dflash2" else "Auto")
                ts_now = time.strftime("%H:%M:%S")
                print(
                    f"[wizza] {ts_now}  REQ     prompt={len(prompt_ids)} tok  max_new={max_new}  "
                    f"{' '.join(samp_parts)}  drafter={draft_lbl}",
                    flush=True,
                )

                t_start = time.perf_counter()
                t_first: float | None = None
                gen_cnt = 0
                reused = 0
                pp_read = 0
                pp_tps: float | None = None
                finish = "stop"
                stop_sent = False

                with self._state_lock:
                    self._live.update(
                        state="reading",
                        prompt_tokens=len(prompt_ids),
                        prompt_read=0,
                        prompt_total=len(prompt_ids),
                        reused=0,
                        generated=0,
                        elapsed_s=0.0,
                        max_tokens=max_new,
                        tok_s=None,
                        prefill_tok_s_mean=None,
                        phase="answering",
                    )

                def _parse_done(raw_line: str) -> dict[str, Any]:
                    nonlocal finish, reused
                    parts = raw_line.split()
                    # DONE produced prompt_n prompt_ms decode_ms finish acc off reused [hits look ram_r file_r file_mb read_n ...]
                    info: dict[str, Any] = {"raw": raw_line}
                    if len(parts) >= 9:
                        try:
                            info.update(
                                produced=int(parts[1]),
                                prompt_tokens=int(parts[2]),
                                prompt_ms=float(parts[3]),
                                decode_ms=float(parts[4]),
                                finish=parts[5],
                                draft_accepted=int(parts[6]),
                                draft_offered=int(parts[7]),
                                reused=int(parts[8]),
                            )
                            finish = parts[5]
                            reused = int(parts[8])
                            if len(parts) >= 11:
                                info["hits"] = int(parts[9])
                                info["lookups"] = int(parts[10])
                            if len(parts) >= 15:
                                info["read_n"] = int(parts[14])
                        except ValueError:
                            pass
                    return info

                self.last_done = {}
                done_seen = False
                had_err = False
                self._send_line(req_line)
                try:
                    while True:
                        if cancel_ev is not None and cancel_ev.is_set() and not stop_sent:
                            try:
                                self._send_line("STOP")
                            except Exception:
                                pass
                            stop_sent = True

                        try:
                            line = self._lines.get(timeout=0.25)
                        except queue.Empty:
                            if self.proc is None or self.proc.poll() is not None:
                                raise EngineError("wizza-engine.exe terminated unexpectedly")
                            continue

                        if line is None:
                            raise EngineError("wizza-engine.exe closed stdout mid-request")

                        if line.startswith("T "):
                            tid = int(line[2:].strip())
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            gen_cnt += 1
                            dt = now - t_first
                            cur_tps = round((gen_cnt - 1) / dt, 2) if gen_cnt > 1 and dt > 0.001 else None
                            with self._state_lock:
                                self._live.update(
                                    state="generating",
                                    generated=gen_cnt,
                                    elapsed_s=round(now - t_start, 2),
                                    tok_s=cur_tps,
                                )
                            if not stop_sent:
                                yield tid
                            continue

                        if line.startswith("RESUME "):
                            try:
                                reused = int(line[7:].strip())
                                with self._state_lock:
                                    self._live["reused"] = reused
                            except ValueError:
                                pass
                            continue

                        if line.startswith("PP "):
                            parts = line.split()
                            if len(parts) >= 5:
                                try:
                                    pp_read = int(parts[1])
                                    pp_tot = int(parts[2])
                                    pp_tps = float(parts[4])
                                    with self._state_lock:
                                        self._live.update(
                                            state="reading",
                                            prompt_read=pp_read,
                                            prompt_total=pp_tot,
                                            prefill_tok_s_mean=pp_tps,
                                        )
                                    if pp_tot >= 512:
                                        pct = 100.0 * pp_read / max(1, pp_tot)
                                        print(
                                            f"[wizza] {time.strftime('%H:%M:%S')}  PREFILL  "
                                            f"{pp_read}/{pp_tot} tok ({pct:.0f}%)  {pp_tps:.1f} tok/s",
                                            flush=True,
                                        )
                                except ValueError:
                                    pass
                            continue

                        if line.startswith("DONE "):
                            self.last_done = _parse_done(line)
                            done_seen = True
                            break

                        if line.startswith("ERR "):
                            done_seen = True
                            had_err = True
                            raise EngineError(line[4:])
                finally:
                    # If caller broke out early (e.g. EOS / stop sequence / client disconnect), drain until DONE
                    if not done_seen and self.proc is not None and self.proc.poll() is None:
                        if not stop_sent:
                            try:
                                self._send_line("STOP")
                            except Exception:
                                pass
                        drain_end = time.monotonic() + 10.0
                        while time.monotonic() < drain_end:
                            try:
                                l = self._lines.get(timeout=0.2)
                            except queue.Empty:
                                if self.proc is None or self.proc.poll() is not None:
                                    break
                                continue
                            if l is None:
                                break
                            if l.startswith("DONE "):
                                self.last_done = _parse_done(l)
                                done_seen = True
                                break
                            if l.startswith("ERR "):
                                had_err = True
                                break

                    total_s = round(time.perf_counter() - t_start, 2)
                    p_ms = float(self.last_done.get("prompt_ms") or 0.0)
                    d_ms = float(self.last_done.get("decode_ms") or 0.0)
                    prod_n = int(self.last_done.get("produced") or gen_cnt)
                    d_tps = round(prod_n / (d_ms / 1000.0), 2) if prod_n > 0 and d_ms > 0 else 0.0
                    if not had_err and (done_seen or gen_cnt > 0):
                        read_n = int(self.last_done.get("read_n") or max(0, len(prompt_ids) - reused))
                        pf_tps = round(read_n / (p_ms / 1000.0), 1) if read_n > 0 and p_ms > 0 else 0.0
                        ttft_ms = round((t_first - t_start) * 1000.0, 1) if t_first is not None else round(p_ms, 1)
                        acc = int(self.last_done.get("draft_accepted") or 0)
                        off = int(self.last_done.get("draft_offered") or 0)
                        acc_str = f"  draft={acc}/{off} ({100.0 * acc / off:.0f}%)" if off > 0 else ""
                        hits = int(self.last_done.get("hits") or 0)
                        look = int(self.last_done.get("lookups") or 0)
                        hit_str = f"  cache={100.0 * hits / look:.1f}% hit" if look > 0 else ""
                        reuse_str = f"  reused={reused}" if reused > 0 else ""
                        pf_str = f"  prefill={pf_tps:.1f} tok/s" if pf_tps > 0 else ""
                        print(
                            f"[wizza] {time.strftime('%H:%M:%S')}  DONE    gen={prod_n} tok  "
                            f"decode={d_tps:.1f} tok/s{pf_str}  TTFT={ttft_ms:.0f} ms{reuse_str}{acc_str}{hit_str}  "
                            f"({finish})",
                            flush=True,
                        )
                    rec = {
                        "time": time.strftime("%H:%M:%S"),
                        "gen": self.gen_id,
                        "finish": finish,
                        "prompt_total": len(prompt_ids),
                        "prompt_tokens": len(prompt_ids),
                        "reused": reused,
                        "prompt_read": max(0, len(prompt_ids) - reused),
                        "prompt_ms": round(p_ms, 1),
                        "output_tokens": gen_cnt,
                        "first_engine_token_s": round((t_first - t_start), 3) if t_first else total_s,
                        "decode_tok_s": d_tps,
                        "duration_s": total_s,
                        "reasoning_recoveries": 0,
                    }
                    with self._state_lock:
                        self._requests_hist.appendleft(rec)
                        self._live.update(state="idle", phase=None, tok_s=None)
        finally:
            pass
