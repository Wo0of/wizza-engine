"""
WIZZA ENGINE v2.0 — SMART AUTO-HARDWARE TUNER
=============================================
Zero-dependency hardware profiler & adaptive resource allocator (stdlib + ctypes).

Automatically inspects the host machine's NVIDIA GPU(s), compute capability (sm_75..sm_120),
VRAM capacity, PCIe link, system RAM, CPU topology, and available CUDA runtime DLLs before
booting `wizza-engine.exe`, then adapts engine flags and environment knobs so any PC gets
maximum speed and zero-OOM stability out of the box — with zero manual config editing.
"""
from __future__ import annotations

import copy
import ctypes
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Hardware Profile Data Structures
# ---------------------------------------------------------------------------
ARCH_FAMILIES: dict[int, str] = {
    70: "Volta",
    75: "Turing",
    80: "Ampere",
    86: "Ampere",
    87: "Ampere Orin",
    89: "Ada Lovelace",
    90: "Hopper",
    100: "Blackwell",
    120: "Blackwell",
    121: "Blackwell GB10",
}

SM_PERF_KEYS: tuple[str, ...] = (
    "WIZZA_SM70_PERF",
    "WIZZA_SM75_PERF",
    "WIZZA_SM80_PERF",
    "WIZZA_SM86_PERF",
    "WIZZA_SM89_PERF",
    "WIZZA_SM90_PERF",
    "WIZZA_SM120_PERF",
    "WIZZA_SM121_PERF",
)

REQUIRED_CUDA_DLLS: tuple[str, ...] = (
    "cudart64_12.dll",
    "cublas64_12.dll",
    "cublasLt64_12.dll",
)


@dataclass
class GpuDeviceInfo:
    index: int
    name: str
    cc_major: int
    cc_minor: int
    vram_total_mib: int
    vram_free_mib: int
    pcie_gen: int = 4
    pcie_width: int = 16

    @property
    def cc(self) -> int:
        return self.cc_major * 10 + self.cc_minor

    @property
    def vram_total_gib(self) -> float:
        return self.vram_total_mib / 1024.0

    @property
    def vram_free_gib(self) -> float:
        return self.vram_free_mib / 1024.0

    @property
    def arch_family(self) -> str:
        return ARCH_FAMILIES.get(self.cc, "NVIDIA CUDA")

    @property
    def arch_label(self) -> str:
        return f"{self.arch_family} (sm_{self.cc})" if self.cc > 0 else "NVIDIA CUDA"


@dataclass
class HardwareProfile:
    gpus: list[GpuDeviceInfo] = field(default_factory=list)
    ram_total_gib: float = 32.0
    ram_avail_gib: float = 16.0
    cpu_brand: str = "x86_64 CPU"
    logical_cores: int = 8
    is_hybrid_intel: bool = False
    cuda_lib_dirs: list[str] = field(default_factory=list)
    cuda_source: str = "system"

    @property
    def primary_gpu(self) -> GpuDeviceInfo | None:
        return self.gpus[0] if self.gpus else None


@dataclass
class AutoTuneReport:
    enabled: bool
    preset_kind: str
    vram_tier: str
    ram_tier: str
    arch_tier: str
    primary_gpu_index: int
    multi_gpu_indices: list[int]
    cuda_source: str
    kv_mode: str
    max_context: int
    prefill_chunk: str
    prefill_ring: str
    drafter_label: str
    gdn_tc_label: str
    ple_io: str
    conv_cache_mib: int
    changes: list[str]
    warnings: list[str]
    hardware: HardwareProfile

    def to_dict(self) -> dict[str, Any]:
        g = self.hardware.gpus[self.primary_gpu_index] if (
            0 <= self.primary_gpu_index < len(self.hardware.gpus)
        ) else self.hardware.primary_gpu
        return {
            "enabled": self.enabled,
            "preset": self.preset_kind,
            "vram_tier": self.vram_tier,
            "ram_tier": self.ram_tier,
            "arch_tier": self.arch_tier,
            "primary_gpu_index": self.primary_gpu_index,
            "multi_gpu_indices": list(self.multi_gpu_indices),
            "gpu_count": len(self.hardware.gpus),
            "gpu_name": g.name if g else "Unknown",
            "gpu_arch": g.arch_label if g else "Unknown",
            "vram_total_gib": round(g.vram_total_gib, 1) if g else 0.0,
            "ram_total_gib": round(self.hardware.ram_total_gib, 1),
            "ram_avail_gib": round(self.hardware.ram_avail_gib, 1),
            "cpu_brand": self.hardware.cpu_brand,
            "logical_cores": self.hardware.logical_cores,
            "is_hybrid_intel": self.hardware.is_hybrid_intel,
            "cuda_source": self.cuda_source,
            "plan": {
                "kv": self.kv_mode,
                "max_context": self.max_context,
                "prefill": self.prefill_chunk,
                "prefill_ring": self.prefill_ring,
                "drafter": self.drafter_label,
                "gdn_tc": self.gdn_tc_label,
                "ple_io": self.ple_io,
                "conversation_cache_mib": self.conv_cache_mib,
            },
            "changes": list(self.changes),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Zero-Dependency Hardware Detection (NVML + Kernel32 + Registry + CUDA)
# ---------------------------------------------------------------------------
class _MemInfo(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _WinMemStat(ctypes.Structure):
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


def _probe_nvidia_gpus() -> list[GpuDeviceInfo]:
    gpus: list[GpuDeviceInfo] = []
    lib = None
    candidates = [
        r"C:\Windows\System32\nvml.dll",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        "nvml.dll",
        "libnvidia-ml.so.1",
    ]
    for path in candidates:
        if path in ("nvml.dll", "libnvidia-ml.so.1") or os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
    if lib is None:
        return gpus

    try:
        if lib.nvmlInit_v2() != 0:
            return gpus
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return gpus
        for idx in range(int(count.value)):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(h)) != 0:
                continue
            buf = ctypes.create_string_buffer(128)
            name = f"NVIDIA GPU #{idx}"
            if lib.nvmlDeviceGetName(h, buf, ctypes.c_uint(128)) == 0:
                name = buf.value.decode("utf-8", errors="replace").strip()
            maj, mn = ctypes.c_int(0), ctypes.c_int(0)
            try:
                lib.nvmlDeviceGetCudaComputeCapability(h, ctypes.byref(maj), ctypes.byref(mn))
            except Exception:
                pass
            mem = _MemInfo()
            v_tot, v_free = 0, 0
            if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
                v_tot = int(mem.total // 1048576)
                v_free = int(mem.free // 1048576)
            gen, width = ctypes.c_uint(4), ctypes.c_uint(16)
            try:
                if lib.nvmlDeviceGetMaxPcieLinkGeneration(h, ctypes.byref(gen)) != 0:
                    gen.value = 4
                if lib.nvmlDeviceGetMaxPcieLinkWidth(h, ctypes.byref(width)) != 0:
                    width.value = 16
            except Exception:
                pass
            gpus.append(
                GpuDeviceInfo(
                    index=idx,
                    name=name,
                    cc_major=int(maj.value),
                    cc_minor=int(mn.value),
                    vram_total_mib=v_tot,
                    vram_free_mib=v_free,
                    pcie_gen=int(gen.value),
                    pcie_width=int(width.value),
                )
            )
    except Exception:
        pass
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass
    return gpus


def _probe_ram() -> tuple[float, float]:
    if sys.platform == "win32":
        try:
            ms = _WinMemStat()
            ms.dwLength = ctypes.sizeof(_WinMemStat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return (
                    round(ms.ullTotalPhys / (1024**3), 2),
                    round(ms.ullAvailPhys / (1024**3), 2),
                )
        except Exception:
            pass
    else:
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2:
                        info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal", 0) / (1024**2)
            avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024**2)
            if tot > 0:
                return round(tot, 2), round(avail, 2)
        except Exception:
            pass
    return 32.0, 16.0


def _probe_cpu() -> tuple[str, int, bool]:
    logical = os.cpu_count() or 8
    brand = "x86_64 CPU"
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                brand = re.sub(r"\s+", " ", str(val)).strip()
        except Exception:
            pass
    # Detect Intel hybrid P-core + E-core CPUs (12th/13th/14th Gen Core & Core Ultra)
    is_hybrid = False
    if "intel" in brand.lower():
        if re.search(r"core\(tm\)\s+ultra|i[3579]-1[234]\d{2,3}", brand, re.I):
            is_hybrid = True
    return brand, logical, is_hybrid


def _has_cuda_dlls(directory: Path) -> bool:
    return directory.is_dir() and all((directory / dll).is_file() for dll in REQUIRED_CUDA_DLLS)


def discover_cuda_lib_dirs(wizza_root: Path, configured_dirs: list[str] | None = None) -> tuple[list[str], str]:
    """Locate CUDA 12 runtime DLLs: bundled bin/ first, then configured dirs, then auto-scan."""
    found: list[str] = []
    source = "system-path"

    def _add(p: Path, label: str) -> None:
        nonlocal source
        sp = str(p.resolve())
        if sp not in found and p.is_dir():
            if not found and _has_cuda_dlls(p):
                source = label
            found.append(sp)

    # 1. Bundled directly inside wizza-engine/bin (100% portable, zero CUDA Toolkit required!)
    bin_dir = wizza_root / "bin"
    if _has_cuda_dlls(bin_dir):
        _add(bin_dir, "bin\\ (bundled)")

    # 2. Configured lib_dirs that exist on this host
    for raw in configured_dirs or []:
        p = Path(raw)
        if not p.is_absolute():
            p = (wizza_root / p).resolve()
        if _has_cuda_dlls(p):
            _add(p, f"CUDA ({p.parent.name})" if p.name.lower() == "bin" else str(p.name))

    # 3. Environment CUDA_PATH / CUDA_PATH_V12_*
    env_candidates: list[tuple[str, Path]] = []
    for k, v in os.environ.items():
        if k == "CUDA_PATH" or k.startswith("CUDA_PATH_V12"):
            bp = Path(v) / "bin"
            if _has_cuda_dlls(bp):
                env_candidates.append((k, bp))
    for k, bp in sorted(env_candidates, reverse=True):
        _add(bp, f"env {k}")

    # 4. Standard NVIDIA CUDA Toolkit installation directory on Windows (newest v12.x first)
    toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if toolkit_root.is_dir():
        vers: list[tuple[tuple[int, ...], Path]] = []
        for sub in toolkit_root.iterdir():
            m = re.match(r"^v(12)\.(\d+)$", sub.name, re.I)
            if m and _has_cuda_dlls(sub / "bin"):
                vers.append(((int(m.group(1)), int(m.group(2))), sub / "bin"))
        for _ver, bp in sorted(vers, reverse=True):
            _add(bp, f"CUDA {bp.parent.name}")

    # 5. Keep any remaining existing configured dirs even if partial
    for raw in configured_dirs or []:
        p = Path(raw)
        if not p.is_absolute():
            p = (wizza_root / p).resolve()
        if p.is_dir() and str(p) not in found:
            found.append(str(p))

    return found, source


def probe_hardware(wizza_root: Path, configured_lib_dirs: list[str] | None = None) -> HardwareProfile:
    gpus = _probe_nvidia_gpus()
    ram_tot, ram_avail = _probe_ram()
    cpu_brand, logical, is_hybrid = _probe_cpu()
    cuda_dirs, cuda_src = discover_cuda_lib_dirs(wizza_root, configured_lib_dirs)
    return HardwareProfile(
        gpus=gpus,
        ram_total_gib=ram_tot,
        ram_avail_gib=ram_avail,
        cpu_brand=cpu_brand,
        logical_cores=logical,
        is_hybrid_intel=is_hybrid,
        cuda_lib_dirs=cuda_dirs,
        cuda_source=cuda_src,
    )


# ---------------------------------------------------------------------------
# CLI Arg List Helpers
# ---------------------------------------------------------------------------
_VALUE_FLAGS: set[str] = {
    "--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io",
    "--expert-profile", "--expert-cache", "--mtp", "--mtp-q4", "--mtp-draft-vocab",
    "--spec-min-p", "--lookup-chain", "--lookup-max-t", "--prefill", "--kv",
    "--kv-resident", "--max-context", "--vram-reserve-mib", "--conversation-cache-mib",
    "--conversation-cache-min-free-mib", "--draft", "--draft-model", "--draft-tap",
    "--draft-fallback", "--spec", "--draft-cap", "--draft-conf", "--draft-mtp-spec",
    "--draft-mtp-min-p", "--lookup-sizes", "--pcie-frac", "--gpu", "--ram-keep-gib",
    "--pool-affinity", "--expert-cache-device1", "--expert-cache-device2",
    "--expert-cache-device3",
}


def _get_arg(args: list[str], flag: str, default: str | None = None) -> str | None:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            return str(args[idx + 1])
    return default


def _set_arg(args: list[str], flag: str, value: str | None) -> None:
    """Set `--flag value` (value=str), toggle boolean `--flag` (value=''), or remove (value=None)."""
    out: list[str] = []
    i = 0
    found = False
    while i < len(args):
        if args[i] == flag:
            found = True
            has_val = flag in _VALUE_FLAGS and i + 1 < len(args) and not str(args[i + 1]).startswith("--")
            if value is not None:
                out.append(flag)
                if value != "":
                    out.append(str(value))
            i += 2 if has_val else 1
            continue
        out.append(args[i])
        i += 1
    if not found and value is not None:
        out.append(flag)
        if value != "":
            out.append(str(value))
    args[:] = out


def _infer_preset_kind(cfg: dict[str, Any], cfg_path: Path | None) -> str:
    stem = (cfg_path.stem.lower() if cfg_path else "")
    if "lossless" in stem:
        return "lossless"
    if "turbo" in stem:
        return "turbo"
    if "hyper" in stem:
        return "hyper"
    env = cfg.get("env") or {}
    args = [str(a) for a in (cfg.get("args") or [])]
    if _get_arg(args, "--draft") == "dflash2" and "WIZZA_ROUTE_PRIOR" not in env:
        return "lossless"
    try:
        rp = float(env.get("WIZZA_ROUTE_PRIOR", 0))
        if rp >= 2.0:
            return "turbo"
    except (TypeError, ValueError):
        pass
    return "hyper"


def _pick_primary_gpu(gpus: list[GpuDeviceInfo], preferred_idx: int | None) -> tuple[GpuDeviceInfo | None, list[int]]:
    """Select the strongest supported NVIDIA GPU (cc >= 75) and list usable peer GPUs."""
    if not gpus:
        return None, []
    supported = [g for g in gpus if g.cc >= 75]
    pool = supported if supported else gpus
    # Sort by highest VRAM, then highest compute capability, then lowest index
    ranked = sorted(pool, key=lambda g: (g.vram_total_mib, g.cc, -g.index), reverse=True)
    primary = ranked[0]
    if preferred_idx is not None:
        for g in pool:
            if g.index == preferred_idx and g.vram_total_mib >= primary.vram_total_mib - 512:
                primary = g
                break
    peers = [g.index for g in ranked if g.index != primary.index and g.cc >= 75 and g.vram_total_mib >= 5500][:3]
    return primary, peers


# ---------------------------------------------------------------------------
# Adaptive Resource Allocation Engine
# ---------------------------------------------------------------------------
def auto_tune_config(
    raw_cfg: dict[str, Any],
    wizza_root: Path,
    cfg_path: Path | None = None,
    hw: HardwareProfile | None = None,
) -> tuple[dict[str, Any], AutoTuneReport]:
    """
    Return a deep-copied, hardware-adapted config plus a human/API-readable AutoTuneReport.

    Disable auto-tuning via `cfg["auto_tune"] = false` or environment `WIZZA_AUTOTUNE=0`.
    """
    cfg = copy.deepcopy(raw_cfg)
    preset = _infer_preset_kind(cfg, cfg_path)
    env_flag = os.environ.get("WIZZA_AUTOTUNE", "").strip().lower()
    enabled = (cfg.get("auto_tune", True) is not False) and (env_flag not in ("0", "false", "off", "no"))

    if hw is None:
        hw = probe_hardware(wizza_root, list(cfg.get("lib_dirs") or []))

    # Always refresh portable CUDA lib_dirs even if auto_tune is disabled
    if hw.cuda_lib_dirs:
        cfg["lib_dirs"] = list(hw.cuda_lib_dirs)

    args = [str(a) for a in (cfg.get("args") or [])]
    env: dict[str, str] = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    changes: list[str] = []
    warnings: list[str] = []

    if not enabled or not hw.gpus:
        if enabled and not hw.gpus:
            warnings.append("NVML unavailable — keeping static config defaults")
        rep = AutoTuneReport(
            enabled=enabled and bool(hw.gpus),
            preset_kind=preset,
            vram_tier="manual",
            ram_tier="manual",
            arch_tier="manual",
            primary_gpu_index=int(cfg.get("gpu") or 0),
            multi_gpu_indices=[],
            cuda_source=hw.cuda_source,
            kv_mode=_get_arg(args, "--kv", "int8") or "int8",
            max_context=int(_get_arg(args, "--max-context", "262144") or 262144),
            prefill_chunk=_get_arg(args, "--prefill", "auto:16384") or "auto:16384",
            prefill_ring=env.get("WIZZA_PREFILL_RING", "auto"),
            drafter_label="Hybrid MTP+DFlash2" if env.get("WIZZA_DRAFT_AUTO_LANG") == "1" else "DFlash2 Q4",
            gdn_tc_label=f"NP={env.get('WIZZA_GDN_TC_NP', '3')}" if env.get("WIZZA_GDN_TC") == "1" else "off",
            ple_io=_get_arg(args, "--ple-io", "mmap") or "mmap",
            conv_cache_mib=int(_get_arg(args, "--conversation-cache-mib", "6144") or 6144),
            changes=changes,
            warnings=warnings,
            hardware=hw,
        )
        return cfg, rep

    # 1. Pick Primary GPU & optional Multi-GPU Peer Caches
    pref_gpu = cfg.get("gpu")
    primary, peers = _pick_primary_gpu(hw.gpus, int(pref_gpu) if pref_gpu is not None else None)
    assert primary is not None
    cfg["gpu"] = primary.index
    if primary.index != 0 or len(hw.gpus) > 1:
        # Pass --gpu only when selecting a non-zero primary or multi-GPU list
        if peers and cfg.get("multi_gpu", True) is not False and primary.vram_total_gib < 23.0:
            gpu_list = ",".join(str(i) for i in [primary.index, *peers])
            _set_arg(args, "--gpu", gpu_list)
            for slot_i, _peer in enumerate(peers, start=1):
                _set_arg(args, f"--expert-cache-device{slot_i}", "auto")
            _set_arg(args, "--remote-expert-opt", "")
            peer_vram = sum(hw.gpus[i].vram_total_gib for i in peers if i < len(hw.gpus))
            changes.append(f"Multi-GPU: +{len(peers)} peer cache GPU(s) (+{peer_vram:.0f} GiB VRAM)")
        elif primary.index != 0:
            _set_arg(args, "--gpu", str(primary.index))
            changes.append(f"Primary GPU auto-selected -> GPU #{primary.index} ({primary.name})")
            peers = []
    else:
        peers = []

    if primary.cc < 75:
        warnings.append(f"GPU {primary.name} (sm_{primary.cc}) is older than Turing (sm_75); binary targets sm_75-sm_120")

    # 2. GPU Architecture Kernel Profile (sm_75 / sm_80 / sm_86 / sm_89 / sm_90 / sm_120)
    cc = primary.cc
    for k in SM_PERF_KEYS:
        env.pop(k, None)

    if cc >= 120:
        arch_tier = f"Blackwell (sm_{cc})"
        env["WIZZA_SM120_PERF"] = "1"
        env["WIZZA_QFUSE"] = "1"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        if preset == "turbo":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1"
        elif preset == "hyper":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
        else:
            env.pop("WIZZA_GDN_TC", None)
            env.pop("WIZZA_GDN_TC_NP", None)
    elif cc == 90:
        arch_tier = "Hopper (sm_90)"
        env["WIZZA_SM90_PERF"] = "1"
        env.pop("WIZZA_QFUSE", None)
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        if preset == "turbo":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1"
        elif preset == "hyper":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
        else:
            env.pop("WIZZA_GDN_TC", None)
            env.pop("WIZZA_GDN_TC_NP", None)
    elif cc == 89:
        arch_tier = "Ada Lovelace (sm_89)"
        env["WIZZA_SM89_PERF"] = "1"
        env["WIZZA_QFUSE"] = "1"
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        if preset == "turbo":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1"
        elif preset == "hyper":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
        else:
            env.pop("WIZZA_GDN_TC", None)
            env.pop("WIZZA_GDN_TC_NP", None)
    elif cc in (80, 86, 87):
        arch_tier = f"Ampere (sm_{cc})"
        env["WIZZA_SM80_PERF" if cc == 80 else "WIZZA_SM86_PERF"] = "1"
        # Per nv_defaults.cpp: WIZZA_QFUSE=1 regresses partial-VRAM sm_86 decode by ~5%
        if env.pop("WIZZA_QFUSE", None) is not None:
            changes.append(f"Ampere sm_{cc}: disabled WIZZA_QFUSE (avoids -5% decode regression)")
        env["WIZZA_SELECT_TWO_PASS"] = "1"
        if preset == "turbo":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1"
        elif preset == "hyper":
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "2"
        else:
            env.pop("WIZZA_GDN_TC", None)
            env.pop("WIZZA_GDN_TC_NP", None)
    else:
        arch_tier = f"Turing (sm_{cc})" if cc == 75 else f"CUDA (sm_{cc})"
        env["WIZZA_SM75_PERF"] = "1"
        env.pop("WIZZA_QFUSE", None)
        env.pop("WIZZA_GDN_TC", None)
        env.pop("WIZZA_GDN_TC_NP", None)
        env.pop("WIZZA_SELECT_TWO_PASS", None)
        changes.append(f"Turing sm_{cc}: safe bit-exact Turing kernel stack enabled")

    # 3. VRAM Tier Allocation (6-8GB / 10-14GB / 16-20GB / 24-28GB / 32GB+)
    v_gib = primary.vram_total_gib
    env["WIZZA_PF_HC_REGION"] = "1"
    env.pop("WIZZA_KV_SPILL_MIB", None)
    env.pop("WIZZA_PREFILL_STREAM_MIN", None)
    env.pop("WIZZA_BRANCH", None)

    if v_gib < 10.5:
        # 6-8 GB GPU (RTX 2060/2070/2080 8GB, 3060 Ti, 3070, 4060, 4060 Ti 8GB, 5060 8GB)
        vram_tier = "6-8GB-Compact"
        kv_mode = "q4_0"
        max_ctx = 65536 if v_gib < 7.5 else 131072
        reserve_mib = 640 if v_gib < 7.5 else 768
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", str(reserve_mib))
        _set_arg(args, "--prefill", "auto:8192")
        env["WIZZA_PREFILL_RING"] = "64"
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        # Free ~562 MiB by using DFlash2 Q4 solo so GPU MoE expert cache stays healthy
        _set_arg(args, "--mtp", None)
        _set_arg(args, "--mtp-q4", None)
        _set_arg(args, "--draft", "dflash2")
        _set_arg(args, "--draft-fallback", "none")
        _set_arg(args, "--draft-mtp-spec", None)
        _set_arg(args, "--draft-mtp-min-p", None)
        _set_arg(args, "--pcie-frac", None)
        env.pop("WIZZA_DRAFT_AUTO_LANG", None)
        env.pop("WIZZA_VERIFY_DEVICE_HITS", None)
        changes.append(
            f"VRAM {v_gib:.1f} GiB -> Compact tier: KV q4_0 ({max_ctx//1024}K), DFlash2-only (+562 MiB MoE cache), prefill auto:8192"
        )
    elif v_gib < 14.5:
        # 10-14 GB GPU (RTX 3060 12GB, 3080 12GB, 4070, 4070 SUPER, 4070 Ti, 5070 12GB)
        vram_tier = "12GB-SweetSpot"
        kv_mode = "int8"
        max_ctx = 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "1024")
        if preset == "lossless":
            _set_arg(args, "--prefill", "auto:10240")
            env["WIZZA_PREFILL_LEND_PCT"] = "85"
            env.pop("WIZZA_SPEC_COST", None)
        else:
            _set_arg(args, "--prefill", "auto:24576")
            env["WIZZA_PREFILL_LEND_PCT"] = "95"
        env.pop("WIZZA_PREFILL_RING", None)  # dynamic 512-slot PCIe streaming ring
        if preset != "lossless":
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
    elif v_gib < 21.5:
        # 16-20 GB GPU (RTX 4060 Ti 16GB, 4070 Ti SUPER, 4080, 4080 SUPER, 5060 Ti 16GB, 5070 Ti, 5080)
        vram_tier = "16GB-High"
        kv_mode = "int8"
        max_ctx = 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "1024")
        _set_arg(args, "--prefill", "auto:24576")
        env["WIZZA_PREFILL_LEND_PCT"] = "92"
        env.pop("WIZZA_PREFILL_RING", None)  # dynamic 512-slot PCIe streaming ring
        if preset != "lossless":
            _set_arg(args, "--pcie-frac", "0")
            env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
        changes.append(f"VRAM {v_gib:.1f} GiB -> 16GB High tier: auto:24576 + full 512-slot prefill ring + expanded GPU MoE cache")
    elif v_gib < 29.0:
        # 24-28 GB GPU (RTX 3090, 4090, RTX A5000, L4)
        vram_tier = "24GB-Enthusiast"
        kv_mode = "int8"
        max_ctx = 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "1280")
        _set_arg(args, "--prefill", "auto:32768")
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        env.pop("WIZZA_PREFILL_RING", None)  # full 512-slot PCIe ring
        _set_arg(args, "--pcie-frac", "0")
        env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
        if preset != "lossless":
            # Milder prior on 24GB since >75% of routed experts already sit in VRAM
            env["WIZZA_ROUTE_PRIOR"] = "1.4" if preset == "turbo" else "1.2"
        changes.append(f"VRAM {v_gib:.1f} GiB -> 24GB Enthusiast tier: prefill auto:32768, 512-slot ring, high VRAM coverage")
    else:
        # 32 GB+ GPU (RTX 5090 32GB, RTX 6000 Ada 48GB, A100, H100, H200)
        vram_tier = "32GB+-FullResident"
        kv_mode = "int8"
        max_ctx = 262144
        _set_arg(args, "--kv", kv_mode)
        _set_arg(args, "--max-context", str(max_ctx))
        _set_arg(args, "--vram-reserve-mib", "1536")
        _set_arg(args, "--prefill", "auto:32768")
        env["WIZZA_PREFILL_LEND_PCT"] = "90"
        env.pop("WIZZA_PREFILL_RING", None)  # full 512-slot ring
        # 100% of MoE experts fit in VRAM -> zero need for routing prior bias!
        env.pop("WIZZA_ROUTE_PRIOR", None)
        env.pop("WIZZA_ROUTE_PRIOR_MIN_RANK", None)
        _set_arg(args, "--pcie-frac", "0")
        env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
        changes.append(
            f"VRAM {v_gib:.1f} GiB -> Full-Resident tier: all 10,240 experts fit in VRAM, prefill auto:32768, unbiased routing"
        )

    # 4. System RAM Tier Allocation (16GB / 32GB / 64GB / 96GB+)
    r_gib = hw.ram_total_gib
    if r_gib < 21.0:
        ram_tier = "16GB-LowRAM"
        ple_io = "direct"
        conv_mib = 0
        min_free_mib = 2048
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", "4")
        _set_arg(args, "--resident-experts", "")
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        warnings.append(
            f"Low system RAM ({r_gib:.1f} GiB): switched to --resident-experts + --ple-io direct to prevent OS paging"
        )
        changes.append("RAM <=20 GiB -> Low-RAM resident mode + direct PLE I/O + conv-cache off")
    elif r_gib < 39.0:
        ram_tier = "32GB-Balanced"
        ple_io = "mmap"
        conv_mib = 2048
        min_free_mib = 4096
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", "6")
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        changes.append(f"RAM {r_gib:.1f} GiB -> 32GB Balanced: --ram-keep-gib 6, conv-cache 2048 MiB")
    elif r_gib < 84.0:
        ram_tier = "64GB-Performance"
        ple_io = "mmap"
        conv_mib = 6144
        min_free_mib = 8192
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", None)
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
    else:
        ram_tier = "96GB+-Workstation"
        ple_io = "ram"
        conv_mib = 12288
        min_free_mib = 12288
        _set_arg(args, "--ple-io", ple_io)
        _set_arg(args, "--ram-keep-gib", None)
        _set_arg(args, "--resident-experts", None)
        _set_arg(args, "--conversation-cache-mib", str(conv_mib))
        _set_arg(args, "--conversation-cache-min-free-mib", str(min_free_mib))
        changes.append(f"RAM {r_gib:.1f} GiB -> Workstation tier: PLE locked in RAM (--ple-io ram), conv-cache 12 GiB")

    # 5. CPU Topology Affinity (Intel Hybrid P+E Core Optimization)
    if hw.is_hybrid_intel:
        _set_arg(args, "--pool-affinity", "auto")
        changes.append(f"Hybrid Intel CPU ({hw.cpu_brand}) -> --pool-affinity auto (P-cores prioritized)")

    cfg["args"] = args
    cfg["env"] = env

    drafter_label = "Hybrid MTP+DFlash2" if env.get("WIZZA_DRAFT_AUTO_LANG") == "1" else "DFlash2 Q4"
    gdn_tc_label = (
        f"GDN-TC NP={env.get('WIZZA_GDN_TC_NP', '3')}"
        if env.get("WIZZA_GDN_TC") == "1"
        else "GDN Bit-Exact"
    )
    prefill_chunk = _get_arg(args, "--prefill", "auto:16384") or "auto:16384"
    prefill_ring = env.get("WIZZA_PREFILL_RING", "512(auto)")

    report = AutoTuneReport(
        enabled=True,
        preset_kind=preset,
        vram_tier=vram_tier,
        ram_tier=ram_tier,
        arch_tier=arch_tier,
        primary_gpu_index=primary.index,
        multi_gpu_indices=peers,
        cuda_source=hw.cuda_source,
        kv_mode=kv_mode,
        max_context=max_ctx,
        prefill_chunk=prefill_chunk,
        prefill_ring=prefill_ring,
        drafter_label=drafter_label,
        gdn_tc_label=gdn_tc_label,
        ple_io=ple_io,
        conv_cache_mib=conv_mib,
        changes=changes,
        warnings=warnings,
        hardware=hw,
    )
    return cfg, report


def format_autotune_lines(rep: AutoTuneReport) -> list[str]:
    """Format clean Green-Lime-ready startup lines for the live CMD console."""
    lines: list[str] = []
    g = rep.hardware.gpus[rep.primary_gpu_index] if (
        0 <= rep.primary_gpu_index < len(rep.hardware.gpus)
    ) else rep.hardware.primary_gpu
    if not rep.enabled or g is None:
        lines.append("[wizza] AUTOTUNE  Manual config mode (WIZZA_AUTOTUNE=0 or NVML offline)")
        for w in rep.warnings:
            lines.append(f"[wizza] WARN:     {w}")
        return lines

    gpu_extra = f" (+{len(rep.multi_gpu_indices)} peer GPU)" if rep.multi_gpu_indices else ""
    lines.append(
        f"[wizza] AUTOTUNE  Tier {rep.vram_tier} · {rep.arch_tier}  |  "
        f"{g.name} ({g.vram_total_gib:.1f} GiB, PCIe {g.pcie_gen}.0 x{g.pcie_width}){gpu_extra}"
    )
    lines.append(
        f"[wizza] AUTOTUNE  Host {rep.hardware.cpu_brand} ({rep.hardware.logical_cores}T)  |  "
        f"RAM {rep.hardware.ram_total_gib:.1f} GiB ({rep.hardware.ram_avail_gib:.1f} GiB free)  |  "
        f"CUDA {rep.cuda_source}"
    )
    lines.append(
        f"[wizza] AUTOTUNE  Plan [{rep.preset_kind.upper()}] {rep.drafter_label} · "
        f"KV {rep.kv_mode} ({rep.max_context // 1024}K) · Prefill {rep.prefill_chunk} (ring={rep.prefill_ring}) · "
        f"{rep.gdn_tc_label} · PLE {rep.ple_io} · ConvCache {rep.conv_cache_mib} MiB"
    )
    for ch in rep.changes:
        lines.append(f"[wizza] AUTOTUNE  + {ch}")
    for w in rep.warnings:
        lines.append(f"[wizza] WARN:     {w}")
    return lines


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Wizza Engine v2.0 — Smart Auto-Hardware Tuner Diagnostic")
    ap.add_argument("--config", default=str(root / "config" / "wizza-qwen4-turbo.json"))
    ap.add_argument("--json", action="store_true", help="Print structured JSON report")
    ap.add_argument("--summary", action="store_true", help="Print compact 2-line hardware summary for CMD menu")
    ap.add_argument("--all-presets", action="store_true", help="Show auto-tune plan for Hyper, Turbo, and Lossless")
    ns = ap.parse_args(argv)

    if ns.all_presets:
        hw = probe_hardware(root)
        for name in ("turbo", "hyper", "lossless"):
            cp = root / "config" / f"wizza-qwen4-{name}.json"
            if not cp.is_file():
                continue
            raw = json.loads(cp.read_text(encoding="utf-8-sig"))
            _t, rep = auto_tune_config(raw, root, cfg_path=cp, hw=hw)
            if name == "turbo":
                for ln in format_autotune_lines(rep)[:2]:
                    print(ln)
            print(
                f"  [{name.upper():8s}] {rep.drafter_label} | KV {rep.kv_mode} ({rep.max_context // 1024}K) | "
                f"Prefill {rep.prefill_chunk} (ring={rep.prefill_ring}) | {rep.gdn_tc_label} | "
                f"PLE {rep.ple_io} | ConvCache {rep.conv_cache_mib} MiB"
            )
        return 0

    cfg_path = Path(ns.config)
    raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    _tuned, rep = auto_tune_config(raw, root, cfg_path=cfg_path)
    if ns.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    elif ns.summary:
        g = rep.hardware.gpus[rep.primary_gpu_index] if (
            0 <= rep.primary_gpu_index < len(rep.hardware.gpus)
        ) else rep.hardware.primary_gpu
        if g:
            extra = f" (+{len(rep.multi_gpu_indices)} GPU)" if rep.multi_gpu_indices else ""
            print(f"GPU    : {g.name} ({g.vram_total_gib:.1f} GiB · sm_{g.cc}){extra} | RAM {rep.hardware.ram_total_gib:.1f} GiB")
            print(f"AUTO   : Tier {rep.vram_tier} / {rep.ram_tier} · KV {rep.kv_mode} ({rep.max_context // 1024}K) · CUDA {rep.cuda_source}")
        else:
            print(f"GPU    : NVIDIA NVML not detected | RAM {rep.hardware.ram_total_gib:.1f} GiB")
            print(f"AUTO   : Fallback static config · CUDA {rep.cuda_source}")
    else:
        for ln in format_autotune_lines(rep):
            print(ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
