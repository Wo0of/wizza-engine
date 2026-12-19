"""
WIZZA ENGINE v2.0 — UNIFIED MODEL AUTO-ROUTER & ZERO-CONFIG GGUF SCANNER
========================================================================
Drop ANY `.gguf` model or Wizza pack into `models/` (or pass any external path via
`WIZZA.cmd run <path>` / `wizza_server.py --model <path>`).

The Unified Auto-Router inspects the GGUF binary header in <1 ms and automatically picks:
  1. `bin/wizza-engine.exe` (Wizza HyperCore Fast-Path)
     for `qwen4exp` models with a native `pack/` directory (Qwen4-35B-A3B, Qwen3.8-Flash-Next)
     — auto-wiring `--pack`, `--native`, `--ple-gguf`, `--expert-profile`, `--mtp`, and DFlash2!
  2. `bin/wizza-gguf.exe` (Universal 100+ Architecture GGUF Runtime)
     for Mistral 5 Nano (`nemochonk`), Llama 3/4, DeepSeek, Gemma 3/4, Qwen 3/3.5, GLM, etc.
     — auto-wiring GPU MoE Expert Cache (`--moe-cache-fit --moe-cache-cpu-share 1.00`) for large MoEs,
       full GPU offload (`-ngl 99`) for models that fit in VRAM, companion MTP draft heads,
       and architecture-specific Jinja templates!
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wizza_autotune import HardwareProfile, inspect_gguf_spec, probe_hardware

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


@dataclass
class GgufInfo:
    path: Path
    arch: str = "unknown"
    name: str = ""
    block_count: int = 0
    expert_count: int = 0
    expert_used: int = 0
    context_length: int = 32768
    shard_count: int = 1
    total_gib: float = 0.0
    is_ple_only: bool = False


@dataclass
class DiscoveredModel:
    key: str
    title: str
    root_dir: Path
    primary_gguf: Path
    arch: str
    backend: str  # "hypercore" | "universal"
    total_gib: float
    block_count: int = 0
    expert_count: int = 0
    context_length: int = 32768
    pack_dir: Path | None = None
    ple_path: Path | None = None
    mtp_path: Path | None = None
    dflash2_path: Path | None = None
    expert_profile: Path | None = None
    config_file: Path | None = None
    features: list[str] = field(default_factory=list)


def inspect_gguf(path: Path) -> GgufInfo:
    """Read GGUF v2/v3 metadata header via fast shared parser (handles >300K BPE merges & multi-shard)."""
    sp = inspect_gguf_spec(path)
    return GgufInfo(
        path=path,
        arch=sp.arch,
        name=sp.name,
        block_count=sp.block_count,
        expert_count=sp.expert_count,
        expert_used=sp.expert_used,
        context_length=sp.context_length,
        shard_count=sp.shard_count,
        total_gib=round(sp.total_gib, 2),
        is_ple_only=sp.is_ple_only,
    )


def _is_auxiliary_gguf(p: Path) -> bool:
    low = p.name.lower()
    if any(low.startswith(pref) for pref in ("mtp-", "dflash-", "mmproj-", "imatrix", "lora-")):
        return True
    if "ple-" in low or low.endswith(".ple"):
        return True
    m = _SHARD_RE.search(p.name)
    if m and int(m.group(1)) > 1:
        return True
    return False


def _find_aux_assets(folder: Path, primary_gguf: Path, arch: str) -> dict[str, Path | None]:
    """Locate sibling pack/, PLE shard, MTP draft, DFlash2 pack, and expert profile."""
    pack_dir: Path | None = None
    for cand in (folder / "pack", primary_gguf.parent / "pack"):
        if (cand / "dense.bin").is_file() or (cand / "compat-bf16.json").is_file():
            pack_dir = cand
            break

    ple_path: Path | None = None
    # 1. Explicit `.ple` or `*PLE*.gguf`
    for pat in ("*.ple", "*PLE*.gguf", "*ple*.gguf"):
        hits = list(folder.rglob(pat))
        if hits:
            ple_path = max(hits, key=lambda x: x.stat().st_size)
            break
    # 2. Split shard 2 of a 2-shard qwen4exp model (e.g. SC117 Flash-Next)
    if ple_path is None and arch == "qwen4exp":
        m = _SHARD_RE.search(primary_gguf.name)
        if m and int(m.group(1)) == 1 and int(m.group(2)) == 2:
            sh2 = primary_gguf.parent / f"{primary_gguf.name[:m.start()]}-00002-of-00002.gguf"
            if sh2.is_file():
                ple_path = sh2

    # 3. MTP (HyperCore dir `mtp*/dense.bin` OR Universal standalone `mtp-*.gguf`)
    mtp_path: Path | None = None
    if arch == "qwen4exp" and pack_dir is not None:
        cands = [folder / "mtp-wizza-iq4nl", folder / "mtp-iq4nl", folder / "mtp", folder / "mtp" / "rt"]
        cands.extend(p for p in sorted(folder.iterdir()) if p.is_dir() and "mtp" in p.name.lower())
        for cand in cands:
            if (cand / "dense.bin").is_file():
                mtp_path = cand
                break
    else:
        for pat in ("mtp-*Wizza-Q4*.gguf", "mtp-*q4*.gguf", "mtp-*.gguf"):
            hits = sorted(folder.rglob(pat))
            if hits:
                mtp_path = hits[0]
                break

    # 4. DFlash2 Q4 pack (`dflash2/*.pack`) or Universal `dflash-*.gguf`
    dflash2_path: Path | None = None
    df_hits = sorted(folder.rglob("*.pack"))
    if not df_hits:
        df_hits = sorted(folder.rglob("dflash-*.gguf"))
    if df_hits:
        dflash2_path = df_hits[0]

    # 5. Expert profile
    exp_prof: Path | None = None
    for cand in (folder / "expert-profile.bin", folder / "expert_profile.bin"):
        if cand.is_file():
            exp_prof = cand
            break

    return {
        "pack_dir": pack_dir,
        "ple_path": ple_path,
        "mtp_path": mtp_path,
        "dflash2_path": dflash2_path,
        "expert_profile": exp_prof,
    }


def _match_curated_config(wizza_root: Path, folder: Path, primary_gguf: Path) -> Path | None:
    cfg_dir = wizza_root / "config"
    if not cfg_dir.is_dir():
        return None
    target_names = {folder.name.lower(), primary_gguf.name.lower()}
    # Preferred order when multiple configs point to the same model (e.g. qwen4 focus/turbo/hyper/lossless)
    for pref in ("focus", "hyper", "flashnext", "mistral5", "muse"):
        for cp in sorted(cfg_dir.glob("*.json")):
            if pref in cp.stem.lower():
                try:
                    txt = cp.read_text(encoding="utf-8-sig").lower()
                    if any(n in txt for n in target_names):
                        return cp
                except Exception:
                    pass
    for cp in sorted(cfg_dir.glob("*.json")):
        try:
            txt = cp.read_text(encoding="utf-8-sig").lower()
            if any(n in txt for n in target_names):
                return cp
        except Exception:
            pass
    return None


def discover_models(wizza_root: Path) -> list[DiscoveredModel]:
    """Scan `models/` and return every installed HyperCore and Universal GGUF model."""
    models_dir = wizza_root / "models"
    if not models_dir.is_dir():
        return []

    found: list[DiscoveredModel] = []
    seen_ggufs: set[Path] = set()

    # Check each top-level folder under `models/` as well as loose `.gguf` files in `models/`
    entries = sorted(models_dir.iterdir(), key=lambda p: p.name.lower())
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() == ".gguf" and not _is_auxiliary_gguf(entry):
            ggufs = [entry]
            root_dir = models_dir
            key = entry.stem.lower()
        elif entry.is_dir():
            root_dir = entry
            key = entry.name.lower()
            ggufs = [
                p for p in sorted(entry.rglob("*.gguf"))
                if not _is_auxiliary_gguf(p) and ".cache" not in p.parts
            ]
        else:
            continue

        for gp in ggufs:
            rp = gp.resolve()
            if rp in seen_ggufs:
                continue
            info = inspect_gguf(gp)
            if info.is_ple_only:
                continue
            seen_ggufs.add(rp)

            aux = _find_aux_assets(root_dir, gp, info.arch)
            is_hypercore = (info.arch == "qwen4exp") and (aux["pack_dir"] is not None)
            backend = "hypercore" if is_hypercore else "universal"

            tot_gib = info.total_gib
            if aux["ple_path"] is not None and aux["ple_path"].parent == gp.parent:
                # Already counted if split shard 2, otherwise add `.ple`
                if not _SHARD_RE.search(aux["ple_path"].name):
                    tot_gib = round(tot_gib + aux["ple_path"].stat().st_size / (1024**3), 2)

            feats: list[str] = []
            if is_hypercore:
                feats.append("HyperCore CUDA")
                if aux["ple_path"]:
                    feats.append("PLE-SSD")
                if aux["dflash2_path"]:
                    feats.append("DFlash2 Q4")
                if aux["mtp_path"]:
                    feats.append("MTP")
            else:
                feats.append("Universal GGUF")
                if info.expert_count > 0:
                    feats.append(f"MoE-{info.expert_count}E")
                if aux["dflash2_path"]:
                    feats.append("DFlash-2")
                if aux["mtp_path"]:
                    feats.append("MTP")

            cur_cfg = _match_curated_config(wizza_root, root_dir, gp)
            title = info.name or root_dir.name
            found.append(
                DiscoveredModel(
                    key=key,
                    title=title,
                    root_dir=root_dir,
                    primary_gguf=gp,
                    arch=info.arch,
                    backend=backend,
                    total_gib=tot_gib,
                    block_count=info.block_count,
                    expert_count=info.expert_count,
                    context_length=info.context_length,
                    pack_dir=aux["pack_dir"],
                    ple_path=aux["ple_path"],
                    mtp_path=aux["mtp_path"],
                    dflash2_path=aux["dflash2_path"],
                    expert_profile=aux["expert_profile"],
                    config_file=cur_cfg,
                    features=feats,
                )
            )
            # Only register the primary model per folder unless multiple distinct standalone GGUFs exist
            if entry.is_dir():
                break

    return found


def _rel_str(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(p.resolve())


def build_auto_config(
    target: str | Path,
    wizza_root: Path,
    *,
    mode: str = "hyper",
    hw: HardwareProfile | None = None,
) -> tuple[dict[str, Any], Path, str]:
    """
    Resolve ANY target (preset name, folder under `models/`, or external `.gguf` file) into:
      (config_dict, pseudo_or_real_cfg_path, route_summary_string)
    """
    t_str = str(target).strip().strip('"').strip("'")
    low = t_str.lower()

    # 1. Known preset shortcuts -> curated configs in `config/`
    preset_map = {
        "focus": wizza_root / "config" / "wizza-qwen4-focus.json",
        "turbo": wizza_root / "config" / "wizza-qwen4-turbo.json",
        "hyper": wizza_root / "config" / "wizza-qwen4-hyper.json",
        "lossless": wizza_root / "config" / "wizza-qwen4-lossless.json",
        "qwen4": wizza_root / "config" / "wizza-qwen4-focus.json",
        "flashnext": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "flash-next": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "qwen38": wizza_root / "config" / "wizza-qwen38-flashnext.json",
        "mistral5": wizza_root / "config" / "wizza-mistral5-nano.json",
        "mistral": wizza_root / "config" / "wizza-mistral5-nano.json",
        "nemo": wizza_root / "config" / "wizza-mistral5-nano.json",
        "muse": wizza_root / "config" / "wizza-muse-glimmer-30b.json",
        "glimmer": wizza_root / "config" / "wizza-muse-glimmer-30b.json",
        "muse-glimmer": wizza_root / "config" / "wizza-muse-glimmer-30b.json",
        "muse15": wizza_root / "config" / "wizza-muse-glimmer-30b.json",
    }
    if low in preset_map and preset_map[low].is_file():
        cp = preset_map[low]
        cfg = json.loads(cp.read_text(encoding="utf-8-sig"))
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, cp, f"Curated preset '{cp.stem}' -> {backend}"

    # 2. Direct `.json` config file
    p_cand = Path(t_str)
    if not p_cand.is_absolute():
        if (wizza_root / p_cand).exists():
            p_cand = (wizza_root / p_cand).resolve()
        elif (wizza_root / "models" / p_cand).exists():
            p_cand = (wizza_root / "models" / p_cand).resolve()

    if p_cand.is_file() and p_cand.suffix.lower() == ".json":
        cfg = json.loads(p_cand.read_text(encoding="utf-8-sig"))
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, p_cand, f"Config '{p_cand.name}' -> {backend}"

    # 3. Match against auto-discovered models by folder key / partial name
    discovered = discover_models(wizza_root)
    chosen: DiscoveredModel | None = None
    if not p_cand.exists():
        for dm in discovered:
            if low == dm.key or low in dm.key or low in dm.title.lower():
                chosen = dm
                break
        if chosen is None:
            raise FileNotFoundError(f"Model or config not found: {target}")
    else:
        # User passed a real directory or `.gguf` path (inside or outside `models/`)
        if p_cand.is_dir():
            ggufs = [g for g in sorted(p_cand.rglob("*.gguf")) if not _is_auxiliary_gguf(g) and ".cache" not in g.parts]
            if not ggufs:
                raise FileNotFoundError(f"No primary .gguf found inside directory: {p_cand}")
            gp = ggufs[0]
            root_dir = p_cand
        else:
            gp = p_cand
            root_dir = p_cand.parent
        info = inspect_gguf(gp)
        aux = _find_aux_assets(root_dir, gp, info.arch)
        is_hc = (info.arch == "qwen4exp") and (aux["pack_dir"] is not None)
        chosen = DiscoveredModel(
            key=re.sub(r"[^a-z0-9_-]+", "-", root_dir.name.lower()).strip("-") or "custom",
            title=info.name or gp.stem,
            root_dir=root_dir,
            primary_gguf=gp,
            arch=info.arch,
            backend="hypercore" if is_hc else "universal",
            total_gib=info.total_gib,
            block_count=info.block_count,
            expert_count=info.expert_count,
            context_length=info.context_length,
            pack_dir=aux["pack_dir"],
            ple_path=aux["ple_path"],
            mtp_path=aux["mtp_path"],
            dflash2_path=aux["dflash2_path"],
            expert_profile=aux["expert_profile"],
            config_file=_match_curated_config(wizza_root, root_dir, gp),
        )

    # Prefer curated config if one exists for a discovered folder and user didn't pass a bare external .gguf
    if chosen.config_file is not None and chosen.config_file.is_file() and not (p_cand.is_file() and p_cand.suffix.lower() == ".gguf"):
        cfg = json.loads(chosen.config_file.read_text(encoding="utf-8-sig"))
        backend = "Universal GGUF (wizza-gguf.exe)" if cfg.get("engine_kind") == "llamacpp" else "HyperCore CUDA (wizza-engine.exe)"
        return cfg, chosen.config_file, f"Auto-matched '{chosen.config_file.name}' -> {backend}"

    if hw is None:
        hw = probe_hardware(wizza_root)

    # 4A. Auto-generate Wizza HyperCore config (`bin/wizza-engine` 40L | `bin/wizza-flashnext` 48L)
    if chosen.backend == "hypercore" and chosen.pack_dir is not None:
        is_flashnext = (chosen.block_count >= 48)
        exe_ext = ".exe" if os.name == "nt" else ""
        exe_rel = f"bin/wizza-flashnext{exe_ext}" if is_flashnext else f"bin/wizza-engine{exe_ext}"
        ple_io_mode = "direct" if (chosen.total_gib > hw.ram_total_gib * 0.85) else "mmap"
        draft_tap = "output" if is_flashnext else "block-input"
        args: list[str] = [
            "--pack", _rel_str(chosen.pack_dir, wizza_root),
            "--native", _rel_str(chosen.primary_gguf, wizza_root),
        ]
        if chosen.ple_path is not None:
            args.extend(["--ple-gguf", _rel_str(chosen.ple_path, wizza_root), "--ple-io", ple_io_mode])
        if chosen.expert_profile is not None:
            args.extend(["--expert-profile", _rel_str(chosen.expert_profile, wizza_root)])
        args.extend(["--expert-cache", "auto"])

        has_df2 = chosen.dflash2_path is not None
        has_mtp = chosen.mtp_path is not None
        env: dict[str, str] = {
            "WIZZA_SM89_PERF": "1",
            "WIZZA_QFUSE": "0",
            "WIZZA_ROUTE_WIN": "1",
            "WIZZA_DF2_EARLY_LAUNCH": "1",
            "WIZZA_DF2_GEMM_TC": "1",
            "WIZZA_ADAPT_NOWAIT": "0",
            "WIZZA_VERIFY_ASYNC_LAUNCH": "1",
            "WIZZA_L2_PF": "1",
            "WIZZA_SPEC_PROB_GATE": "top",
            "WIZZA_SELECT_TWO_PASS": "1",
            "WIZZA_PF_HC_REGION": "1",
            "WIZZA_PREFILL_LEND_PCT": "90" if is_flashnext else "95",
        }
        if not is_flashnext:
            env["WIZZA_DF2_HEAD_Q4"] = "1"
        if mode != "lossless":
            if is_flashnext:
                env["WIZZA_ROUTE_PRIOR"] = "2.2"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "2"
                env["WIZZA_TOPP_ENERGY"] = "0.85"
                env["WIZZA_TOPP_MIN_K"] = "3"
            else:
                env["WIZZA_ROUTE_PRIOR"] = "1.5" if mode == "turbo" else "1.0"
                env["WIZZA_ROUTE_PRIOR_MIN_RANK"] = "4"
                env["WIZZA_TOPP_ENERGY"] = "0.88" if mode == "turbo" else "0.90"
                env["WIZZA_TOPP_MIN_K"] = "4"
            env["WIZZA_TOPP_COALESCE"] = "1"
            env["WIZZA_ROUTE_TAIL_SKIP"] = "0"
            env["WIZZA_GDN_TC"] = "1"
            env["WIZZA_GDN_TC_NP"] = "1" if (mode == "turbo" or is_flashnext) else "2"
            if not is_flashnext:
                env["WIZZA_VERIFY_DEVICE_HITS"] = "1"
                args.extend(["--pcie-frac", "0"])

        if has_df2:
            dv = (chosen.mtp_path / "draft_vocab.bin") if chosen.mtp_path is not None else None
            if is_flashnext:
                # Standalone DFlash2 Q4 frees ~837 MiB VRAM -> 3,013 GPU MoE cache slots (87-89% hit rate)
                args.extend([
                    "--draft", "dflash2",
                    "--draft-model", _rel_str(chosen.dflash2_path, wizza_root),
                    "--draft-tap", draft_tap,
                    "--draft-fallback", "none",
                    "--spec", "4", "--draft-cap", "8", "--draft-conf", "0.30",
                ])
                if dv is not None and dv.is_file():
                    args.extend(["--mtp-draft-vocab", _rel_str(dv, wizza_root)])
            elif has_mtp:
                args.extend(["--mtp", _rel_str(chosen.mtp_path, wizza_root), "--mtp-q4", "head"])
                args.extend([
                    "--draft", "auto",
                    "--draft-model", _rel_str(chosen.dflash2_path, wizza_root),
                    "--draft-tap", draft_tap,
                    "--draft-fallback", "mtp",
                    "--spec", "6", "--draft-cap", "8",
                ])
                env["WIZZA_DRAFT_AUTO_LANG"] = "1"
            else:
                args.extend([
                    "--draft", "dflash2",
                    "--draft-model", _rel_str(chosen.dflash2_path, wizza_root),
                    "--draft-tap", draft_tap,
                    "--draft-fallback", "none",
                    "--spec", "6", "--draft-cap", "8",
                ])
                if dv is not None and dv.is_file():
                    args.extend(["--mtp-draft-vocab", _rel_str(dv, wizza_root)])
        elif has_mtp:
            args.extend(["--mtp", _rel_str(chosen.mtp_path, wizza_root), "--spec", "4", "--spec-min-p", "0.5"])

        args.extend([
            "--prefill", "auto:16384" if is_flashnext else "auto:24576",
            "--kv", "int8",
            "--kv-resident", "16384",
            "--max-context", "131072" if is_flashnext else "262144",
            "--vram-reserve-mib", "576" if is_flashnext else ("896" if mode == "turbo" else "960"),
            "--conversation-cache-mib", "2048" if is_flashnext else "6144",
            "--conversation-cache-min-free-mib", "6144" if is_flashnext else "8192",
        ])
        tok_dir = chosen.pack_dir / "tokenizer"
        cfg = {
            "engine_brand": f"WIZZA ENGINE v2.0 — HYPERCORE ({chosen.title})",
            "exe": exe_rel,
            "auto_tune": True,
            "lib_dirs": ["bin"],
            "cwd": ".",
            "model_name": f"wizza/{chosen.key}",
            "aliases": [chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
            "host": "127.0.0.1",
            "port": 8090,
            "gpu": 0,
            "backend": "cuda",
            "arch": chosen.arch,
            "max_context": 131072 if is_flashnext else 262144,
            "engine_ready_s": 300,
            "tokenizer": _rel_str(tok_dir if tok_dir.is_dir() else chosen.pack_dir, wizza_root),
            "log": f"logs/wizza-{chosen.key}.log",
            "cors_origins": ["*"],
            "api_monitor": True,
            "env": env,
            "args": args,
        }
        pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
        return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.block_count}L) -> HyperCore ({Path(exe_rel).name})"

    # 4B. Auto-generate Universal GGUF config (`bin/wizza-gguf.exe`) for ANY other architecture
    # Base flags stay hardware-neutral; `auto_tune_config()` (Real VRAM Budget Solver) then computes exact
    # Full-GPU / Multi-GPU / MoE-Cache-Spill / Dense-Surgical-Repack-Spill / Dense-AutoFit allocation!
    phys_t = max(4, hw.logical_cores // 2) if hw.logical_cores >= 8 else max(2, hw.logical_cores)
    ctx = min(32768, chosen.context_length or 32768)

    u_args: list[str] = [
        "-m", _rel_str(chosen.primary_gguf, wizza_root),
        "-fit", "on",
        "-ngl", "auto",
        "-c", str(ctx),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-t", str(phys_t),
        "-tb", str(phys_t),
        "--poll", "0",
        "--prio", "0",
    ]

    drafter_lbl = "Universal GGUF · CUDA FlashAttn"
    # Auto-wire DFlash-2 `.gguf` assistant (block-diffusion speculative decoding) if present in the folder
    if chosen.dflash2_path is not None and chosen.dflash2_path.is_file() and chosen.dflash2_path.suffix.lower() == ".gguf":
        u_args.extend([
            "-md", _rel_str(chosen.dflash2_path, wizza_root),
            "-ngld", "99",
            "--spec-type", "draft-dflash2,ngram-mod",
            "--spec-draft-n-max", "5",
            "--spec-draft-n-ubatch", "16",
            "-ctkd", "bf16",
            "-ctvd", "bf16",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
        ])
        drafter_lbl = "DFlash-2 Q4_0 + N-Gram + CUDA FlashAttn"
    elif chosen.mtp_path is not None and chosen.mtp_path.is_file() and chosen.mtp_path.suffix.lower() == ".gguf":
        u_args.extend([
            "-md", _rel_str(chosen.mtp_path, wizza_root),
            "--spec-type", "draft-mtp,ngram-mod",
            "--spec-draft-cpu-moe",
            "-otd", r"token_embd\.weight=CPU",
            "--spec-draft-n-max", "1",
            "--spec-draft-n-ubatch", "4",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
            "-ctkd", "q8_0", "-ctvd", "q8_0",
        ])
        drafter_lbl = "MTP + N-Gram + CUDA FlashAttn"
    elif chosen.expert_count > 0:
        u_args.extend([
            "--spec-type", "ngram-mod",
            "--spec-ngram-mod-n-match", "6",
            "--spec-ngram-mod-n-min", "4",
            "--spec-ngram-mod-n-max", "12",
        ])
        drafter_lbl = "MoE CUDA FlashAttn + N-Gram"

    u_args.append("--jinja")
    nemo_tmpl = wizza_root / "config" / "mistralai-NemoChonk.jinja"
    if chosen.arch == "nemochonk" and nemo_tmpl.is_file():
        u_args.extend(["--chat-template-file", _rel_str(nemo_tmpl, wizza_root), "--reasoning-format", "deepseek"])
    else:
        u_args.extend(["--reasoning-format", "auto"])
    u_args.append("--no-ui")

    cfg = {
        "engine_brand": f"WIZZA ENGINE v2.0 — UNIVERSAL ({chosen.title})",
        "engine_kind": "llamacpp",
        "family": chosen.arch,
        "drafter_label": drafter_lbl,
        "exe": "bin/wizza-gguf.exe" if os.name == "nt" else "bin/wizza-gguf",
        "auto_tune": True,
        "lib_dirs": ["bin"],
        "cwd": ".",
        "model_name": f"wizza/{chosen.key}",
        "aliases": [chosen.key, chosen.title, "gpt-4o", "claude-3-7-sonnet-latest"],
        "host": "127.0.0.1",
        "port": 8090,
        "gpu": 0,
        "backend": "cuda",
        "arch": chosen.arch,
        "max_context": ctx,
        "engine_ready_s": 300,
        "log": f"logs/wizza-{chosen.key}.log",
        "cors_origins": ["*"],
        "api_monitor": True,
        "env": {},
        "args": u_args,
    }
    pseudo = wizza_root / "config" / f"wizza-auto-{chosen.key}.json"
    return cfg, pseudo, f"Auto-Routed '{chosen.title}' (arch={chosen.arch}, {chosen.total_gib:.1f} GiB) -> Universal GGUF (wizza-gguf.exe)"
