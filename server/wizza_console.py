"""Console labels derived from the active Muse plan, including fallback workers."""
from __future__ import annotations

from pathlib import Path
import re


def option(args, *names, default=""):
    return next((args[i+1] for i, item in enumerate(args[:-1]) if item in names), default)


def dense_label(cfg):
    if cfg.get("native_dense_v2"):
        return "Dense v2"
    if cfg.get("dense_source"):
        return "Dense GGUF · disk cache"
    return "Dense GGUF"


def draft_label(cfg):
    args = cfg.get("args", [])
    spec = option(args, "--spec-type")
    if "draft-dflash2" in spec:
        width = option(args, "--spec-draft-n-max")
        adaptive = (cfg.get("env") or {}).get("WIZZA_MUSE_ADAPT") == "1"
        details = ("adaptive · up to " if adaptive else "fixed · ") + width if width else ""
        return "DFlash2" + (f" · {details}" if details else "") + (" + N-Gram" if "ngram" in spec else "")
    return "N-Gram" if "ngram" in spec else "Off"


def placement(cfg):
    args = cfg.get("args", [])
    if option(args, "-sm", "--split-mode") in ("layer", "row"):
        return "Multi-GPU"
    if cfg.get("muse_cpu_prefix"):
        return f"GPU + {cfg['muse_cpu_prefix']} local layers on CPU"
    if "--no-host" in args:
        return "GPU + CPU repack"
    if option(args, "-ngl", "--gpu-layers") == "auto":
        return "GPU + CPU auto-fit"
    if "CPU" in option(args, "-ot", "--override-tensor"):
        return "GPU + CPU embeddings" if "token_embd" in option(args, "-ot", "--override-tensor") else "GPU + CPU"
    return "CUDA"


class MuseBoot:
    """Emit a monotonic six-step summary even when worker events arrive out of order."""

    def __init__(self, cfg, ctx):
        args = cfg.get("args", [])
        self.ctx = ctx
        self.max_ctx = int(cfg.get("max_context") or ctx)
        self.kv = option(args, "-ctk", "--cache-type-k", default="auto").upper()
        self.label = dense_label(cfg)
        self.draft = option(args, "-md", "--model-draft", "--spec-draft-model")
        self.drafter = draft_label(cfg)
        self.next_step = 1
        self.steps = {
            1: f"Muse Glimmer · {self.label} · {placement(cfg)}",
            2: "Loading weights · " + Path(cfg.get("dense_source") or option(args, "-m", "--model")).name,
            3: ("Loading draft · " + Path(self.draft).name) if self.draft else "No draft model requested",
            4: f"KV cache · {self.kv} · {self.ctx:,} active / {self.max_ctx:,} max",
            5: "Drafting · " + self.drafter,
        }
        self.seen = set()

    def emit(self, step):
        self.seen.add(step)
        while self.next_step in self.seen:
            print(f"[wizza] boot {self.next_step}/6  {self.steps[self.next_step]}", flush=True)
            self.next_step += 1

    def observe(self, line, elapsed):
        if self.next_step > 6:
            return
        if "load_model: loading model " in line:
            self.emit(2)
            if not self.draft:
                self.emit(3)
        elif "loading draft model " in line:
            self.emit(3)
        elif "n_ctx_slot =" in line:
            match = re.search(r"n_ctx_slot =\s*(\d+)", line)
            if match:
                self.steps[4] = f"KV cache · {self.kv} · {int(match[1]):,} active / {self.max_ctx:,} max"
                self.emit(4)
            if not self.draft:
                self.emit(5)
        elif "common_speculative_impl_draft_dflash: adding speculative" in line:
            self.emit(5)
        elif "server_run_i: model loaded" in line:
            self.steps[6] = f"Model ready · {self.label} · {elapsed:.1f} s"
            # Quiet workers may omit individual loading messages.
            for step in range(self.next_step, 7):
                self.emit(step)


def console_plan(cfg, report) -> list[str]:
    from wizza_autotune import format_autotune_lines

    if cfg.get("family") != "muse-glimmer" or not report.enabled:
        return format_autotune_lines(report)
    hw = report.hardware
    gpu = hw.device(report.primary_gpu_index) or hw.primary_gpu
    if not gpu:
        return format_autotune_lines(report)
    lines = [
        f"[wizza] AUTOTUNE  {gpu.name} · SM{gpu.cc}  |  VRAM {gpu.vram_total_gib:.1f} GiB",
        f"[wizza] AUTOTUNE  {hw.cpu_brand} ({hw.logical_cores}T)  |  RAM {hw.ram_total_gib:.1f} GiB ({hw.ram_avail_gib:.1f} GiB free)",
        f"[wizza] AUTOTUNE  {report.max_context:,} context  |  {report.kv_mode.upper()} KV  |  Prefill {report.prefill_chunk}  |  {draft_label(cfg)}",
    ]
    return lines + [f"[wizza] WARN:     {w}" for w in report.warnings]
