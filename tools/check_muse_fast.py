"""Check that alternate Muse filenames and CUDA profiles use the same v2 route."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_dense_cache as dense
import wizza_router as router


def main():
    raw = json.loads((ROOT / "config/wizza-muse-glimmer-30b.json").read_bytes())
    assert raw["model_selector"] == "muse-glimmer"
    assert not {"args", "exe", "draft_max_by_gpu", "arch"}.intersection(raw)
    hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0,"test",9,0,24576,22000)])
    fake = dict(engine_kind="llamacpp", family="muse-glimmer", args=["-m", "chosen.gguf"])
    with patch.object(router, "build_auto_config", return_value=(fake, None, "")) as resolve:
        spec = tune.GgufModelSpec(Path("chosen.gguf"), arch="muse-glimmer", total_gib=8, context_length=1048576)
        cfg, report = tune.auto_tune_config(raw, ROOT, hw=hw, model_spec=spec)
        resolve.assert_called_once()
        assert tune._get_arg(cfg["args"], "-m") == "chosen.gguf"
        assert "-md" not in cfg["args"] and not cfg.get("muse_resident")
    with patch.dict(os.environ, WIZZA_MUSE_MODE="stock"):
        assert dense.native_worker(dict(exe="bin/wizza-gguf.exe"), ROOT, report, spec) is None
    print("Muse selector, missing draft and stock controls passed.")


if __name__ == "__main__":
    main()
