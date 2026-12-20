"""Exercise just the Muse planner. Synthetic specs, no GPU allocation or model loads."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
from wizza_dense_cache import NATIVE_TYPES


def main():
    # Use different geometry and filenames from the installed model.
    base = tune.GgufModelSpec(Path("main.gguf"), arch="muse-glimmer", name="Muse Glimmer",
        block_count=36, embedding_length=4096, head_count=32, context_length=65536,
        head_count_kv_per_layer=[4]*36, swa_mask=[False]*36, vocab_size=8192, token_embd_gib=.25)
    draft = tune.GgufModelSpec(Path("local.gguf"), arch="dflash", is_dflash_draft=True,
        draft_block_size=8, draft_layers=(1, 7, 13), total_gib=.5, block_count=4,
        head_count_kv_per_layer=[1]*4, swa_mask=[False]*4, embedding_length=4096)
    cfg = dict(engine_kind="llamacpp", family=base.arch, args=["-m", str(base.path), "-md", str(draft.path),
        "-c", "32768", "-np", "1", "--spec-type", "draft-dflash2", "--spec-draft-sampling", "probabilistic"])
    cases = 0
    modes = set()
    with patch.dict(os.environ, WIZZA_AUTOTUNE="1"):
        for cc in (75, 80, 86, 87, 89, 90, 100, 101, 103, 120, 121):
            for mem in (8, 12, 16, 24, 48, 128):
                gpu = tune.GpuDeviceInfo(0, "unnamed", *divmod(cc, 10), mem*1024, (mem-1)*1024)
                hw = tune.HardwareProfile(gpus=[gpu], ram_total_gib=96, ram_avail_gib=80, logical_cores=16)
                for i, quant in enumerate(sorted(NATIVE_TYPES | {0, 1, 29, 30, 43})):
                    # Vary the size independently. A tensor type alone never implies the model size.
                    spec = replace(base, dense_types=(quant,), total_gib=(5., 11., 20., 30., 60.)[i % 5])
                    plan, rep = tune.auto_tune_config(cfg, ROOT, hw=hw, model_spec=spec, draft_spec=draft)
                    args = plan["args"]
                    get = lambda name: tune._get_arg(args, name)
                    assert get("-m") == str(base.path)
                    assert get("-ctk") == get("-ctv") == ("bf16" if cc >= 80 else "f16")
                    assert 0 < int(get("-ub")) <= int(get("-b"))
                    assert 0 < int(get("-c")) <= spec.context_length
                    if "-md" in args:
                        assert 0 < int(get("--spec-draft-n-max")) < draft.draft_block_size
                        assert int(get("--spec-draft-n-ubatch")) == draft.draft_block_size
                        assert get("-ctkd") == get("-ctk")
                    else:
                        assert "--spec-draft-sampling" not in args and not plan.get("muse_resident")
                    modes.add((get("-ngl"), "-md" in args, get("-ctk")))
                    cases += 1
    assert any(not draft for _, draft, _ in modes) and any(draft for _, draft, _ in modes)
    print(f"{cases} synthetic Muse planning cases passed. Plans: {sorted(modes)}")


if __name__ == "__main__":
    main()
