"""Offline checks for fixed Muse windows and streamed prompt progress."""
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_launcher as launcher
from wizza_engine import WizzaLlamaCppBridge


class MuseWindow(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, WIZZA_AUTOTUNE="1")
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("WIZZA_MUSE_CONTEXT", None)
        os.environ.pop("WIZZA_MUSE_FAST_256K", None)
        self.main = tune.GgufModelSpec(
            Path("muse-test.gguf"), arch="muse-glimmer", total_gib=8.5,
            block_count=52, context_length=1048576, sliding_window=2048,
            swa_mask=[True, True, True, False] * 13, head_count_kv_per_layer=[2] * 52,
            key_length=128, value_length=128, token_embd_gib=.54)
        self.draft = tune.GgufModelSpec(
            Path("draft-test.gguf"), arch="dflash", total_gib=1.46, context_length=1048576,
            is_dflash_draft=True, draft_block_size=16)
        self.cfg = dict(engine_kind="llamacpp", family="muse-glimmer", muse_context=262144,
                        args=["-m", str(self.main.path), "-md", str(self.draft.path),
                              "--spec-type", "draft-dflash2", "--spec-draft-sampling", "probabilistic",
                              "-np", "1", "-c", "32768"])

    def plan(self, gib, kv="bf16"):
        hw = tune.HardwareProfile(gpus=[tune.GpuDeviceInfo(0, "test", 8, 9, gib*1024, (gib-1)*1024)],
                                  ram_total_gib=64, ram_avail_gib=40, logical_cores=24)
        plan, report = tune.auto_tune_config(self.cfg, ROOT, hw=hw, model_spec=self.main, draft_spec=self.draft)
        args = plan["args"]
        self.assertEqual(args.count("-c"), 1)
        self.assertEqual(int(tune._get_arg(args, "-c")), report.max_context)
        self.assertEqual(plan["max_context"], report.max_context)
        self.assertEqual(tune._get_arg(args, "-np"), "1")
        self.assertEqual(tune._get_arg(args, "-ctk"), kv)
        self.assertEqual(tune._get_arg(args, "-ctv"), kv)
        self.assertIn("--no-context-shift", args)
        return plan

    def test_explicit_desktop_window(self):
        for n in (8192, 16384, 131072, 524288, 1048576):
            self.cfg["desktop_context"] = n
            self.assertEqual(self.plan(12)["max_context"], n)

    def test_spill(self):
        plan = self.plan(12)
        self.assertEqual(plan["max_context"], 262144)
        args = plan["args"]
        self.assertEqual(tune._get_arg(args, "-fit"), "on")
        self.assertEqual(tune._get_arg(args, "-ngl"), "auto")
        self.assertEqual(tune._get_arg(args, "--spec-ngram-mod-n-match"), "16")
        for flag in ("-ot", "-md", "--spec-draft-sampling"):
            self.assertNotIn(flag, args)

    def test_fast_256k(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            self.assertEqual(launcher._main(["muse", "256k", "fast"]), 0)
            with patch.dict(os.environ, launch.call_args.kwargs["extra_env"]):
                plan = self.plan(12, "q8_0")
                args = plan["args"]
                self.assertEqual(plan["max_context"], 262144)
                self.assertEqual(plan["muse_cpu_prefix"], 3)
                self.assertEqual(tune._get_arg(args, "-ngl"), "50")
                self.assertEqual(tune._get_arg(args, "-ub"), "128")
                self.assertNotIn("-md", args)
                self.assertNotIn("-fitt", args)
                self.assertIn("-md", self.plan(24)["args"])
                self.assertEqual(tune._get_arg(self.plan(8, "q8_0")["args"], "-ngl"), "auto")

    def test_fast_placement_follows_metadata(self):
        self.cfg["muse_fast_256k"] = True
        self.main = replace(self.main, swa_mask=[True, False, True, True] * 13)
        self.assertEqual(self.plan(12, "q8_0")["muse_cpu_prefix"], 1)
        self.main = replace(self.main, swa_mask=[False, True, True, True] * 13)
        self.assertEqual(tune._get_arg(self.plan(12, "q8_0")["args"], "-ngl"), "auto")
        self.cfg["muse_context"] = 65536
        self.assertEqual(self.plan(12)["max_context"], 65536)

    def test_large_gpu(self):
        plan = self.plan(24)
        self.assertEqual(plan["max_context"], 262144)
        self.assertIn("-md", plan["args"])
        plan["muse_elastic_kv"] = True
        self.assertEqual(WizzaLlamaCppBridge(plan, ROOT/"unused.log")._active_ctx, 262144)

    def test_shortcut(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            self.assertEqual(launcher._main(["muse", "32k"]), 0)
            with patch.dict(os.environ, launch.call_args.kwargs["extra_env"]):
                plan = self.plan(12)
                self.assertEqual(plan["max_context"], 32768)
                self.assertIn("-md", plan["args"])

    def test_64k_shortcut(self):
        for size in ("64k", "65536"):
            with self.subTest(size=size), patch.object(launcher, "_launch_mode", return_value=0) as launch:
                self.assertEqual(launcher._main(["muse", size]), 0)
                with patch.dict(os.environ, launch.call_args.kwargs["extra_env"]):
                    for gib in (12, 24):
                        self.assertEqual(self.plan(gib)["max_context"], 65536)

    def test_limit(self):
        self.draft = replace(self.draft, context_length=65536)
        self.assertNotIn("-md", self.plan(24)["args"])
        self.main = replace(self.main, context_length=65536)
        with self.assertRaisesRegex(ValueError, "GGUF limit"):
            self.plan(24)

    def test_prefill(self):
        e = WizzaLlamaCppBridge(self.plan(12), ROOT/"unused.log")
        e.loaded = True
        e.internal_port = 9001
        e._opener = Mock()
        objs = [
            dict(prompt_progress=dict(total=40000, processed=10500, cache=500, time_ms=20000),
                 choices=[dict(delta=dict(role="assistant", content=None))]),
            dict(choices=[dict(delta=dict(content="OK"))]),
            dict(usage=dict(prompt_tokens=40000, completion_tokens=1,
                            prompt_tokens_details=dict(cached_tokens=500))),
        ]
        e._opener.open.return_value = BytesIO(b"".join(
            b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs))
        stream = e.chat_stream([dict(role="user", content="test")], max_tokens=12, sampling={})
        self.assertEqual(next(stream)[0], "meta")
        req = json.loads(e._opener.open.call_args.args[0].data)
        self.assertTrue(req["return_progress"])
        live = e.model_state_snapshot()
        self.assertEqual(live["prompt_tokens"], 40000)
        self.assertEqual(live["prompt_read"], 10500)
        self.assertEqual(live["prefill_tok_s_mean"], 500)
        self.assertEqual(next(stream), ("content", "OK"))
        self.assertEqual(next(stream)[1]["prompt_tokens"], 40000)


if __name__ == "__main__":
    unittest.main()
