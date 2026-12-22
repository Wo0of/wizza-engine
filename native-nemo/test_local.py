"""Local launcher regression tests. Run with Python from the Wizza tree."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import wizza_autotune as tune
import wizza_launcher as launcher
from wizza_engine import WizzaLlamaCppBridge


class NemoLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "config/wizza-mistral5-nano.json"
        cls.raw = json.loads(cls.path.read_bytes())
        target = ROOT / cls.raw["args"][1]
        if not target.is_file() or not (ROOT / "bin/nemo-dflash2-sm89/wizza-gguf.exe").is_file():
            raise unittest.SkipTest("Needs the local Nemo IQ2_XXS + DFlash2 runtime")
        cls.spec = tune.inspect_gguf_spec(target)

    def setUp(self):
        self.hw = tune.HardwareProfile(
            gpus=[tune.GpuDeviceInfo(0, "RTX 4070 SUPER", 8, 9, 12282, 10900)],
            ram_total_gib=63.1, ram_avail_gib=44, physical_cores=12, logical_cores=24,
        )

    def config(self, flag="1"):
        with patch.dict(os.environ, WIZZA_NEMO_DFLASH2=flag, WIZZA_AUTOTUNE="1"):
            return tune.auto_tune_config(self.raw, ROOT, self.path, hw=self.hw, model_spec=self.spec)[0]

    def test_existing_profile(self):
        cfg = self.config("0")
        self.assertEqual(cfg["args"], self.raw["args"])
        self.assertEqual(cfg["exe"], self.raw["exe"])

    def test_cache_and_worker(self):
        for free, budget in [(10900, 2560), (10240, 1984), (9472, 1216)]:
            self.hw.gpus[0].vram_free_mib = free
            cfg = self.config()
            bridge = WizzaLlamaCppBridge(cfg, ROOT / "logs/dry.log")
            args = bridge._resolve_args()
            self.assertEqual(bridge._moe_cache_mib, budget)
            self.assertNotIn("--moe-cache-fit", args)
            self.assertIn("draft-dflash2", args)
            self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "4")
            self.assertNotIn("--spec-ngram-mod-n-match", args)
            self.assertTrue(Path(args[args.index("-md") + 1]).is_file())
            hybrid = self.config("hybrid")["args"]
            self.assertIn("ngram-mod,draft-dflash2", hybrid)
            self.assertEqual(hybrid[hybrid.index("--spec-ngram-mod-n-match") + 1], "16")
            self.assertEqual(hybrid[hybrid.index("--spec-draft-n-max") + 1], "7")
            self.assertEqual(cfg["env"]["WIZZA_NC_GATE"], "1")
            self.assertIn("TensorFold", bridge.telemetry_overlay()["mtp_format"])

    def test_unsupported(self):
        gpu = self.hw.gpus[0]
        gpu.vram_free_mib = 8100
        with self.assertRaisesRegex(ValueError, "VRAM"):
            self.config()
        gpu.cc_minor = 6
        with self.assertRaisesRegex(ValueError, "SM89"):
            self.config()

    def test_opt_in(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as launch:
            launcher._main(["nemo", "dflash2", "--port", "8124"])
            self.assertEqual(launch.call_args.kwargs["extra_env"], {"WIZZA_NEMO_DFLASH2": "1"})
            self.assertEqual(launch.call_args.kwargs["extra_args"], ["--port", "8124"])
            launcher._main(["nemo", "dflash2", "hybrid", "--port", "8124"])
            self.assertEqual(launch.call_args.kwargs["extra_env"], {"WIZZA_NEMO_DFLASH2": "hybrid"})
            self.assertEqual(launch.call_args.kwargs["extra_args"], ["--port", "8124"])
            launcher._main(["nemo"])
            self.assertNotIn("extra_env", launch.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
