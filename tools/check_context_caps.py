"""Check explicit context choices without starting a model or touching user settings."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from wizza_server import apply_context_cap


class ContextCaps(unittest.TestCase):
    def setUp(self):
        self.report = SimpleNamespace(max_context=131072, changes=[])
        self.cfg = {"args": ["--native", "example.gguf", "--kv-grow",
                             "--max-context", "131072", "--vram-reserve-mib", "704"]}

    @patch("wizza_router.inspect_gguf")
    def test_flash_uses_real_limit(self, inspect):
        inspect.return_value = SimpleNamespace(arch="qwen4exp", block_count=48, context_length=262144)
        self.cfg["exe"] = "bin/wizza-flashnext-allbits.exe"
        apply_context_cap(self.cfg, self.report, 262144)
        self.assertEqual(self.report.max_context, 262144)
        with self.assertRaises(ValueError):
            apply_context_cap(self.cfg, self.report, 1048576)

    def test_llama_plan_must_match(self):
        for family in ("nemochonk", "muse-glimmer"):
            self.report.max_context = 1048576
            cfg = dict(engine_kind="llamacpp", family=family, args=["-c", "1048576"],
                       max_context=1048576, desktop_context=1048576)
            apply_context_cap(cfg, self.report, 1048576)
            self.assertEqual(cfg["args"], ["-c", "1048576"])
            cfg["args"][1] = "131072"
            with self.assertRaises(ValueError):
                apply_context_cap(cfg, self.report, 1048576)

    def test_auto_and_standard_caps_respect_plan(self):
        before = self.cfg["args"].copy()
        for cap in (None, 262144):
            apply_context_cap(self.cfg, self.report, cap)
            self.assertEqual(self.cfg["args"], before)
        apply_context_cap(self.cfg, self.report, 32768)
        self.assertEqual(self.report.max_context, 32768)
        self.assertIn("--kv-grow", self.cfg["args"])

    @patch("wizza_router.inspect_gguf")
    def test_extended_kv_and_argument_order(self, inspect):
        inspect.return_value = SimpleNamespace(arch="qwen4exp", block_count=40, context_length=1048576)
        for cap in (524288, 1048576):
            apply_context_cap(self.cfg, self.report, cap)
            args = self.cfg["args"]
            self.assertEqual(args[args.index("--max-context")+1], str(cap))
            self.assertEqual(args[args.index("--vram-reserve-mib")+1], "704")
            self.assertEqual(args.count("--kv-resident"), 1)
            self.assertNotIn("--kv-grow", args)
            self.assertEqual(self.report.max_context, cap)

    @patch("wizza_router.inspect_gguf")
    def test_reject_incompatible_models_without_modifying_args(self, inspect):
        before = self.cfg["args"].copy()
        for arch, blocks, length in (("qwen4exp", 40, 524288), ("qwen4exp", 32, 1048576),
                                     ("other", 40, 1048576)):
            inspect.return_value = SimpleNamespace(arch=arch, block_count=blocks, context_length=length)
            with self.assertRaises(ValueError):
                apply_context_cap(self.cfg, self.report, 1048576)
            self.assertEqual(self.cfg["args"], before)


if __name__ == "__main__":
    unittest.main()
