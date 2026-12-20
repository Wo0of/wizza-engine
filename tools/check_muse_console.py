"""Muse console regression checks. No model files or GPU required."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_launcher as launcher
import wizza_server as server
from wizza_console import MuseBoot, draft_label, dense_label
from wizza_engine import WizzaLlamaCppBridge


class MuseConsole(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(family="muse-glimmer", model_name="wizza/muse", engine_kind="llamacpp",
                        native_dense_v2=True, max_context=32768, env={"WIZZA_MUSE_ADAPT": "1"},
                        args=["-m","main.gguf","-md","draft.gguf","--spec-type","draft-dflash2",
                              "--spec-draft-n-max","15","-ctk","bf16","-ot",r"token_embd\.weight=CPU"])

    def test_banner_matches_without_ansi(self):
        views = []
        for color in (True, False):
            with redirect_stdout(io.StringIO()) as output:
                server._print_wizza_logo(color)
                server._print_wizza_banner(Path("muse.json"), self.cfg, "localhost", 8090, color)
            views.append(re.sub(r"\x1b\[[0-9;]+m", "", output.getvalue()))
        self.assertEqual(*views)
        for text in ("Dense v2","DFlash2","CPU embeddings","BF16","MUSE GLIMMER"):
            self.assertIn(text, views[0])
        for text in ("MoE","HYPERCORE","Universal GGUF","Zero CPU Offload"):
            self.assertNotIn(text, views[0])

    def test_event_order(self):
        boot = MuseBoot(self.cfg, 16384)
        with redirect_stdout(io.StringIO()) as output:
            boot.emit(1)
            for line in ("load_model: loading model 'main.gguf'", "n_threads = 8", "n_ctx_slot = 16384",
                         "loading draft model 'draft.gguf'", "loading draft model 'draft.gguf'",
                         "common_speculative_impl_draft_dflash: adding speculative implementation",
                         "server_run_i: model loaded", "server_run_i: model loaded"):
                boot.observe(line, 3)
        self.assertEqual(re.findall(r"boot (\d)/6", output.getvalue()), list("123456"))
        self.assertIn("16,384 active / 32,768 max", output.getvalue())

    def test_fallback_without_draft(self):
        cfg = dict(self.cfg, args=["-m","main.gguf"], native_dense_v2=False, env={})
        self.assertEqual(draft_label(cfg), "Off")
        self.assertNotIn("v2", dense_label(cfg))
        with redirect_stdout(io.StringIO()) as output:
            boot = MuseBoot(cfg, 32768)
            boot.emit(1)
            boot.observe("server_run_i: model loaded", 3)
        self.assertNotIn("DFlash", output.getvalue())
        self.assertIn("boot 6/6", output.getvalue())
        overlay = WizzaLlamaCppBridge(cfg, ROOT/"unused.log").telemetry_overlay()
        self.assertEqual(overlay["expert_slots_total"], 0)
        self.assertNotIn("MoE", overlay["prompt_kernels_line"])

    def test_check_does_not_launch_or_stop(self):
        with patch.object(launcher,"_stop_engine") as stop, patch.object(launcher,"_launch_mode") as run, \
                patch.object(launcher,"build_auto_config",side_effect=FileNotFoundError("missing")), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(launcher._main(["muse","check"]),1)
            stop.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
