"""Exercise Muse startup and BF16 KV growth without a CUDA allocation."""
from io import BytesIO
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import Mock, patch
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from wizza_engine import WizzaLlamaCppBridge, EngineError


def response(**kw):
    return BytesIO(json.dumps(kw).encode())


class MuseStartup(TestCase):
    def setUp(self):
        cfg = dict(args=["-c","32768","-np","1"], max_context=32768, family="muse-glimmer")
        cfg.update(muse_elastic_kv=True, muse_start_probe=True)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        profile = Path(tmp.name) / "speeds.json"
        profile.write_text("[[620, 66]]")
        cfg["muse_probe_profile"] = str(profile)
        self.engine = e = WizzaLlamaCppBridge(cfg, ROOT/"unused.log")
        e.internal_port = 9999
        e._opener = Mock()
        e._start_once = Mock()
        e.stop = Mock()
        self.assertEqual(e._active_ctx, 16384)
        self.assertEqual(e.max_context, 32768)

    def test_cold_gpu_learns_own_rates(self):
        e = self.engine
        Path(e.cfg["muse_probe_profile"]).unlink()
        self.assertFalse(e._muse_probe_baseline(90, 15))
        self.assertFalse(e._muse_probe_baseline(92, 13))
        self.assertTrue(e._muse_probe_baseline(30, 5))

    def test_exact_boundary(self):
        e = self.engine
        e._opener.open.side_effect = [response(input_tokens=15328), response(input_tokens=15329)]
        e._ensure_muse_context(b"{}", 1024)
        e.stop.assert_not_called()
        e._ensure_muse_context(b"{}", 1024)
        self.assertEqual(e._active_ctx, 32768)
        e._ensure_muse_context(b"{}", 21000)
        e.stop.assert_called_once()
        e._start_once.assert_called_once()
        self.assertEqual(e._opener.open.call_count, 2)

    def test_tokenizer_failure(self):
        e = self.engine
        e._opener.open.side_effect = OSError()
        e._ensure_muse_context(b"{}", 1)
        self.assertEqual(e._active_ctx, 32768)

    def test_restore_and_raise_when_growth_fails(self):
        e = self.engine
        e._start_once.side_effect = [EngineError("out of memory"), None]
        with self.assertRaises(EngineError):
            e._ensure_muse_context(b"{}", 17000)
        self.assertTrue(e.loaded)
        self.assertEqual(e._active_ctx, 16384)
        self.assertEqual(e._start_once.call_count, 2)

    def test_slow_twice_then_ok(self):
        e = self.engine
        e._opener.open.side_effect = [response(timings=dict(prompt_per_second=pf, predicted_per_second=tg))
                                      for pf, tg in [(90,18),(80,19),(640,77)]]
        with patch("wizza_engine.time.sleep"):
            e.start()
        self.assertTrue(e.loaded)
        e.stop.assert_called_once()
        self.assertEqual(e._start_once.call_count, 2)

    def test_no_retry_loop(self):
        e = self.engine
        e._muse_probe_slow = Mock(return_value=True)
        with patch("wizza_engine.time.sleep"):
            e.start()
        self.assertEqual(e._start_once.call_count, 2)

    def test_no_reload_for_single_cold_sample(self):
        e = self.engine
        e._opener.open.side_effect = [response(timings=dict(prompt_per_second=pf, predicted_per_second=tg))
                                      for pf, tg in [(105,9),(650,88)]]
        e.start()
        e.stop.assert_not_called()

    def test_stock_passthrough(self):
        e = WizzaLlamaCppBridge(dict(args=["-c","32768","-np","1"]), ROOT/"unused.log")
        self.assertEqual(e._active_ctx,32768)
        e._start_once = Mock()
        e._opener = Mock()
        e.start()
        e._ensure_muse_context(b"{}", 1)
        e._opener.open.assert_not_called()


if __name__ == "__main__":
    main()
