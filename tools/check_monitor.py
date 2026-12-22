"""Check the CMD monitor offline with synthetic log and telemetry records."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_monitor as monitor
from wizza_menu import Console


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.ui = Console(False)
        self.ui.keys = False
        self.data = dict(status="online", model="wizza/qwen4-test", max_context=262144,
                         hypercore=dict(requests_total=1, last_decode_tok_s=123.4),
                         model_state=dict(state="idle", requests=[dict(
                             prompt_total=12, output_tokens=50, decode_tok_s=123.4)]))

    def frame(self):
        return "\n".join(monitor.render(self.data, self.ui))

    def test_experts_and_kv_resize(self):
        parser = monitor.WizzaLogParser(Path("unused.log"))
        for line in ("wizza generate: loaded 17.34 GiB at 0.34 GiB/s",
                     "profile: 24576 ranked pairs, built for 3400 slots",
                     "expert cache 3400 slots, 5.76 GiB of VRAM",
                     "K/V grown to 16384 cells (0.21 GiB) (3305 of 3400 slots hold experts)"):
            parser._ingest(line)
        self.assertEqual(parser.state["expert_slots_active"], 3305)
        parser._ingest("K/V trimmed to 8192 cells; 95 slots back to the expert cache")
        self.data["hypercore"] = parser.state
        self.assertEqual(parser.state["expert_slots_active"], 3400)
        self.assertEqual(parser.state["expert_slots_total"], 24576)
        self.assertIn("17.34 GiB", self.frame())
        self.assertIn("5.76 GiB", self.frame())
        parser._ingest("[wizza] engine started: second session")
        self.assertNotIn("expert_host_gib", parser.state)

    def test_live_rate_never_uses_last_decode(self):
        self.assertIn("LAST", self.frame())
        self.data["model_state"].update(state="reading", tok_s=123.4)
        self.assertIn("Decode —", self.frame())
        self.data["model_state"].update(state="generating", phase="thinking", tok_s=98.6)
        self.assertIn("THINKING", self.frame())
        self.assertIn("LIVE", self.frame())
        self.assertIn("Decode 98.6 tok/s", self.frame())

    def test_no_stale_expert_data(self):
        self.data["hypercore"]["expert_slots_total"] = 10240
        with patch.object(monitor, "telemetry", return_value=self.data), \
             patch.object(monitor.WizzaLogParser, "poll",
                          return_value=dict(requests_total=12, expert_host_gib=17.34)):
            self.assertNotIn("expert_host_gib", monitor.snapshot({})["hypercore"])

    def test_small_viewport_keeps_history_and_clamps_on_resize(self):
        import os
        self.ui.keys = True
        screen = os.terminal_size((100, 22))
        frame = monitor.render(self.data, self.ui, *screen, scrollable=True)
        first, offset, end, room = monitor.viewport(frame, self.ui, screen, -1)
        self.assertEqual(offset, 0)
        self.assertGreater(end, 0)
        self.assertIn("MODEL STATE", "\n".join(first))
        last, offset, _, _ = monitor.viewport(frame, self.ui, screen, end+1)
        self.assertEqual(offset, end)
        self.assertIn("RECENT REQUESTS", "\n".join(last))
        self.assertEqual(len(last), room + 1)
        _, offset, end, _ = monitor.viewport(frame, self.ui, os.terminal_size((100, 75)), offset)
        self.assertEqual((offset, end), (0, 0))

    def test_missing_telemetry_and_small_windows(self):
        self.ui.keys = True
        self.assertIn("Unavailable", self.frame())
        for width in (32, 50, 80, 120):
            lines = monitor.render(self.data, self.ui, width, 24, paused=True)
            self.assertLess(max(map(len, lines)), width)
            self.assertIn("PAUSED", lines[0])
        self.data = dict(status="offline")
        self.assertIn("Start a model", self.frame())
        self.assertNotIn("Decode", self.frame())


if __name__ == "__main__":
    unittest.main()
