"""CPU-only regression tests for native phase reporting and draft hints."""
from pathlib import Path
from types import SimpleNamespace
import array
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'server'))
from wizza_phases import CodeRows, PhaseMeter, draft_keys, language
from wizza_engine import WizzaEngineBridge


class Tests(unittest.TestCase):
    def test_delimiters_and_prefill(self):
        m = PhaseMeter(True, 11, {12})
        m.start(1, True)
        for token, t in [(1, 5), (2, 5.1), (11, 5.2), (4, 5.5), (5, 5.7), (12, 9)]:
            m.token(token, t)
        self.assertEqual(m.snapshot(), dict(thinking_tokens=2, answer_tokens=2, thinking_tok_s=10,
                                             answer_tok_s=5, first_answer_s=4.5))

    def test_recovery(self):
        m = PhaseMeter(True, 11)
        m.start(1, True)
        m.token(3, 2)
        m.token(4, 2.1)
        self.assertIsNone(m.snapshot()['first_answer_s'])
        m.start(5, False)
        m.token(5, 6)
        m.token(6, 6.001)
        self.assertEqual(m.snapshot()['first_answer_s'], 5)
        self.assertIsNone(m.snapshot()['answer_tok_s'])
        self.assertEqual(m.snapshot()['thinking_tok_s'], 10)

    def test_recovery_joins_only_its_own_passes(self):
        from collections import deque
        history = deque(maxlen=6)
        m = PhaseMeter(True, 11)
        m.start(2, True)
        first = dict(prompt_total=120, prompt_tokens=120, prompt_read=120, reused=0,
                     prompt_ms=482.0, output_tokens=100, first_engine_token_s=.5,
                     reasoning_recoveries=0)
        m.finish_pass(first, 1000, 3.5, history)
        other = dict(first)
        history.appendleft(other)
        m.start(4, False)
        resumed = dict(first, prompt_total=223, reused=219, prompt_read=4, output_tokens=50,
                       first_engine_token_s=.041)
        m.finish_pass(resumed, 250, 4.3, history)
        self.assertEqual(len(history), 2)
        self.assertIs(history[1], other)
        self.assertEqual(history[0], dict(first, decode_ms=1250, output_tokens=150,
                                          decode_tok_s=120, duration_s=2.3, reasoning_recoveries=1))

    def test_language(self):
        for prompt, expected in [('Hello', None), ('postal code', None), ('เขียนโค้ด', 'common'),
                                 ('C++ vector', 'native'), ('React component', 'web'), ('use unittest', 'python')]:
            self.assertEqual(language(prompt), expected)

    def test_bridge(self):
        bridge = WizzaEngineBridge({'exe':'unused'}, Path('unused'))
        bridge.proc = SimpleNamespace(poll=lambda: None)
        bridge.loaded = bridge.phase_supported = True
        sent = []
        bridge._send_line = sent.append
        for line in ['T 7', 'T 11', 'T 5', 'DONE 3 1 10 25 stop 0 0 0']:
            bridge._lines.put(line)
        req = bridge.generate([31], 10, {}, prompt_tail_text='Python', thinking_on=True,
                              meter=PhaseMeter(True, 11))
        with patch.dict(os.environ, WIZZA_DF2_PHASE='1'):
            self.assertEqual(next(req), 7)
            self.assertEqual(bridge.model_state_snapshot()['phase'], 'thinking')
            self.assertEqual(next(req), 11)
            self.assertEqual(bridge.model_state_snapshot()['phase'], 'answering')
            self.assertEqual(list(req), [5])
        self.assertIn('wz_end=11 wz_code=1', sent[0])
        last = bridge.model_state_snapshot()['requests'][0]
        self.assertEqual((last['thinking_tokens'], last['answer_tokens']), (1,1))

    def test_limits_and_compatibility(self):
        fake = SimpleNamespace(vocab_size=1000, special_tokens={'eos': 8},
                               encode=lambda word, **kwargs: [1,8,9,10,10])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'draft.bin'
            path.write_bytes(array.array('i', [1,2,3]).tobytes())
            bank = CodeRows(fake, path)
        e = SimpleNamespace(phase_supported=True, code_rows=bank,
                            env_cfg={'WIZZA_DF2_PHASE':'1', 'WIZZA_DF2_CODE_ROWS':'1'})
        self.assertEqual(draft_keys(e, 'Write Python', True, 11, None), ' wz_end=11 wz_code=1 wz_rows=9,10')
        self.assertEqual(draft_keys(e, 'Hi', False, 11, None), '')
        self.assertEqual(draft_keys(e, 'Python', True, 11, 'mtp'), '')
        e.env_cfg.update(WIZZA_DF2_PHASE='0', WIZZA_DF2_CODE_ROWS='0')
        self.assertEqual(draft_keys(e, 'Python', True, 11, None), '')
        e.phase_supported = False
        self.assertEqual(draft_keys(e, 'Python', True, 11, None), '')


if __name__ == '__main__':
    unittest.main()
