"""Offline tests for RTX decode selection. No model or CUDA device required."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import wizza_autotune as auto
import wizza_decode_tune as tune


def rows(ms, token='a'):
    return [dict(ms=x, digest=token * 64) for x in (ms if isinstance(ms, list) else [ms]*3)]


class AdaptiveTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.gpu = auto.GpuDeviceInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 8, 9, 12288, 10800)
        hw = auto.HardwareProfile(gpus=[self.gpu], physical_cores=12, l3_cores=6)
        self.report = SimpleNamespace(hardware=hw, enabled=True, preset_kind='focus',
            primary_gpu_index=0, multi_gpu_indices=[], pool_workers=5, calibration='hardware plan',
            changes=[], warnings=[])
        self.raw = dict(_auto_ada=True, args=[])
        self.cfg = dict(exe='bin/wizza-engine-allbits.exe', env={}, tokenizer='pack/tokenizer',
                        args=['--pool-workers','5','--native','test.gguf','--pack','pack',
                              '--draft','dflash2','--draft-model','df.pack','--max-context','262144',
                              '--kv','int8','--spec','8','--draft-cap','8','--expert-cache','2800'])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for f in ('native_experts.txt','index.txt','dense.bin','tokenizer/tokenizer.json'):
            dst = self.root / 'pack' / f
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(b'test')

    def options(self):
        return tune._options(self.cfg,self.raw,self.report)

    def test_rtx_families(self):
        for name, cc, vram in [('2060',75,6144),('3060 Laptop',86,6144),('4090',89,24576),
                               ('5090',120,32768),('A6000',86,49152),('PRO 6000',120,98304)]:
            with self.subTest(name=name):
                self.gpu.name = 'NVIDIA RTX '+name
                self.gpu.cc_major,self.gpu.cc_minor = divmod(cc,10)
                self.gpu.vram_total_mib,self.gpu.vram_free_mib = vram,int(vram*.89)
                self.assertIn('pool',self.options())

    def test_native_planner_matrix(self):
        from check_rtx import RTX, card, hardware
        fixture = RTX('test_matrix')
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        raw = copy.deepcopy(fixture.cfg)
        raw['_auto_ada'] = True
        raw['exe'] = 'bin/wizza-engine-direct.exe'
        # Auto Pack drops the static preset's explicit worker overrides.
        for flag in ('--host-core', '--pool-workers', '--spec-min-p'):
            if flag in raw['args']:
                pos = raw['args'].index(flag)
                del raw['args'][pos:pos + 2]
        for cc in (75, 86, 89, 120):
            for size in (6, 8, 12, 16, 24, 32, 48):
                with self.subTest(cc=cc, size=size):
                    gpu = card(cc=cc, size=size)
                    gpu.name = f'NVIDIA GeForce RTX sm{cc}'
                    cfg, report = auto.auto_tune_config(raw, fixture.root, hw=hardware(gpu))
                    names = tune._options(cfg, raw, report)
                    self.assertIn('pool', names)
                    self.assertIn('fine', names)
                    self.assertEqual('cache' in names, cc == 89)
                    for name in names:
                        plan = tune.variant(cfg, name)
                        self.assertEqual(plan['args'][:len(cfg['args'])], cfg['args'])
                        self.assertEqual(plan['exe'], cfg['exe'])

    def test_manual_controls(self):
        for flag in ('--pool-cores','--pool-tasks','--host-core','--pool-workers','--deterministic'):
            with self.subTest(flag=flag):
                with patch.dict(self.raw,args=[flag,'3']),patch.dict(self.cfg,args=self.cfg['args']+[flag,'3']):
                    self.assertFalse(self.options())
        for var in ('WIZZA_ADAPTIVE_DECODE','WIZZA_CALIBRATION','WIZZA_RTX_MODE','WIZZA_POOL_CORES'):
            with patch.dict(os.environ,{var:'0'}):
                self.assertFalse(self.options())

    def test_cache_hints_respect_device_defaults(self):
        self.assertNotIn('cache',self.options())
        self.cfg['env']['WIZZA_L2_PF']='1'
        self.assertIn('cache',self.options())
        self.assertEqual(tune.variant(self.cfg,'cache')['env']['WIZZA_L2_PF_MIB'],'24')
        for key in ('WIZZA_L2_PF','WIZZA_L2_PF_BLOCKS','WIZZA_L2_PF_MIB'):
            with patch.dict(os.environ,{key:'0'}):
                self.assertNotIn('cache',self.options())

    def test_pressure_and_ineligible(self):
        for key,value in [('enabled',False),('preset_kind','turbo'),('calibration','measured'),
                          ('multi_gpu_indices',[0,1]),('pool_workers',1)]:
            with patch.object(self.report,key,value):
                self.assertFalse(self.options())
        for key,value in [('vram_free_mib',2000),('name','NVIDIA GTX 1080')]:
            with patch.object(self.gpu,key,value):
                self.assertFalse(self.options())

    def test_never_alter_sampling_or_precision(self):
        before = copy.deepcopy(self.cfg)
        for name in self.options():
            plan = tune.variant(self.cfg,name)
            self.assertEqual(plan['args'][:len(before['args'])],before['args'])
            self.assertIn(plan['args'][len(before['args']):],([],['--pool-tasks','12'],['--pool-tasks','24']))
            self.assertTrue(set(plan['env']) <= {'WIZZA_L2_PF_MIB'})
            self.assertEqual(self.cfg,before)

    def test_require_both_trials_and_each_token(self):
        fast = dict(stock=rows(100),pool=rows(94))
        self.assertEqual(tune.choose([fast,fast],['pool']),'pool')
        for bad in [rows(103),rows(90,'b'),rows(0),rows(float('nan')),rows(88)[:2],
                    rows([116,70,70]),rows([108,108,70])]:
            self.assertEqual(tune.choose([fast,dict(stock=rows(100),pool=bad)],['pool']),'stock')
        self.assertEqual(tune.choose([fast,{}],['pool']),'stock')
        close = dict(stock=rows(100),pool=rows(99))
        self.assertEqual(tune.choose([close,close],['pool']),'stock')

    def test_reverse_order_confirmation(self):
        calls=[]
        def run(name,seed):
            calls.append((name, seed))
            return rows(90 if name=='pool' else 100)
        trials=tune.calibrate(['pool'],run)
        self.assertEqual(calls,[('stock',42),('pool',42),('pool',73),('stock',73)])
        self.assertEqual(tune.choose(trials,['pool']),'pool')

    def test_cache_fingerprint(self):
        def key():
            return tune._cache_path(self.cfg,self.report,self.root,self.options())
        path=key()
        with patch.dict(os.environ, {'WIZZA_DIR':'root', 'WIZZA_PY':'python.exe', 'WIZZA_COLOR':'1'}):
            self.assertEqual(path,key())
        with patch.dict(os.environ, {'WIZZA_SPEC_COST':'1'}):
            self.assertNotEqual(path,key())
        with patch.object(self.gpu,'name','NVIDIA RTX 4070'):
            self.assertNotEqual(path,key())
        (self.root/'pack/index.txt').write_bytes(b'new pack')
        self.assertNotEqual(path,key())

    def test_cached_selection_and_bad_cache(self):
        def start():
            return tune.tune(self.cfg,self.raw,self.report,self.root,lambda _:None)
        names=self.options()
        path=tune._cache_path(self.cfg,self.report,self.root,names)
        pair={name:rows(93 if name=='pool' else 100) for name in ['stock',*names]}
        tune._write(path,dict(key=path.stem,trials=[pair,pair]))
        with patch.object(tune,'measure',side_effect=AssertionError('cache miss')):
            self.assertIn('--pool-tasks',start()['args'])
            path.write_bytes(b'{bad')
            self.assertIs(start(),self.cfg)
            self.assertTrue(self.report.warnings)


    def test_synthetic_measurements_and_cache_reuse(self):
        def start():
            return tune.tune(self.cfg, self.raw, self.report, self.root, lambda _: None)
        with patch('wizza_tokenizer.WizzaTokenizer', return_value=object()), patch.object(tune, 'measure') as m:
            m.side_effect = lambda cfg, *args: rows(95 if '--pool-tasks' in cfg['args'] else 100)
            chosen = start()
            self.assertIn('--pool-tasks',chosen['args'])
            calls = m.call_count
            self.assertEqual(calls, len(self.options())+3)
            self.assertEqual(chosen, start())
            self.assertEqual(calls, m.call_count)
            tune.record_load_failure(chosen,self.report)
            self.assertIs(start(),self.cfg)
            self.assertEqual(calls,m.call_count)

    def test_timing_noise_or_different_output_never_wins(self):
        bad = dict(stock=rows(100), pool=rows(99))
        self.assertEqual(tune.choose([bad,bad],self.options()),'stock')
        def changed(name,seed):
            return rows(100 if name=='stock' else 90,'b' if name!='stock' and seed==73 else 'a')
        self.assertEqual(tune.choose(tune.calibrate(['pool'],changed),self.options()),'stock')

    def test_probe_error(self):
        with patch('wizza_tokenizer.WizzaTokenizer', return_value=object()), patch.object(
                tune, 'measure',side_effect=TimeoutError('probe timed out')):
            self.assertIs(tune.tune(self.cfg,self.raw,self.report,self.root,lambda _:None),self.cfg)
        self.assertTrue(self.report.warnings)
        self.assertFalse(list(self.root.rglob("decode-*.json")))


if __name__=='__main__':
    unittest.main()
