"""Run with python tools/check_autotune.py. No CUDA or model files required."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_calibration as bench


def card(cc=89, size=12, free=None, index=0):
    return tune.GpuDeviceInfo(index, "test-sm%d" % cc, cc//10, cc%10,
                              size*1024, (size-1 if free is None else free)*1024)


def hardware(*gpus, cores=12, avail=46):
    return tune.HardwareProfile(gpus=list(gpus), ram_total_gib=64, ram_avail_gib=avail,
                                logical_cores=cores*2, physical_cores=cores)


class Planner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ('WIZZA_AUTOTUNE', 'WIZZA_CALIBRATION', 'CUDA_VISIBLE_DEVICES'):
            os.environ.pop(k, None)
        self.profile = ROOT/'config/wizza-qwen4-focus.json'
        self.cfg = json.loads(self.profile.read_text(encoding='utf-8-sig'))

    def plan(self, hw):
        return tune.auto_tune_config(self.cfg, self.root, self.profile, hw,
                                     hc_vram_need_gib=27, hc_ram_need_gib=35)

    def test_conversion_name_and_qwen4_expert_layout(self):
        for i, (name, gate, up) in enumerate([("Conversion Input", 12, 13), ("Custom model", 12, 12)]):
            file = self.root / f"test-{i}.gguf"
            file.touch()
            meta = {"general.name": name, "general.base_model.0.name": "Qwen4 35B A3B",
                    "general.architecture": "qwen4exp", "qwen4exp.block_count": 40}
            tensors = [("blk.2.ffn_gate_exps.weight", gate, 100), ("blk.2.ffn_up_exps.weight", up, 100)]
            with patch.object(tune, "_scan_shard_tensors", return_value=(meta, len(tensors), tensors)):
                spec = tune.inspect_gguf_spec(file)
            self.assertEqual(spec.name, "Qwen4 35B A3B" if i == 0 else name)
            self.assertEqual(spec.mixed_expert_gate_up, gate != up)

    def test_measure_ple_once(self):
        main, sidecar = self.root / "model.gguf", self.root / "table.ple"
        main.touch()
        sidecar.touch()
        with patch.object(Path, "stat", autospec=True, side_effect=lambda p, **kw:
                          os.stat_result((0o100644, 1 if p == main else 2, 1, 1, 0, 0, 2**30, 0, 0, 0))):
            for ple, expected in [(main, 1), (sidecar, 2)]:
                args = ["--native", str(main), "--ple-gguf", str(ple)]
                self.assertEqual(tune._measure_hypercore_sizes(args, self.root)[1], expected)

    def test_flashnext_measured_and_fallback(self):
        self.profile = ROOT / 'config/wizza-qwen38-flashnext.json'
        self.cfg = json.loads(self.profile.read_text('utf-8-sig'))
        hw = hardware(card())
        initial, plan = self.plan(hw)
        self.assertEqual(plan.calibration, 'hardware plan')
        cache = bench.cache_file(initial, hw, hw.gpus[0], self.root)
        for choice, profile in [((6, False), 'focus'), ((9, False), bench.FLASH_PROFILE),
                                ((6, True), bench.FLASH_PROFILE)]:
            bench.save_result(cache, choice, [], profile=profile)
            cfg, plan = self.plan(hw)
            self.assertEqual(plan.calibration, 'ignored')
            self.assertEqual(initial, cfg)
        bench.save_result(cache, (6, False), [], profile=bench.FLASH_PROFILE)
        cfg, plan = self.plan(hw)
        self.assertEqual(plan.calibration, 'measured')
        self.assertEqual(plan.pool_workers, 6)
        self.assertEqual(cfg['args'][cfg['args'].index('--spec')+1], '8')
        self.assertEqual(self.plan(hardware(card(), cores=6))[1].calibration, 'unavailable')
        self.assertNotEqual(self.plan(hardware(card(120, 16)))[1].calibration, 'measured')
        os.environ['WIZZA_CALIBRATION'] = '0'
        self.assertEqual(self.plan(hw)[0], initial)

    def test_flashnext_measurement_follows_only_identical_assets(self):
        cfg = json.loads((ROOT / "config/wizza-qwen38-flashnext.json").read_bytes())
        moved = copy.deepcopy(cfg)
        hw = hardware(card())
        paths = []
        for flag in ("--draft-model", "--expert-profile", "--mtp-draft-vocab"):
            i = cfg["args"].index(flag) + 1
            moved["args"][i] = cfg["args"][i].replace("qwen38-flashnext-iq2-xs/", "_shared/qwen38-flashnext/")
            for recipe in (cfg, moved):
                p = self.root / recipe["args"][i]
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(flag.encode())
            paths.append(p)
        old = bench.cache_file(cfg, hw, hw.gpus[0], self.root)
        bench.save_result(old, (6, False), [], profile=bench.FLASH_PROFILE)
        def apply():
            return bench.apply_calibration(copy.deepcopy(moved), hw, hw.gpus[0], self.root, [], [], flash=True)
        paths[-1].write_bytes(b"changed")
        self.assertNotEqual(apply(), "measured")
        paths[-1].write_bytes(b"--mtp-draft-vocab")
        self.assertEqual(apply(), "measured")

    def test_focus_l3_worker_limit(self):
        hw = hardware(card())
        hw.cpu_brand = 'AMD Ryzen'
        hw.l3_cores = 6
        cfg, plan = self.plan(hw)
        self.assertEqual(plan.pool_workers, 6)
        self.assertEqual(tune._get_arg(cfg['args'], '--pool-workers'), '6')
        hw.l3_cores = 0
        self.assertGreaterEqual(self.plan(hw)[1].pool_workers, 6)

    def test_matrix(self):
        count = 0
        for profile in sorted((ROOT/'config').glob('wizza-qwen*.json')):
            self.profile = profile
            self.cfg = json.loads(profile.read_text(encoding='utf-8-sig'))
            original = copy.deepcopy(self.cfg)
            for cc, size in [(75,6),(75,8),(80,40),(86,8),(86,12),(87,32),(89,8),
                             (89,12),(89,16),(89,24),(90,80),(100,180),(103,180),
                             (120,16),(120,32),(121,128)]:
                for cores,avail in [(4,8),(8,24),(12,44),(32,56)]:
                    with self.subTest(profile=profile, cc=cc, cores=cores, size=size):
                        cfg, report = self.plan(hardware(card(cc,size), cores=cores,avail=avail))
                        self.assertEqual(self.cfg, original)
                        self.assertEqual(report.primary_gpu_index,0)
                        self.assertTrue(report.enabled)
                        self.assertEqual(report.to_dict()['physical_cores'], cores)
                        self.assertLessEqual(report.pool_workers or 1, cores)
                        args = cfg['args']
                        for flag in ['--prefill','--max-context','--kv','--vram-reserve-mib']:
                            self.assertEqual(args.count(flag),1)
                        if cc < 100:
                            self.assertNotIn('WIZZA_PREFILL_NVFP4',cfg['env'])
                        if cc == 75:
                            self.assertNotIn('WIZZA_GDN_TC',cfg['env'])
                        if report.preset_kind=='focus':
                            for key in ['WIZZA_ROUTE_PRIOR','WIZZA_TOPP_ENERGY','WIZZA_TOPP_COALESCE']:
                                self.assertEqual(float(cfg['env'].get(key,0)),0)
                        count+=1
        self.assertGreaterEqual(count,320)
        print(f"Validated {count} synthetic hardware/profile combinations")

    def test_busy_and_sparse_devices(self):
        hw=hardware(card(120,24,1,0), card(86,12,11,4), card(89,8,7,7))
        cfg,r=self.plan(hw)
        self.assertEqual(r.primary_gpu_index,4)
        self.assertEqual(r.multi_gpu_indices,[7])
        self.assertEqual(r.to_dict()['gpu_name'],'test-sm86')
        self.assertEqual(tune._get_arg(cfg['args'],'--gpu'),'4,7')
        self.cfg['multi_gpu']=False
        self.assertEqual(tune._get_arg(self.plan(hw)[0]['args'],'--gpu'),'4')
        os.environ['CUDA_VISIBLE_DEVICES']='7'
        cfg,r=self.plan(hw)
        self.assertEqual(r.primary_gpu_index,7)
        self.assertNotIn('--gpu',cfg['args'])
        os.environ['CUDA_VISIBLE_DEVICES']='GPU-unknown'
        self.assertFalse(self.plan(hw)[1].enabled)

    def test_pressure(self):
        cfg,r=self.plan(hardware(card(89,12,6),cores=4,avail=8))
        self.assertIn('Compact',r.vram_tier)
        self.assertEqual(r.kv_mode,'int8')
        self.assertEqual(r.conv_cache_mib,0)
        self.assertEqual(r.pool_workers,3)
        self.assertEqual(r.ple_io,'direct')
        self.assertTrue(r.warnings)

    def test_unknown_manual_and_missing(self):
        for cc in [61,70,130]:
            cfg,r=self.plan(hardware(card(cc)))
            self.assertNotIn("WIZZA_SM75_PERF", cfg['env'])
            self.assertTrue(r.warnings)
        self.assertFalse(self.plan(hardware())[1].enabled)
        os.environ['WIZZA_AUTOTUNE']='0'
        self.assertEqual(self.plan(hardware(card()))[0],self.cfg)

    def test_ada_elastic_steps(self):
        for free, expected in [(8,768),(9.2,704),(9.4,640),(9.7,576),(10,512),(11,512)]:
            cfg, _ = self.plan(hardware(card(89,12,free)))
            self.assertEqual(tune._get_arg(cfg["args"], "--vram-reserve-mib"), str(expected))
        for cc in (75,86,120):
            cfg, _ = self.plan(hardware(card(cc,12,10)))
            self.assertEqual(tune._get_arg(cfg["args"], "--vram-reserve-mib"), "768")

    def test_elastic_cache_and_cpu_calibration(self):
        def reserve(cfg):
            return tune._get_arg(cfg['args'], '--vram-reserve-mib')
        hw = hardware(card())
        cfg, _ = self.plan(hw)
        self.assertEqual(reserve(cfg), '512')
        busy, _ = self.plan(hardware(card(free=8)))
        self.assertEqual(reserve(busy), '768')
        old = copy.deepcopy(cfg)
        tune._set_arg(old['args'], '--vram-reserve-mib', '768')
        old_key = bench.cache_file(old, hw, hw.primary_gpu, self.root)
        bench.save_result(old_key, (6, False), [])
        self.assertEqual(self.plan(hw)[1].pool_workers, 6)
        key = bench.cache_file(cfg, hw, hw.primary_gpu, self.root)
        self.assertNotEqual(old_key, key)
        bench.save_result(key, (4, False), [])
        self.assertEqual(self.plan(hw)[1].pool_workers, 4)
        # The busy plan also changes context, avoiding reuse of an unrelated measurement.
        self.assertEqual(self.plan(hardware(card(free=8)))[1].calibration, 'hardware plan')

    def test_cache_and_rejection(self):
        hw=hardware(card())
        cfg,r=self.plan(hw)
        path=bench.cache_file(cfg,hw,hw.primary_gpu,self.root)
        bench.save_result(path,(6,True),[])
        cfg,r=self.plan(hw)
        self.assertEqual((r.pool_workers,r.adaptive_draft,r.calibration),(6,True,'measured'))
        self.assertEqual(tune._get_arg(cfg['args'],'--pool-workers'),'6')
        self.assertEqual(cfg['env']['WIZZA_DF2_ADAPTIVE'],'1')
        self.assertEqual(self.plan(hardware(card(86)))[1].calibration,'hardware plan')
        os.environ['WIZZA_CALIBRATION']='0'
        self.assertEqual(self.plan(hw)[1].pool_workers,8)
        os.environ.pop('WIZZA_CALIBRATION')
        bench.save_result(path,(999,True),[])
        self.assertEqual(self.plan(hw)[1].calibration,'ignored')
        path.write_text('bad')
        self.assertEqual(self.plan(hw)[1].pool_workers,8)
        bench.save_result(path,(6,True),[])
        binary = self.root/self.cfg['exe']
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'updated')
        self.assertEqual(self.plan(hw)[1].calibration,'hardware plan')

    def test_select(self):
        a=[dict(ttft=.2,tps=100)]*3
        b=[dict(ttft=.2,tps=120)]*3
        self.assertTrue(bench.qualifies(a,b))
        self.assertFalse(bench.qualifies(a,a))
        self.assertFalse(bench.qualifies(a,b[:2]+[dict(ttft=.2,tps=80)]))
        self.assertFalse(bench.qualifies(a,[dict(ttft=.45,tps=150)]*3))


if __name__ == '__main__':
    unittest.main()
