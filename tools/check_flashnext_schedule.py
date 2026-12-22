"""Flash Next cold-cache planning across real CUDA targets. No CUDA required."""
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
import wizza_calibration as calibration


class FlashNextSchedule(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in list(os.environ):
            if key.startswith("WIZZA_") or key == "CUDA_VISIBLE_DEVICES":
                os.environ.pop(key)
        self.path = ROOT / "config/wizza-qwen38-flashnext.json"
        self.raw = json.loads(self.path.read_bytes())
        self.raw["_flash_assets"] = {"verified-test": [12, 34, "test"]}

    def plan(self, sm=89, vram=12, cores=12, l3=6, gen=4, width=16, free=None,
             hybrid=False, ram=64, need=41, calibrate=True):
        card = tune.GpuDeviceInfo(0, f"simulated sm_{sm}", *divmod(sm,10),
                                  vram*1024, 1024*(vram-1 if free is None else free),
                                  pcie_gen=gen, pcie_width=width)
        hw = tune.HardwareProfile(gpus=[card], logical_cores=cores*2, physical_cores=cores,
                                  ram_total_gib=ram, ram_avail_gib=ram*.75, l3_cores=l3,
                                  is_hybrid_intel=hybrid, cpu_brand="Intel" if hybrid else "AMD")
        raw = copy.deepcopy(self.raw)
        if sm<60:
            raw["exe"] = "bin/flashnext-maxwell/wizza-flashnext.exe"
        elif sm<75:
            raw["exe"] = "bin/flashnext-legacy/wizza-flashnext.exe"
        before = copy.deepcopy(raw)
        cfg, rep = tune.auto_tune_config(raw, self.root, self.path, hw,
                                          hc_vram_need_gib=need, hc_ram_need_gib=65,
                                          use_calibration=calibrate)
        self.assertEqual(before,raw)
        return cfg,rep

    def test_matrix(self):
        count=0
        for sm in [50,52,53,60,61,62,70,72,75,80,86,87,89,90,100,101,103,110,120,121]:
            for size in (6,8,12,16,24,32,48,128):
                for cores,gen,ram in [(4,3,16),(8,4,32),(12,4,64),(32,5,128)]:
                    with self.subTest(sm=sm, vram=size, cores=cores):
                        cfg,rep=self.plan(sm,size,cores,min(cores,6),gen,ram=ram)
                        args=cfg["args"]
                        self.assertEqual(tune._get_arg(args,"--draft"),"dflash2")
                        self.assertLessEqual(rep.pool_workers,cores-1)
                        self.assertLessEqual(rep.max_context,131072)
                        self.assertEqual(rep.calibration,"hardware plan")
                        self.assertEqual(len([k for k in args if k.startswith("--")]),
                                         len({k for k in args if k.startswith("--")}))
                        self.assertEqual("WIZZA_SM89_PERF" in cfg["env"],sm==89)
                        if sm<80 or size<=8 or ram<24:
                            self.assertEqual(tune._get_arg(args,"--spec"),"4")
                        if sm<80:
                            self.assertNotIn("WIZZA_GDN_TC",cfg["env"])
                        count+=1
        self.assertEqual(count,640)

    def test_hardware_only_and_memory_pressure(self):
        cfg,rep=self.plan()
        self.assertEqual(rep.pool_workers,6)
        self.assertEqual(tune._get_arg(cfg["args"],"--spec"),"8")
        self.assertEqual(tune._get_arg(cfg["args"],"--pcie-frac"),"0")
        self.assertEqual(self.plan(l3=8)[1].pool_workers,8)
        self.assertNotIn("--pcie-frac",self.plan(gen=5)[0]["args"])
        self.assertEqual(tune._get_arg(self.plan(sm=120,vram=16,free=6)[0]["args"],"--spec"),"4")
        self.assertEqual(tune._get_arg(self.plan(hybrid=True)[0]["args"],"--pool-affinity"),"measure")
        self.assertEqual(tune._get_arg(self.plan(hybrid=True,ram=16)[0]["args"],"--pool-affinity"),"auto")

    def test_uma_budget_and_overflow(self):
        full,plan=self.plan(sm=121,vram=128,ram=128)
        self.assertEqual(tune._get_arg(full["args"],"--pcie-frac"),"0")
        self.assertTrue("UMA" in plan.vram_tier)
        _,low=self.plan(sm=121,vram=128,ram=128,free=18)
        self.assertNotIn("UMA",low.vram_tier)
        self.assertTrue(any("smaller cache" in warning for warning in low.warnings))

    def test_explicit_controls_and_baseline(self):
        self.assertEqual(tune._get_arg(self.plan(calibrate=False)[0]["args"],"--spec"),"4")
        with patch.dict(os.environ, {"WIZZA_CALIBRATION":"0"}):
            self.assertNotIn("--lookup-chain",self.plan()[0]["args"])
        self.raw["args"].extend(["--lookup-sizes","8,16"])
        self.assertEqual(tune._get_arg(self.plan()[0]["args"],"--lookup-sizes"),"8,16")
        self.assertNotIn("--lookup-chain",self.plan()[0]["args"])

    def test_only_use_compatible_legacy_gpu(self):
        cards = [tune.GpuDeviceInfo(i,"simulated",*divmod(cc,10),12288,11000)
                 for i,cc in enumerate((52,61))]
        hw=tune.HardwareProfile(gpus=cards,logical_cores=16,physical_cores=8,
                                ram_total_gib=64,ram_avail_gib=48,l3_cores=8,cpu_brand="Intel")
        self.raw["exe"]="bin/flashnext-legacy/wizza-flashnext.exe"
        cfg,plan=tune.auto_tune_config(self.raw,self.root,self.path,hw)
        self.assertEqual(plan.primary_gpu_index,1)
        self.assertEqual(tune._get_arg(cfg["args"],"--gpu"),"1")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"0"}):
            with self.assertRaisesRegex(ValueError,"compatible"):
                tune.auto_tune_config(self.raw,self.root,self.path,hw)

    def test_middle_shard_invalidation(self):
        middle = self.root / "middle.gguf"
        middle.write_bytes(b"middle")
        cfg=self.raw
        cfg["_flash_layout"]={"shards":[str(middle)]}
        gpu=tune.GpuDeviceInfo(0,"test",8,9,12288,11264)
        hw=tune.HardwareProfile(gpus=[gpu])
        a=calibration.cache_file(cfg,hw,gpu,self.root)
        middle.write_bytes(b"changed")
        self.assertNotEqual(a,calibration.cache_file(cfg,hw,gpu,self.root))


if __name__=="__main__":
    unittest.main()
