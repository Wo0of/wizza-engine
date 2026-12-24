"""Check the Ada schedule independently of GPU and model availability."""
import copy
import struct
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_autotune as tune


class AdaSchedule(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        self.gpu = SimpleNamespace(cc=89, name="NVIDIA GeForce RTX 4070 SUPER",
                                   is_uma=False, vram_total_gib=12)
        self.hw = SimpleNamespace(cpu_brand="AMD Ryzen 9 7900 12-Core Processor", l3_cores=6,
                                  physical_cores=12, logical_cores=24, is_hybrid_intel=False)

    def plan(self, *, flash=False, mode="1", auto=False, manual=None, edit=None, calibration="hardware plan"):
        src = "Qwen3.8-Flash-Next-IQ2_XS.gguf" if flash else "Qwen4-35B-A3B-AD-IQ4_XS.gguf"
        raw = dict(args=["--native", src, "--draft", "dflash2", "--draft-conf",
                         "0.30" if flash else "0.32", "--draft-cap", "8", "--expert-cache", "auto"],
                   env={"WIZZA_VERIFY_DEVICE_HITS": "1", "WIZZA_TOPP_ENERGY": ".85" if flash else "0"})
        if mode is not None:
            raw["env"]["WIZZA_ADA_SCHEDULE"] = mode
        if auto:
            raw.update(_auto_ada=True, exe="bin/wizza-flashnext.exe" if flash else "bin/wizza-engine-direct.exe")
        cfg = copy.deepcopy(raw)
        raw["args"].extend(manual or [])
        cfg["args"].extend(["--pcie-frac", "0", "--pool-workers", "6", "--host-core", "last",
                            "--spec", "8", "--kv", "int8"])
        for k, val in (edit or {}).items():
            tune._set_arg(cfg["args"], k, val)
        before = copy.deepcopy(cfg)
        changes = []
        tune._rtx_schedule(cfg, raw, self.hw, self.gpu, calibration, changes, flash=flash, root=Path.cwd())

        if not changes:
            self.assertEqual(before, cfg)
            return False
        if auto:
            self.assertIn("-allbits.exe",cfg["exe"])
            before["exe"] = cfg["exe"]
        for flag in ("--pool-workers", "--host-core", "--draft-conf"):
            tune._set_arg(before["args"], flag, tune._get_arg(cfg["args"], flag))
        self.assertEqual(before, cfg)
        return tuple(tune._get_arg(cfg["args"], k) for k in ("--pool-workers", "--host-core", "--draft-conf"))

    def test_candidate(self):
        self.assertEqual(self.plan(), ("5", "first", "0.20"))
        self.assertEqual(self.plan(flash=True), ("5", "first", "0.28"))

    def test_automatic_route_requires_verified_sibling_and_free_memory(self):
        from unittest.mock import Mock
        module = Mock()
        self.hw.gpus = [self.gpu]
        self.hw.ram_avail_gib = 45
        self.gpu.vram_free_mib = 10500
        self.gpu.vram_total_mib = 12288
        with patch.dict(sys.modules, {"wizza_router": module}):
            for flash in (False, True):
                alt = "bin/wizza-" + ("flashnext" if flash else "engine") + "-allbits.exe"
                module.verified_allbits.return_value = None
                self.assertFalse(self.plan(flash=flash, mode=None, auto=True))
                module.verified_allbits.return_value = alt
                # A fresh machine must measure before using the legacy schedule.
                self.assertFalse(self.plan(flash=flash, mode=None, auto=True))
                self.assertTrue(self.plan(flash=flash, mode="1", auto=True))
                self.assertFalse(self.plan(flash=flash, mode="0", auto=True))
                with patch.object(self.gpu, "vram_free_mib", 6100):
                    self.assertFalse(self.plan(flash=flash, mode="1", auto=True))
                with patch.object(self.hw, "ram_avail_gib", 10):
                    self.assertFalse(self.plan(flash=flash, mode="1", auto=True))

    def test_controls(self):
        self.assertFalse(self.plan(mode=None, flash=True, auto=True))
        for flash in (True, False):
            self.assertFalse(self.plan(mode="0", flash=flash))
            self.assertFalse(self.plan(manual=["--host-core", "last"], flash=flash))
            self.assertFalse(self.plan(calibration="measured", flash=flash))
            for flag, val in (("--native","Qwen4-Q4_K_M.gguf"), ("--draft-conf", ".14"),
                              ("--spec", "4"), ("--pcie-frac", ".5"), ("--expert-cache", "100")):
                self.assertFalse(self.plan(edit={flag:val}, flash=flash))
            with patch.dict(os.environ, {"WIZZA_RTX_MODE":"consistent"}):
                self.assertFalse(self.plan(flash=flash))

    def test_stable_qwen4(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as path:
            pack = Path(path)
            rows, total = [], 0
            for n in range(40):
                gu, down, stride = (13,13,2162688) if n<10 else (23,12,1703936)
                rows.append(f"{n} {gu} {down} {total} {stride} 1 2 3")
                total += 256 * stride
            index = pack / "native_experts.txt"
            index.write_text(f"# n_expert 256, total {total}\n" + "\n".join(rows))
            profile = pack / 'profile.bin'
            profile.write_bytes(struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240) +
                                b"".join(struct.pack("<HH", n%40, n//40) for n in range(10240)))
            raw = dict(exe="bin/wizza-engine-allbits.exe", env={}, args=[
                "--expert-profile", str(profile),
                "--pack", str(pack), "--kv", "int8", "--kv-grow", "--expert-cache", "auto",
                "--max-context", "262144", "--vram-reserve-mib", "512"])
            self.gpu.vram_free_mib = 10700
            def run(changed, settings=None):
                cfg = copy.deepcopy(raw)
                cfg["env"].update(settings or {})
                before = copy.deepcopy(cfg)
                changes = []
                tune._stable_qwen4_schedule(cfg, self.gpu, pack, changes)
                if not changed:
                    self.assertEqual(cfg, before)
                    self.assertFalse(changes)
                    return
                self.assertEqual(cfg['env']['WIZZA_PREFILL_CPU_SHARE'], '0')
                self.assertEqual(cfg['env']['WIZZA_DF2_PHASE'], '0')
                self.assertEqual(cfg['env']['WIZZA_SPEC_FIXED'], '1')
                self.assertEqual(len(cfg['env']['WIZZA_SPEC_FIXED_TABLE'].split(',')), 8)
                self.assertEqual(tune._get_arg(cfg["args"], "--expert-cache"), "2800")
                self.assertEqual(tune._get_arg(cfg["args"], "--max-context"), "262144")
            run(True)
            with patch.object(self.gpu, "vram_free_mib", 9700):
                run(False)
            with patch.dict(os.environ, {"WIZZA_ADA_STABLE":"0"}):
                run(False)
            for k in ("WIZZA_DF2_PHASE","WIZZA_PREFILL_CPU_SHARE","WIZZA_SPEC_FIXED_TABLE"):
                run(False, {k:"1"})
            index.write_text("bad index")
            run(False)

    def test_different_hardware(self):
        self.hw.cpu_brand = "anonymous"
        self.gpu.name = "anonymous"
        for sm in (75, 86, 89, 120):
            self.gpu.cc = sm
            self.assertEqual(self.plan(), ("5", "first", "0.20"))
        self.gpu.cc = 70
        self.assertFalse(self.plan())
        self.gpu.cc = 89
        self.hw.l3_cores = 12
        self.assertFalse(self.plan(flash=True))


if __name__ == "__main__":
    unittest.main()
