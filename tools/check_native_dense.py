"""Offline regression checks for Native Dense and local DFlash2 pairing."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import os
import platform
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import wizza_autotune as tune
import wizza_dense_cache as dense
import wizza_dflash_match as match
import wizza_router as router
import wizza_launcher as launcher


class Pairing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.local = self.root/"models"/"muse-q4"
        self.local.mkdir(parents=True)
        self.p = self.local/"Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
        self.p.touch()
        self.alt = self.p.with_name("Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf")
        self.alt.touch()
        self.d = self.root/"models"/"muse"/"dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
        self.d.parent.mkdir()
        self.d.touch()
        self.target = tune.GgufModelSpec(self.p, arch="muse-glimmer",
            name=self.p.stem, block_count=52, embedding_length=6656, vocab_size=202048)
        self.draft = tune.GgufModelSpec(self.d, arch="dflash", name="Muse-Glimmer-1.5-30B",
            base_name="Muse Glimmer 1.5 30B", block_count=5, embedding_length=6656,
            draft_layers=(2,14,26,38,50), draft_block_size=16, selector_rank=256, selector_top_k=16,
            is_dflash_draft=True, selector_prev=(256,202048), selector_next=(256,202048), draft_fc=(33280,6656))
        self.specs = {self.p:self.target, self.alt:replace(self.target,path=self.alt,name=self.alt.stem), self.d:self.draft}
        for mod in (router,match):
            p = patch.object(mod, "inspect_gguf_spec", side_effect=self.specs.__getitem__)
            p.start()
            self.addCleanup(p.stop)

    def test_sibling_quants_use_same_verified_pair(self):
        hw=tune.HardwareProfile()
        for p in (self.p, self.alt):
            cfg = router.build_auto_config(str(p),self.root,hw=hw)[0]
            args = cfg["args"]
            self.assertEqual((self.root/args[args.index("-m")+1]).resolve(), p)
            self.assertEqual((self.root/args[args.index("-md")+1]).resolve(), self.d)
            self.assertIn("draft-dflash2",args[args.index("--spec-type")+1])

    def test_renamed_files_and_variable_draft_block(self):
        d = self.d.with_name("assistant.gguf")
        self.d.rename(d)
        self.specs[d] = replace(self.draft, path=d, draft_block_size=8)
        hw = tune.HardwareProfile()
        cfg = router.build_auto_config("muse", self.root, hw=hw)[0]
        args = cfg["args"]
        self.assertEqual((self.root / tune._get_arg(args, "-md")).resolve(), d)
        self.assertEqual(tune._get_arg(args, "--spec-draft-n-ubatch"), "8")
        self.assertEqual(tune._get_arg(args, "--spec-draft-n-max"), "7")
        d.unlink()
        self.assertNotIn("-md", router.build_auto_config(self.p, self.root, hw=hw)[0]["args"])

    def test_reject_bad_geometry_and_family(self):
        for change in (dict(arch="llama"),dict(base_name="Wrong family"),dict(selector_top_k=0),
                       dict(draft_layers=(0,52)),dict(draft_layers=(1,1)),dict(embedding_length=123),
                       dict(selector_next=(256,202049)),dict(selector_prev=()),dict(draft_fc=(1,1)),
                       dict(draft_block_size=1),dict(is_ple_only=True,arch="unknown")):
            with self.subTest(change=change):
                self.assertFalse(match.compatible(self.target,replace(self.draft,**change)))

    def test_ambiguity_and_local_priority(self):
        remote=self.d.with_name("dflash-b.gguf")
        remote.touch()
        self.specs[remote]=replace(self.draft,path=remote)
        self.assertIsNone(match.find_dflash2(self.p,self.root))
        near=self.local/self.d.name
        near.touch()
        self.specs[near]=replace(self.draft,path=near)
        self.assertEqual(match.find_dflash2(self.p,self.root),near)
        self.specs[near]=replace(self.draft,path=near,base_name="wrong")
        self.assertIsNone(match.find_dflash2(self.p,self.root))


class Workers(unittest.TestCase):
    def test_muse_dense_command(self):
        with patch.object(launcher, "_launch_mode", return_value=0) as run:
            self.assertEqual(launcher._main(["muse","dense"]),0)
            self.assertEqual(run.call_args.kwargs["extra_env"],dict(WIZZA_MUSE_MODE="adaptive",WIZZA_DENSE_V2="1"))
            self.assertEqual(run.call_args.kwargs["extra_args"],[])

    def test_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, WIZZA_DENSE_V2="1",
                WIZZA_DENSE_PACK="1", WIZZA_DENSE_RUNTIME=""):
            root=Path(tmp)
            exe="llama-server.exe" if sys.platform=="win32" else "llama-server"
            spec=tune.GgufModelSpec(root/"model.gguf",arch="muse-glimmer",dense_types=(12,14))
            cfg=dict(exe="bin/wizza-gguf.exe",env={},args=["-ctk","bf16"])
            for cc in (75,80,86,87,89,90,100,101,103,120,121):
                folder=root/"bin"/f"dense-v2-sm{cc}"
                folder.mkdir(parents=True)
                names=[exe]+[k+".dll" for k in ("ggml","ggml-base","ggml-cpu","ggml-cuda",
                                                  "mtmd","llama","llama-common","llama-server-impl")]
                for f in names:
                    (folder/f).write_bytes(b"worker")
                meta=dict(cc=cc,system=sys.platform,machine=platform.machine().lower(),
                          tested=True,auto_layout=True,layout="dense-stripes-v2",commit="414ec44fc9d2cb3577891a0d00d0991860e3f0bf",
                          qualification=dict(graph_cases=220,types=list(dense.NATIVE_TYPES)),
                          sha256={f: hashlib.sha256(b"worker").hexdigest() for f in names})
                (folder/"manifest.json").write_text(json.dumps(meta))
                gpu=tune.GpuDeviceInfo(0,"synthetic",cc//10,cc%10,16384,15000)
                report=SimpleNamespace(primary_gpu_index=0,hardware=tune.HardwareProfile(gpus=[gpu]),
                                       enabled=True,changes=[],warnings=[],multi_gpu_indices=[])
                active=dense.native_worker(cfg,root,report,spec)
                self.assertTrue(active["native_dense_v2"])
                self.assertEqual(active["args"],cfg["args"])
                if sys.platform == "win32":
                    meta["cpu_isa"] = "avx512"
                    (folder/"manifest.json").write_text(json.dumps(meta))
                    with patch.object(dense, "_windows_cpu_supports", return_value=False) as check:
                        self.assertIsNone(dense.native_worker(cfg,root,report,spec))
                        check.assert_called_once_with("avx512")
                    with patch.object(dense, "_windows_cpu_supports", return_value=True):
                        self.assertTrue(dense.native_worker(cfg,root,report,spec)["native_dense_v2"])
                    del meta["cpu_isa"]
                    (folder/"manifest.json").write_text(json.dumps(meta))
                previous = dict(cfg, exe=f"bin/muse-dense-sm{cc}/{exe}")
                with patch.dict(os.environ, WIZZA_DENSE_V2="auto"):
                    self.assertIsNone(dense.native_worker(previous,root,report,spec))
                self.assertIsNone(dense.native_worker(previous,root,report,spec))
                with patch.dict(os.environ, WIZZA_DENSE_V2="auto"):
                    self.assertTrue(dense.native_worker(cfg,root,report,spec)["native_dense_v2"])
                self.assertNotIn("WIZZA_DENSE_V2",cfg["env"])
                self.assertIsNone(dense.native_worker(cfg,root,report,replace(spec,dense_types=(29,43))))
                with patch.dict(os.environ,WIZZA_DENSE_V2="0"):
                    self.assertIsNone(dense.native_worker(cfg,root,report,spec))
                report.multi_gpu_indices=[1]
                self.assertIsNone(dense.native_worker(cfg,root,report,spec))
                report.multi_gpu_indices=[]
                (folder/"ggml-cuda.dll").write_bytes(b"truncated")
                self.assertIsNone(dense.native_worker(cfg,root,report,spec))


if __name__ == "__main__":
    unittest.main()
