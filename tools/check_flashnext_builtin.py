"""Offline tests with small synthetic Flash Next assets."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as Obj
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import wizza_flashnext as flash


class FlashNextTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "source"
        self.dest = self.root / "models/_shared" / flash.FAMILY
        specs = {}
        for key in flash.FILES:
            data = key.encode()
            path = self.src / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            specs[key] = (len(data), hashlib.sha256(data).hexdigest())
        mock = patch.object(flash, "FILES", specs)
        mock.start()
        self.addCleanup(mock.stop)
        self.archive = flash.build(self.root, self.src)

    def test_offline_restore_cache_and_repair(self):
        self.assertEqual(flash.helpers(self.root), self.dest)
        with patch.object(zipfile, "ZipFile", side_effect=AssertionError):
            self.assertEqual(flash.helpers(self.root), self.dest)
        (self.dest / flash.DRAFT).unlink()
        (self.dest / flash.PROFILE).write_bytes(b"other")
        flash.helpers(self.root)
        for name, spec in flash.FILES.items():
            self.assertTrue(flash.builtin.matches(self.dest / name, spec))
        self.assertFalse((self.dest.parent / flash.gguf.FAMILY).exists())

    def test_verified_restore_preserves_measurement_but_target_change_does_not(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
        self.addCleanup(sys.path.pop, 0)
        import wizza_calibration as cal
        hw = Obj(cpu_brand="test", logical_cores=24, physical_cores=12, ram_total_gib=64)
        gpu = Obj(index=0, name="test", cc=89, vram_total_mib=12288, pcie_gen=4, pcie_width=16)
        target = self.root / "weights.gguf"
        target.write_bytes(b"test")
        def build():
            args = [s for k in ("--native", "--ple-gguf", "--pack", *flash.FLAGS) for s in (k, "")]
            cfg = dict(args=args, env={}, exe="bin/wizza-flashnext.exe")
            with patch.object(flash, "check_tokenizer"):
                return flash.bind(self.root, cfg, target, self.root / "pack", target)
        def key(cfg):
            return cal.cache_file(cfg, hw, gpu, self.root)
        cfg = build()
        first = key(cfg)
        (self.dest / flash.DRAFT).write_bytes(b"bad")
        self.assertNotEqual(first, key(cfg))
        fresh = build()
        self.assertEqual(first, key(fresh))
        target.write_bytes(b"changed")
        self.assertNotEqual(first, key(fresh))

    def test_never_borrow_qwen4(self):
        self.archive.rename(self.root / flash.builtin.BUNDLE)
        self.dest.parent.mkdir(parents=True)
        self.src.rename(self.dest.parent / flash.gguf.FAMILY)
        with self.assertRaises(flash.gguf.Unsupported):
            flash.helpers(self.root)

    def test_damaged_archive_is_not_published(self):
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("timestamps.json", "{}")
            for key in flash.FILES:
                z.writestr(key, key if key != flash.PROFILE else "x" * len(key))
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            flash.helpers(self.root)
        self.assertFalse((self.dest / flash.DRAFT).exists())

    def test_incompatible_tokenizer(self):
        (self.src / "tokenizer.json").write_text(json.dumps(dict(
            vocab_size=248320, pre="qwen35", n_merges=247587)))
        (self.src / "merges.txt").write_bytes(b"unrelated")
        with patch.object(flash.gguf, "compatible_vocab", return_value=True):
            with self.assertRaises(flash.gguf.Unsupported):
                flash.check_tokenizer(self.src)

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
    def test_prefer_portable_runtime_and_isolate_legacy(self):
        name = "wizza-flashnext.exe" if os.name == "nt" else "wizza-flashnext"
        standard = self.root / "bin" / name
        standard.touch()
        old = self.root / "bin/flashnext-sm89" / name
        old.parent.mkdir()
        old.touch()
        for cc in (75,80,86,87,89,90,100,101,103,120,121):
            self.assertEqual(flash.runtime(self.root, Obj(gpus=[Obj(cc=cc,index=0)])), standard)
        cards = Obj(gpus=[Obj(cc=61,index=0), Obj(cc=89,index=1)])
        with self.assertRaisesRegex(flash.gguf.Unsupported, "pre-Turing"):
            flash.runtime(self.root, cards)
        legacy = self.root / "bin/flashnext-legacy" / name
        legacy.parent.mkdir()
        legacy.touch()
        self.assertEqual(flash.runtime(self.root,cards),legacy)
        mx = self.root / "bin/flashnext-maxwell" / name
        mx.parent.mkdir()
        mx.touch()
        self.assertEqual(flash.runtime(self.root, Obj(gpus=[Obj(cc=52,index=0)])), mx)
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        self.assertEqual(flash.runtime(self.root,cards),standard)

    def test_mixed_legacy_and_no_repair_preview(self):
        name = "wizza-flashnext.exe" if os.name=="nt" else "wizza-flashnext"
        paths = [self.root / "bin" / folder / name for folder in ("flashnext-maxwell","flashnext-legacy")]
        for path in paths:
            path.parent.mkdir()
            path.touch()
        cards = Obj(gpus=[Obj(cc=52,index=0,vram_free_mib=4000),Obj(cc=70,index=1,vram_free_mib=8000)])
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES",None)
            self.assertEqual(flash.runtime(self.root,cards),paths[1])
            cards.gpus[0].vram_free_mib=9000
            self.assertEqual(flash.runtime(self.root,cards),paths[0])
        with patch.object(flash.builtin,"restore",side_effect=AssertionError("unexpected repair")):
            with self.assertRaises(flash.gguf.Unsupported):
                flash.helpers(self.root,restore=False)

    def test_pre_turing_probe_uses_bundled_cuda(self):
        for folder in ("flashnext-maxwell", "flashnext-legacy"):
            exe = self.root / "bin" / folder / "wizza-flashnext.exe"
            original = os.getenv("PATH")
            with patch("subprocess.run",return_value=Obj(returncode=0,stdout=b"supported")) as run:
                self.assertTrue(flash.gguf._supports(exe, 0, (2,2,2560,640)))
                env=run.call_args.kwargs["env"]
                self.assertEqual(env["PATH"].split(os.pathsep)[0], str((self.root/"bin").resolve()))
            self.assertEqual(os.getenv("PATH"),original)

    def test_mixed_experts_and_ple_on_second_shard(self):
        exe = self.root / "bin" / ("wizza-flashnext.exe" if os.name == "nt" else "wizza-flashnext")
        exe.touch()
        meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48,
                "qwen4exp.embedding_length": 2560, "qwen4exp.expert_count": 512,
                "qwen4exp.expert_feed_forward_length": 640, "qwen4exp.embedding_length_per_layer_input": 160}
        tensors = [Obj(name=f"blk.{i}.ffn_{k}_exps.weight", type_id=42 if k == "down" else (22, 16, 29)[i % 3],
                       dims=(640, 2560, 512) if k == "down" else (2560, 640, 512))
                   for i in range(48) for k in ("gate", "up", "down")]
        ple = Obj(name=flash.gguf.TABLE, dims=(160, 320001536), type_name="IQ4_NL", offset=0, nbytes=100)
        shards = [Obj(metadata=meta, tensors=tensors), Obj(path="part2", tensors=[ple], data_start=0, file_size=100)]
        with (patch.object(flash.gguf.pack, "resolve_shards", return_value=shards),
              patch.object(flash.gguf, "header", side_effect=lambda part: part),
              patch.object(flash.gguf, "_supports", return_value=True) as supports):
            self.assertEqual(flash.inspect_target(self.root, "sample"), "part2")
            self.assertEqual(supports.call_count, 3)
            tensors[1].type_id = 12
            ple.type_name = "Q4_1"
            with patch.object(flash.gguf, "pack_features", return_value=set()):
                with self.assertRaisesRegex(flash.gguf.Unsupported, "PLE"):
                    flash.inspect_target(self.root, "sample")
            with patch.object(flash.gguf, "pack_features", return_value={"ple-q4_1"}):
                self.assertEqual(flash.inspect_target(self.root, "sample"), "part2")
                supports.assert_any_call(exe, exe.stat().st_mtime_ns, (256+22*64+12,42,2560,640))
            ple.type_name = "IQ4_NL"
            supports.return_value = False
            with self.assertRaisesRegex(flash.gguf.Unsupported, "expert pair"):
                flash.inspect_target(self.root, "sample")
            tensors[2].type_id = 12
            tensors[2].type_name = "Q4_K"
            with self.assertRaisesRegex(flash.gguf.Unsupported, "block alignment"):
                flash.inspect_target(self.root, "sample")
            meta["qwen4exp.block_count"] = 40
            with self.assertRaisesRegex(flash.gguf.Unsupported, "geometry"):
                flash.inspect_target(self.root, "sample")


if __name__ == "__main__":
    unittest.main()
