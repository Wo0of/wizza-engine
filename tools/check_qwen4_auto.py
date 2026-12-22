"""Offline regression checks for Qwen4. No trained weights or GPU required."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import wizza_qwen4 as q


def tiny(path, tensors):
    h = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), 0))
    for key, kind, shape in tensors:
        h.extend(struct.pack('<Q',len(key))+key.encode('ascii')+struct.pack('<IQQIQ',2,*shape,kind,0))
    path.write_bytes(h + bytes(-len(h)%32)+bytes(64))
    return path


class AutoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bit_exact_ple(self):
        chunks = np.arange(4096*20,dtype=np.uint8).reshape(-1,20)
        chunks[:,:4] = np.array([0,56,0,60],dtype=np.uint8)
        out = q._widen(chunks.tobytes())
        self.assertFalse(np.any(out[:,4:8]))
        np.testing.assert_array_equal(q.pack.dequantize_to_f32(chunks,'Q4_1',4096*32),
                                      q.pack.dequantize_to_f32(out,'Q5_1',4096*32))

    def test_only_target_shards(self):
        paths = [tiny(self.root / f'IQ3-{i:05d}-of-00003.gguf',[]) for i in (1,2,3)]
        tiny(self.root / 'unrelated.ple', [(q.TABLE,2,(128,160003584))])
        tiny(paths[2],[(q.TABLE,2,(128,160003584))])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            q.locate_ple(paths[0],strict=True)
        tiny(paths[1],[(q.TABLE,2,(128,160003584))])
        with self.assertRaisesRegex(ValueError, 'found 2'):
            q.locate_ple(paths[0],strict=True)

    def test_incompatible_drafter(self):
        p = self.root/'draft.pack'
        for taps, ok in [('5,15,25,35,45',False),('19,23,27,31,35',True)]:
            data = f'cfg hidden 2048\ncfg vocab 248320\ncfg taps {taps}\ncfg block 8\n'.encode()
            p.write_bytes(struct.pack('<4sII',b'DF2P',1,len(data))+data+b'data')
            self.assertEqual(q.valid_draft(p),ok)

    def test_seed_without_quant_folder(self):
        assets = q.shared_assets(self.root,bootstrap=True)
        self.assertTrue(q.valid_profile(assets['expert_profile']))
        self.assertFalse((self.root/'models'/q.FAMILY).exists())
        self.assertIsNone(assets['dflash2_path'])
        assets['expert_profile'].write_bytes(b'broken')
        self.assertIsNone(q.shared_assets(self.root)['expert_profile'])

    def test_same_family_different_tokenizer(self):
        (self.root / 'vocab.json').write_text('{"new":0}', encoding='utf8')
        self.assertFalse(q.compatible_vocab(self.root))

    def test_verified_calibration_import(self):
        import json
        import sys
        from types import SimpleNamespace
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'server'), *sys.path]):
            import wizza_calibration as cal
        old = dict(args=['--pool-workers','8'], env={}, exe='engine')
        new = dict(args=['--pool-workers','8'], env={}, exe='engine')
        for flag, key in [('--draft-model','dflash2_path'), ('--expert-profile','expert_profile'),
                          ('--mtp-draft-vocab','draft_vocab')]:
            for recipe in (old, new):
                name = q.SHARED[key]
                if recipe is old and key == 'draft_vocab':
                    name = 'mtp-wizza-iq4nl/' + name
                prefix = 'models/' if recipe is old else 'models/_shared/'
                path = prefix + q.FAMILY + '/' + name
                recipe['args'].extend([flag,path])
                target = self.root / path
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_text(key)
        hw = SimpleNamespace(cpu_brand='test', logical_cores=24, physical_cores=12, ram_total_gib=64)
        gpu = SimpleNamespace(index=0, name='test', cc=89, vram_total_mib=12288, pcie_gen=4, pcie_width=16)
        def measurement():
            path = cal.cache_file(new, hw, gpu, self.root)
            cal._import_qwen4_measurement(new, hw, gpu, self.root, path)
            return path
        prior = cal.cache_file(old, hw, gpu, self.root)
        cal.save_result(prior, (6, False), [{'workers':6}])
        self.assertEqual(json.loads(measurement().read_bytes())['workers'], 6)
        gpu.name = 'different'
        self.assertFalse(measurement().exists())
        gpu.name = 'test'
        (self.root / new['args'][-1]).write_text('other vocabulary')
        self.assertFalse(measurement().exists())

    def test_all_layers_checked(self):
        g = self.root / 'mixed.gguf'
        exe = self.root/'bin'/('wizza-engine.exe' if q.os.name=='nt' else 'wizza-engine')
        exe.parent.mkdir()
        exe.touch()
        # Header-only GGUF, one mixed expert quant confined to the final layer.
        h = bytearray(struct.pack('<4sIQQ',b'GGUF',3,120,0))
        for layer in range(40):
            for kind in ('gate','up','down'):
                key = f'blk.{layer}.ffn_{kind}_exps.weight'.encode()
                shape = (512,2048,256) if kind=='down' else (2048,512,256)
                tid = 17 if layer == 39 else 21
                h.extend(struct.pack('<Q',len(key))+key+struct.pack('<IQQQIQ',3,*shape,tid,0))
        g.write_bytes(h+bytes(32))
        with patch.object(q,'_supports',side_effect=lambda e,m,t: t[0]!=17):
            self.assertIn('17/17',q.expert_support(self.root,g))


if __name__ == '__main__':
    unittest.main()
