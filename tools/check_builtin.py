"""Offline checks for the DFlash2 runtime and real PLE file layouts."""
from pathlib import Path
import hashlib
import json
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import wizza_qwen4 as q4
import wizza_builtin as assets


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'seed'
        self.dest = self.root / 'models/_shared' / q4.FAMILY
        config = b'cfg hidden 2048\ncfg vocab 248320\ncfg taps 19,23,27,31,35\ncfg block 8\n'
        seed = q4.shared_assets(self.root / 'neutral', bootstrap=True)['expert_profile']
        self.contents = {
            'dflash2/dflash2-q4.pack': struct.pack('<4sII', b'DF2P', 1, len(config)) + config + b'weights',
            'dflash2/config.json': b'{}',
            'draft_vocab.bin': struct.pack('<II', 0, 2),
            'expert-profile.bin': seed.read_bytes(),
        }
        for name, data in self.contents.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        specs = {name: (len(data), hashlib.sha256(data).hexdigest()) for name, data in self.contents.items()}
        stub = patch.object(assets, 'FILES', specs)
        stub.start()
        self.addCleanup(stub.stop)
        self.archive = assets.build(self.root, self.source)

    def test_offline_boot_repair_and_cache(self):
        before = q4.shared_assets(self.root, bootstrap=True)
        self.assertTrue(all(before.values()))
        self.assertFalse((self.root / 'models' / q4.FAMILY).exists())
        for n in self.contents:
            self.assertEqual((self.source / n).stat().st_mtime_ns, (self.dest / n).stat().st_mtime_ns)
        with patch.object(zipfile, 'ZipFile', side_effect=AssertionError('unexpected extraction')):
            self.assertEqual(q4.shared_assets(self.root, bootstrap=True), before)
        before['draft_vocab'].unlink()
        before['dflash2_path'].write_bytes(b'broken')
        self.assertTrue(all(q4.shared_assets(self.root, bootstrap=True).values()))
        for n, data in self.contents.items():
            self.assertEqual((self.dest / n).read_bytes(), data)
        self.assertEqual(next((self.root / 'backups').rglob('*.pack')).read_bytes(), b'broken')

    def test_corrupt_archive_does_not_publish(self):
        with zipfile.ZipFile(self.archive, 'w') as z:
            z.writestr('timestamps.json', '{}')
            for n, b in self.contents.items():
                z.writestr(n, b if n != 'draft_vocab.bin' else bytes(len(b)))
        with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            q4.shared_assets(self.root, bootstrap=True)
        self.assertFalse(any((self.dest / n).exists() for n in self.contents))

    def test_partial_manifest(self):
        draft = q4.shared_assets(self.root, bootstrap=True)['dflash2_path']
        manifest = self.dest / 'assets.json'
        meta = json.loads(manifest.read_bytes())
        del meta['files']['dflash2/dflash2-q4.pack']['sha256']
        manifest.write_text(json.dumps(meta))
        draft.unlink()
        self.assertTrue(all(q4.shared_assets(self.root, bootstrap=True).values()))
        self.assertEqual(assets.digest(draft), json.loads(manifest.read_bytes())['files']['dflash2/dflash2-q4.pack']['sha256'])

    def test_alternate_registered_drafter(self):
        draft = q4.shared_assets(self.root, bootstrap=True)['dflash2_path']
        draft.write_bytes(draft.read_bytes()+b'custom')
        manifest = self.dest / 'assets.json'
        meta = json.loads(manifest.read_bytes())
        meta['files']['dflash2/dflash2-q4.pack']['sha256'] = assets.digest(draft)
        manifest.write_text(json.dumps(meta))
        self.assertEqual(q4.shared_assets(self.root, bootstrap=True)['dflash2_path'], draft)
        self.assertTrue(draft.read_bytes().endswith(b'custom'))

    def test_ple_formats(self):
        for fmt, width in [('nvfp4x16',72),('f8_e4m3',128)]:
            p = self.root / (fmt+'.ple')
            p.write_bytes(q4._scaled_header(fmt,0.125,3)+bytes(3*width))
            g,t = q4._table(p)
            self.assertEqual((t.type_name,t.dims,t.nbytes), ('I8',(width,3),3*width))
            self.assertEqual(g.metadata['wizza.ple.scale'], 0.125)
            self.assertEqual(g.metadata['wizza.ple.format'], fmt)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                q4._scaled_header('f8_e4m3', invalid, 5)

    def test_end_to_end_ple_adapter(self):
        for typ, width in (('F8_E4M3',128),('NVFP4',72),('BF16',256)):
            source = self.root / (typ+'.gguf')
            raw = np.random.default_rng(17).integers(0,126,3*width,dtype='u1').tobytes()
            source.write_bytes(bytes(16) + raw)
            table = SimpleNamespace(type_name=typ, offset=0, dims=(128,3), nbytes=len(raw))
            inf = SimpleNamespace(metadata={'wizza.ple.scale':0.125}, data_start=16, tensors=[])
            with patch.object(q4, 'locate_ple', return_value=source), patch.object(q4, '_table', return_value=(inf,table)), \
                    patch.object(q4.pack, 'resolve_shards', return_value=[source]), patch.object(q4, 'header', return_value=inf):
                out = q4.prepare_ple(source, self.root / typ)
                if typ == 'BF16':
                    self.assertEqual(out, source)
                    continue
                self.assertEqual(out,q4.prepare_ple(source,self.root / typ))
                inf.tensors = [SimpleNamespace(name='per_layer_token_embd.weight_scale')]
                with self.assertRaises(q4.Unsupported):
                    q4.prepare_ple(source, self.root / typ)
            info,t = q4._table(out)
            self.assertEqual(info.metadata['wizza.ple.scale'],0.125)
            self.assertEqual(t.dims,(width,3))
            self.assertEqual(out.read_bytes()[info.data_start+t.offset:],
                             raw if typ=='F8_E4M3' else q4._nvfp4_rows(raw).tobytes())

    def test_nvfp4_exact_codes(self):
        src = np.random.default_rng(17).integers(0,256,(50,2,36),dtype='u1')
        src[:,:,:4] &= 127
        dst = q4._nvfp4_rows(src.tobytes())
        for i, row in enumerate(src):
            for j in range(128):
                blk, k = divmod(j, 64)
                group, lane = divmod(k, 16)
                byte = row[blk,4 + group*8 + lane%8]
                self.assertEqual((int(byte) >> (4*(lane//8))) & 15,
                                 (int(dst[i,j//2]) >> (4*(j%2))) & 15)
                scale = row[blk,group]
                self.assertEqual(0 if scale==127 else scale, dst[i,64+j//16])
        src[0,0,0] = 255
        with self.assertRaises(ValueError):
            q4._nvfp4_rows(src.tobytes())

if __name__ == '__main__':
    unittest.main()
