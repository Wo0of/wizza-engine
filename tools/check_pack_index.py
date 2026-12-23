"""Check a GGUF and exercise index recovery in a disposable pack."""
import argparse
from pathlib import Path
import tempfile
import unittest

import wizza_autopack as packer


class IndexTest(unittest.TestCase):
    def test_projection_views(self):
        import json
        import wizza_qwen4
        if not wizza_qwen4.view_source(self.source):
            self.skipTest('requires a complete 40+1 Qwen4 trunk in shard one')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            packer.ensure_wizza_pack(self.source, folder, direct_views=True)
            self.assertFalse((folder / 'native_projections.bin').exists())
            manifest = folder / 'wizza_pack_meta.json'
            self.assertEqual(json.loads(manifest.read_bytes())['projection_views'], 1)
            self.assertTrue(packer.pack_is_valid(folder, self.source)[0])
            raw = manifest.read_bytes()
            meta = json.loads(raw)
            layout = meta['projection_index']
            self.assertEqual(layout, packer._direct_layout(self.source))
            self.assertGreater(layout['count'], 0)
            layout['count'] -= 1
            manifest.write_text(json.dumps(meta), encoding='utf8')
            self.assertFalse(packer.pack_is_valid(folder, self.source)[0])
            with self.assertRaisesRegex(ValueError, 'layout mismatch'):
                packer.ensure_wizza_pack(self.source, folder, direct_views=True)
            del meta['projection_index']
            manifest.write_text(json.dumps(meta), encoding='utf8')
            stamp = (folder / 'dense.bin').stat().st_mtime_ns
            self.assertFalse(packer.ensure_wizza_pack(self.source, folder, direct_views=True).rebuilt)
            self.assertEqual(json.loads(manifest.read_bytes()), json.loads(raw))
            self.assertEqual((folder / 'dense.bin').stat().st_mtime_ns, stamp)
            packer.build_wizza_pack(self.source, folder, index_mode='verify')
            (folder / 'native_experts.txt').unlink()
            packer.ensure_wizza_pack(self.source, folder, direct_views=True)
            self.assertFalse((folder / 'native_projections.bin').exists())
            self.assertEqual(json.loads(manifest.read_bytes())['projection_views'], 1)

    def test_index_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            packer.build_wizza_pack(self.source, folder)
            dense = folder / 'dense.bin'
            stamp = dense.stat().st_mtime_ns
            manifest = folder / 'wizza_pack_meta.json'
            projection = folder / 'native_projections.bin'
            if projection.exists():
                src = packer.WizzaGgufFile(self.source, load_arrays=set())
                wanted = {t.name for t in src.tensors if t.name in packer.OUTPUT_MIXER and t.type_name == 'Q8_0'}
                names = {t.name for t in packer.WizzaGgufFile(projection, load_arrays=set()).tensors}
                self.assertTrue(wanted <= names)
                self.assertFalse(any(n.startswith('blk.40.') for n in names))
            manifest.unlink()
            packer.build_wizza_pack(self.source, folder, index_mode='upgrade')
            self.assertTrue(packer.pack_is_valid(folder, self.source)[0])
            for name in ('index.txt', 'native_experts.txt'):
                table = folder / name
                original = table.read_bytes()
                if name == 'index.txt':
                    table.write_bytes(original[:-8] + b'BAD DATA')
                    with self.assertRaises(ValueError):
                        packer.build_wizza_pack(self.source, folder, index_mode='verify')
                else:
                    table.unlink()
                self.assertFalse(packer.pack_is_valid(folder, self.source)[0])
                result = packer.ensure_wizza_pack(self.source, folder)
                self.assertFalse(result.rebuilt)
                self.assertTrue(packer.pack_is_valid(folder, self.source)[0])
                self.assertEqual(table.read_bytes(), original)
                self.assertEqual(dense.stat().st_mtime_ns, stamp)
            packer.build_wizza_pack(self.source, folder, index_mode='verify')
            import wizza_qwen4
            if projection.exists() and wizza_qwen4.view_source(self.source):
                projection.unlink()
                self.assertEqual(packer.pack_is_valid(folder, self.source), (False, 'missing native_projections.bin'))
                result = packer.ensure_wizza_pack(self.source, folder, direct_views=True, allow_projection_copy=False)
                self.assertFalse(result.rebuilt)
                self.assertFalse(projection.exists())
                self.assertEqual(dense.stat().st_mtime_ns, stamp)
                self.assertTrue(packer.pack_is_valid(folder, self.source)[0])
            with dense.open('r+b') as f:
                first = f.read(1)
                f.seek(0)
                f.write(bytes([first[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'dense.bin'):
                packer.build_wizza_pack(self.source, folder, index_mode='repair')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', type=Path, help='First GGUF shard. Allow space for a temporary dense pool.')
    IndexTest.source = parser.parse_args().gguf.resolve(strict=True)
    unittest.main(argv=['check_pack_index'])
