"""Check a GGUF and exercise index recovery in a disposable pack."""
import argparse
from pathlib import Path
import tempfile
import unittest

import wizza_autopack as packer


class IndexTest(unittest.TestCase):
    def test_index_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            packer.build_wizza_pack(self.source, folder)
            dense = folder / 'dense.bin'
            stamp = dense.stat().st_mtime_ns
            manifest = folder / 'wizza_pack_meta.json'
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
