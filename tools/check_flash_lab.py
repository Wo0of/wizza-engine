"""CPU-only safety and selection checks for Flash Next."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'server'))
import wizza_flash_lab as lab
from wizza_mixed_draft import q8, group


def rows(name,seed,ratio):
    return [dict(mode=name, seed=seed, task=k, ok=True, reused=0, answer_tokens=60,
                 wall=5/ratio, first_answer_s=.5, tps=100*ratio)
            for k in ('code','high','json')]


class TestLab(unittest.TestCase):
    def setUp(self):
        self.samples={k:[rows(k,s,m) for s in [42,73]]
                      for k,m in [('baseline',1),('history',1.12),('mixed',1.05)]}

    def test_confirm(self):
        self.assertEqual(lab.choose(self.samples),'history')
        self.samples['history'][1][1]['ok']=False
        self.assertEqual(lab.choose(self.samples),'mixed')
        self.samples['mixed'][1][1]['answer_tokens']=0
        self.assertEqual(lab.choose(self.samples),'baseline')

    def test_reject(self):
        for k,v in [('wall',6), ('tps',91), ('answer_tokens',0), ('first_answer_s',2),
                    ('reused',1),('seed',999),('ok',False),('wall',float('nan'))]:
            data=copy.deepcopy(self.samples)
            data['history'][0][1][k]=v
            self.assertNotEqual(lab.choose(data),'history',k)
        self.samples['history'].pop()
        self.assertEqual(lab.choose(self.samples),'mixed')

    def test_retained(self):
        import wizza_calibration as cal
        path = Path('sample.json')
        data = dict(key='sample', profile=cal.FLASH_RETAINED, workers=6, adaptive=False,
                    schema=cal.SCHEMA, trials=[dict(rows=r) for r in self.samples['baseline']])
        self.assertTrue(cal.valid_flash_record(data, path))
        self.assertFalse(cal.valid_flash_record(dict(data, workers=7), path))
        self.assertFalse(cal.valid_flash_record(data, Path('another.json')))
        self.assertFalse(cal.valid_flash_record(dict(data, trials=[]), path))
        data['trials'][1]['rows'][0]['ok'] = False
        self.assertFalse(cal.valid_flash_record(data, path))

    def test_answers(self):
        sample='def clamp(x: int) -> int:\n    """Clip."""\n    return max(0, min(x, 100))'
        self.assertTrue(lab.valid('high',sample))
        for wrong in [sample.replace('100','99'),sample.replace('min','open'),
                      sample+'\nprint(99)',sample.replace('x: int','x: str')]:
            self.assertFalse(lab.valid('high',wrong))
        self.assertFalse(lab.valid('json','[{"id":1}]'))
        self.assertFalse(lab.valid('code',''))

    def test_group(self):
        for suffixes in [('q','k','v'), ('gate','up')]:
            self.assertEqual(len({group('layers.3.block.'+p+'_proj.weight') for p in suffixes}),1)
        z=np.zeros((2,32),np.float32)
        z[1]=np.linspace(-1,1,32)
        blocks,rec=q8(z)
        self.assertEqual(blocks.shape,(2,34))
        self.assertLess(np.abs(z-rec).max(),.005)

    def test_stale(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,clear=True):
            root=Path(tmp)
            path,draft=root/'config.json',root/'draft.pack'
            draft.write_bytes(b'A')
            cfg=dict(args=['--draft-model','base'],env={})
            del self.samples['history']
            with patch.object(lab,'location',return_value=(path,draft)):
                lab.save(path,draft,self.samples)
                ok=copy.deepcopy(cfg)
                lab.apply_measured(ok,root,None,None,[],[])
                self.assertEqual(ok['args'][-1],str(draft))
                draft.write_bytes(b'B')
                warnings=[]
                lab.apply_measured(cfg,root,None,None,[],warnings)
                self.assertTrue(warnings)
                self.assertEqual(cfg['args'][-1],'base')


if __name__=='__main__':
    unittest.main()
