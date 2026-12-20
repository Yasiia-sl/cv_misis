import csv
from pathlib import Path
import unittest
import numpy as np
from expert import read_labels, shifts, summarize


class ExpertTest(unittest.TestCase):
    def test_answers(self):
        rows = read_labels(Path(__file__).resolve().parents[1]/'annotations')
        self.assertEqual(len(rows),100)
        self.assertEqual(sum(r['expert_shape']=='Вытянутая' for r in rows),58)

    def test_no_wrap(self):
        mask=np.zeros((4,4),dtype=bool)
        mask[-1,0]=mask[0,1]=True
        self.assertEqual(shifts(mask),[0,0])

    def test_strip(self):
        mask=np.zeros((6,6),dtype=bool)
        mask[1:5,1:3]=True
        self.assertEqual(shifts(mask),[.75,.5])

    def test_summaries(self):
        folder=Path(__file__).resolve().parents[1]/'results/expert'
        with (folder/'regions.csv').open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        for r in rows:
            r['right_worse']=int(r['right_worse'])
            self.assertAlmostEqual(abs(float(r['down'])-float(r['right'])),float(r['gap']))
        with (folder/'summary.csv').open(encoding='utf8') as f:
            stored=list(csv.DictReader(f))
        for row,ref in zip(summarize(rows),stored,strict=True):
            for k,v in row.items():
                if k in ('class_id','shape'):
                    self.assertEqual(v, ref[k])
                else:
                    self.assertAlmostEqual(float(ref[k]),float(v))
