import unittest
import tempfile
from pathlib import Path
import numpy as np
from context_study import count,study
from geometry import properties,run

class Geometry(unittest.TestCase):
    def test_axes(self):
        self.assertEqual(properties(np.ones((1,5)))['axis_deg'],0)
        self.assertEqual(properties(np.ones((4,1)))['axis_deg'],90)
        self.assertIsNone(properties(np.ones((2,2)))['axis_deg'])

    def test_formats(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            for s in ['ImageId,ClassId,EncodedPixels\na.jpg,1,1 1 6 1 16 1\na.jpg,2,',
                      'ImageId_ClassId,EncodedPixels\na.jpg_1,1 1 6 1 16 1\na.jpg_2,-1']:
                (d/'train.csv').write_text(s)
                row=run(d/'train.csv',d,(4,4))[0]
                self.assertEqual((row['positive_frames'],row['components'],row['median_px']),(1,2,3))

    def test_aspp(self):
        for row in study():
            h,w,d=[row[k] for k in ('height','width','dilation')]
            offsets=[-d,0,d]
            valid=sum(0<=i+a<h and 0<=j+b<w for i in range(h) for j in range(w)
                      for a in offsets for b in offsets)
            self.assertEqual(count(h,w,d),valid/(h*w))
