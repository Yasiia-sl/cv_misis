import unittest
import numpy as np
from rle import mask_to_rle,rle_to_mask
from rle_study import experiment,legacy

class RLETest(unittest.TestCase):
    def test_roundtrip(self):
        for i in range(4096):
            a=((i>>np.arange(12))&1).reshape(3,4)
            self.assertTrue(np.array_equal(a,rle_to_mask(mask_to_rle(a),a.shape)))

    def test_corners(self):
        a=np.array([[1,0,1],[0,0,1]])
        self.assertEqual(mask_to_rle(a),'1 1 5 2')
        self.assertEqual(legacy('6 1',(2,3)).sum(),0)
        self.assertEqual(rle_to_mask('6 1',(2,3))[1,2],1)
        for x in ('','-1',None,np.nan):
            self.assertEqual(rle_to_mask(x,(2,3)).sum(),0)

    def test_bad(self):
        for x in ['1 1 2','0 3','1 4 3 2','6 2','2 0']:
            with self.assertRaises(ValueError):
                rle_to_mask(x,(2,3))

    def test_geometry(self):
        for r in experiment():
            h=r['width'] if r['orientation']=='horizontal' else 128
            self.assertEqual(r['dice'],1 if r['decoder']=='corrected' else 1-1/h)
