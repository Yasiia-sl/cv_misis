import unittest
import numpy as np
from evaluate import scores
from experiment import edges

class TestCV(unittest.TestCase):
    def test_overlap(self):
        a=np.array([True,False,True])
        self.assertEqual(scores(a,a[::-1]),(2,0,0,1,1))
        self.assertEqual(scores(a,np.roll(a,1)),(1,1,1,1/3,0.5))
        self.assertEqual(scores(a,~a)[-1],0)
        self.assertIsNone(scores(a & ~a,a & ~a)[-1])
        with self.assertRaises(ValueError):
            scores(a,a[:2])

    def test_offset(self):
        a=np.arange(100,dtype=float).reshape(10,10)
        np.testing.assert_array_equal(edges(a,0),edges(a+40,0))
