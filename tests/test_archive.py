import unittest
from archive import conditional_dice
from evaluate import scores
import numpy as np


class TestArchive(unittest.TestCase):
    def test_empty_pairs(self):
        for size in (0,1,2,3,4):
            gt=np.ones(4,dtype=bool)
            pred=np.arange(4)<size
            value=scores(gt,pred)[-1]
            self.assertAlmostEqual(conditional_dice((3+value)/4),value)

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            conditional_dice(.5)

    def test_mask_folders(self):
        from compare_masks import compare
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from PIL import Image
        with TemporaryDirectory() as root:
            d=Path(root)
            for s in ['gt','pred']:
                for c in range(1,5):
                    path=d/s/str(c)
                    path.mkdir(parents=True)
                    Image.new('L',(3,3),255 if s=='gt' and c==1 else 0).save(path/'a.png')
            row=compare(d/'gt',d/'pred',d/'result')[-1]
            self.assertEqual(row['dice_all'],.75)
            self.assertEqual(row['dice_nonempty'],0)
