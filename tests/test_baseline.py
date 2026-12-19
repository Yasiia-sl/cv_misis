from tempfile import TemporaryDirectory
import unittest
import csv
from baseline import run,labels
from pathlib import Path
from PIL import Image

class TestBaseline(unittest.TestCase):
    def test_pipeline(self):
        with TemporaryDirectory() as root:
            d=Path(root)
            lines=['ImageId,ClassId,EncodedPixels']
            for i in range(96):
                Image.new('L',(50,20),i).save(d/f'{i}.png')
                for c in range(4):
                    if i & (1<<c):
                        lines.append(f'{i}.png,{c+1},1 2')
            (d/'labels.csv').write_text('\n'.join(lines))
            run(d,d/'labels.csv',d/'out')
            with open(d/'out/test.csv') as f:
                self.assertEqual(len(list(csv.DictReader(f))),10)
            (d/'old.csv').write_text('ImageId_ClassId,EncodedPixels\n0.png_4,1 1\n1.png_3,-1')
            self.assertEqual(labels(d,d/'old.csv')[1].sum(),1)
