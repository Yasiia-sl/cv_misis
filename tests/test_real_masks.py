import unittest
from sensitivity import score


class MaskTests(unittest.TestCase):
    def test_adjacent(self):
        self.assertEqual(score("1 1 2 2", (3,3))["runs"],1)

    def test_wrap(self):
        r=score("2 2",(2,2))
        self.assertEqual(r["dice_index"],.5)
        self.assertEqual(r["dice_down"],0)
        self.assertEqual(r["wrapped_px"],1)

    def test_last(self):
        r=score("3 2",(2,2))
        self.assertEqual(r["dice_index"],2/3)
        self.assertEqual(r["last"],1)

    def test_empty(self):
        with self.assertRaises(ValueError):
            score("",(2,2))
