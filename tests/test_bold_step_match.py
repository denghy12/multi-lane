import unittest
from scripts.bold.step_match import runs,GRID,JOINT,BASE,LAST,SIZES


class StepMatch(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual((GRID[BASE],GRID[LAST]),(.003,.009))
        for p in SIZES:
            pairs=runs(p)
            self.assertEqual(len(pairs),len(set(pairs)))
            self.assertEqual(len(pairs),11 if p==JOINT else 3)
            for i in (range(6) if p==JOINT else (2,5)):
                self.assertIn((i,i),pairs)
                self.assertIn((BASE,i),pairs)

    def test_immutable_baseline(self):
        from scripts.bold.fusion import fit
        with self.assertRaises(ValueError):
            fit('formal',0,train_step=.009)
