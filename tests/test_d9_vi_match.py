import unittest

from scripts.emotic.d9_vi_match import BASE, GRID, TRAIN, TARGET, pick


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(train=a, step=b, last=0) for a in TRAIN for b in GRID]

    def test_complete(self):
        with self.assertRaises(ValueError):
            pick(self.rows[:-1])

    def test_inference_and_train_separate(self):
        for r in self.rows:
            if r['step'] == .002 and r['train'] == BASE:
                r['last'] = 1
            if r['step'] == .001 and r['train'] == TARGET:
                r['last'] = 2
        self.assertEqual(pick(self.rows),[(BASE,BASE),(BASE,.002),(TARGET,.001)])

    def test_tie_keeps_existing(self):
        self.assertEqual(pick(self.rows),[(BASE,BASE)]*3)
