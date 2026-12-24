import unittest

from scripts.emotic.d9_vi_step import BASE, GRID, SIZES, select


class SelectionTest(unittest.TestCase):
    def test_tie(self):
        curves = {p:[dict(step=x,last=1) for x in GRID] for p in SIZES}
        self.assertEqual(select(curves)['selected'],BASE)
        with self.assertRaises(ValueError):
            select({'b5c3': curves['b5c3']})

    def test_equal_protocol_weight(self):
        curves = {p:[dict(step=x,last=1 if x == .009 else 0) for x in GRID] for p in SIZES}
        curves['b5c3'][0]['last']=3
        result = select(curves)
        self.assertEqual(result['selected'],.009)
        self.assertEqual(result['per_protocol']['b5c3'],0)
