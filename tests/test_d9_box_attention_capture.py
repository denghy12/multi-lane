import unittest

import torch

from scripts.emotic.d9_box_attention_capture import patch_coverage


class FullBoxCoverageTest(unittest.TestCase):
    def test_box_matches_entire_center_crop(self):
        actual = patch_coverage((16, 16, 240, 240), (256, 256), (256, 256))
        torch.testing.assert_close(actual, torch.ones(196, dtype=torch.float64))

    def test_partial_cover_is_row_major_after_odd_rounding(self):
        actual = patch_coverage((32, 16, 40, 32), (257, 256), (257, 256))
        expected = torch.zeros(196, dtype=torch.float64)
        expected[1] = 0.5
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)

    def test_box_outside_the_actual_crop_has_no_mass(self):
        actual = patch_coverage((0, 0, 15, 15), (512, 512), (256, 256))
        torch.testing.assert_close(actual, torch.zeros(196, dtype=torch.float64))

    def test_uniform_attention_matches_visible_area(self):
        actual = patch_coverage((100, 40, 230, 152), (511, 357), (366, 256))
        attention = torch.full_like(actual, 1 / 196)
        self.assertGreater(float(actual.sum()), 0)
        torch.testing.assert_close((actual * attention).sum(), actual.mean())


if __name__ == '__main__':
    unittest.main()
