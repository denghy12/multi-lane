import itertools
import unittest

from scripts.emotic.d9_clef_context_capture import background_box, overlap, visible_box


class ContextMaskGeometry(unittest.TestCase):
    def test_project_visible_body_with_center_crop(self):
        size = (400, 200), (512, 256), (224, 224)
        self.assertEqual(visible_box((100, 30, 220, 160), *size), (0, 22, 138, 189))
        self.assertIsNone(visible_box((0, 0, 10, 10), *size))
        self.assertIsNone(visible_box((120, 130, 90, 150), *size))
        self.assertIsNone(visible_box((10, 10, float('nan'), 45), *size))

    def test_control_preserves_dimensions_and_avoids_all_people(self):
        target = (1, 1, 4, 3)
        other = (4, 0, 8, 5)
        patch = background_box(target, [target, other], (8, 6))
        self.assertEqual((patch[2] - patch[0], patch[3] - patch[1]), (3, 2))
        self.assertTrue(all(not overlap(patch, person) for person in (target, other)))
        self.assertIsNone(background_box((0, 0, 8, 6), [(0, 0, 8, 6)], (8, 6)))

    def test_edge_search_agrees_with_exhaustive_feasibility(self):
        size = (5, 4)
        blocks = [(0, 0, 2, 2), (1, 1, 3, 4), (3, 0, 5, 3), (0, 3, 5, 4), (4, 2, 5, 4)]
        for target in blocks:
            w, h = target[2] - target[0], target[3] - target[1]
            for n in range(len(blocks)):
                for others in itertools.combinations([b for b in blocks if b != target], n):
                    seen = (target, *others)
                    possible = any(not any(overlap((i, j, i + w, j + h), rect) for rect in seen)
                                   for i in range(size[0] - w + 1) for j in range(size[1] - h + 1))
                    self.assertEqual(background_box(target, seen, size) is not None, possible)


if __name__ == '__main__':
    unittest.main()
