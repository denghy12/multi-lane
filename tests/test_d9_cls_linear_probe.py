from types import SimpleNamespace
import unittest

import numpy as np

from scripts.emotic.d9_cls_linear_probe import design_matrix, make_folds


class LinearCLSProbeTest(unittest.TestCase):
    def test_fixed_and_concatenated_cls_mask_the_same_face_rows(self):
        cls = np.zeros((2, 3, 512), dtype=np.float32)
        cls[:, :, 0] = (1, 2, 100)
        stage = SimpleNamespace(cls=cls, score_rows=np.arange(2), roster_reliable=[True, False])

        np.testing.assert_allclose(design_matrix('full', stage)[:, 0], [1, 1])
        np.testing.assert_allclose(design_matrix('fixed_cls', stage)[:, 0], [20.96, 1.2])
        np.testing.assert_array_equal(design_matrix('concat', stage)[:, ::512], [[1, 2, 100], [1, 2, 0]])
        np.testing.assert_array_equal(cls[:, 2, 0], [100, 100])

    def test_folds_share_original_image_assignment_and_have_label_support(self):
        counts = np.tile([2, 1], 6)
        inverse = np.repeat(np.arange(len(counts)), counts)
        labels = np.tile((inverse % 2 == 0)[:, None], (1, 5)).astype(np.float32)
        stage = SimpleNamespace(image_ids=np.arange(len(counts)), targets=labels, inverse=inverse)

        folds = make_folds(stage)
        np.testing.assert_array_equal(folds, make_folds(stage))
        np.testing.assert_array_equal(np.unique(folds), [0, 1, 2])
        for fold in range(3):
            training = labels[folds[inverse] != fold]
            self.assertTrue(training.any(axis=0).all())
            self.assertTrue((training == 0).any(axis=0).all())


if __name__ == '__main__':
    unittest.main()
