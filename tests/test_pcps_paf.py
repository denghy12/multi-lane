import unittest

import numpy as np
import torch

from scripts.emotic.pcps_paf import candidates, center, residual_fit, selective


class TestPCPSFusion(unittest.TestCase):
    def test_roster(self):
        x = torch.tensor([[1., 3.], [6., 1.], [3., 5.]])
        private = center(x, torch.tensor([0, 1, 0]))
        torch.testing.assert_close(private[1], torch.zeros(2))
        torch.testing.assert_close(private[0], -private[2])
        torch.testing.assert_close(private[0], torch.tensor([-1., -1.]))

    def test_equal_image_mass(self):
        z = torch.tensor([[1., 0.], [2., 1.], [1., 4.]], dtype=torch.float64)
        ix = [0, 0, 1, 2]
        a = residual_fit(z, z[:, :1], z.new_ones(3), .5)
        b = residual_fit(z[ix], z[ix, :1], z.new_tensor([.5, .5, 1., 1.]), .5)
        torch.testing.assert_close(a, b)

    def test_null_person_cue(self):
        z = np.zeros((3, 2))
        e = z + 1
        preds, controls = candidates(e, z, z, z - 2., z,
                                     dict(mu=z[0], r0=z[:2], r1=z[:2]))
        for k, control in controls.items():
            np.testing.assert_array_equal(preds[k], e if control == 'E' else preds[control])

    def test_complementary_routes(self):
        e = np.array([[1., -2., 0.]])
        shift = np.array([[2., 1., 2.]])
        pred, ablate = selective(e, -e, .1*e, 2*e, shift)
        for source in ['teacher', 'correction', 'fusion']:
            pair = pred[source+'_agree'] + pred[source+'_other']
            np.testing.assert_allclose(pair, 2*e + .5*shift)
            self.assertEqual(ablate['mix_'+source+'_other'], 'text_0.1')
        np.testing.assert_array_equal(pred['teacher_agree'] - e, [[1., 0., 0.]])
