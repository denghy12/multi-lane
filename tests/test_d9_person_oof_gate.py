import unittest
from types import SimpleNamespace

import torch

from scripts.emotic.d9_oof_shrink_model import build as build_image
from scripts.emotic.d9_person_oof_model import build


class PersonRoutingTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(33)
        self.rng = rng
        self.heads = (torch.randn(3, 5, 512, generator=rng, dtype=torch.double),
                      torch.randn(3, 5, generator=rng, dtype=torch.double))
        self.stage = SimpleNamespace(
            cls=torch.randn(5, 3, 512, generator=rng, dtype=torch.double),
            roster_reliable=torch.tensor([True, True, False, False, True]),
            roster_inverse=torch.tensor([0, 0, 0, 1, 2]),
            score_rows=torch.tensor([1, 0, 3, 4]), inverse=torch.tensor([0, 0, 1, 2]),
            image_ids=['group', 'no_face', 'face'])

    @torch.no_grad()
    def test_person_gate_matches_initial_and_single_person_image_baselines(self):
        person = build(*self.heads)
        image = build_image(*self.heads, alpha=1.)
        initial, raw = person.person_forward(self.stage)
        self.assertEqual(tuple(raw.shape), (4, 3, 512))
        torch.testing.assert_close(initial, image(self.stage)[0], atol=1e-9, rtol=0)
        person.pca_basis.normal_(generator=self.rng)
        person.pca_center.normal_(generator=self.rng)
        person.network[-1].weight.normal_(std=.02, generator=self.rng)
        image.load_state_dict(person.state_dict())
        out, raw = person.person_forward(self.stage)
        own_image, image_gates = image(self.stage)
        torch.testing.assert_close(raw[2:], image_gates[1:])
        torch.testing.assert_close(out[2:], own_image[2:], atol=1e-9, rtol=0)
        self.assertFalse(torch.allclose(raw[0], raw[1]))

        altered = SimpleNamespace(**vars(self.stage))
        altered.cls = self.stage.cls.clone()
        altered.cls[0, 1] += 25.
        altered.cls[~altered.roster_reliable, 2] += 1000.
        changed, changed_raw = person.person_forward(altered)
        for row in (0, 2, 3):
            torch.testing.assert_close(raw[row], changed_raw[row])
            torch.testing.assert_close(out[row], changed[row])
        self.assertFalse(torch.allclose(raw[1], changed_raw[1]))
        effective = person.effective(raw, self.stage.roster_reliable[self.stage.score_rows])
        self.assertTrue((effective[2, 2] == 0).all())
        torch.testing.assert_close(effective.sum(dim=1), torch.ones_like(effective[:, 0]))


if __name__ == '__main__':
    unittest.main()
