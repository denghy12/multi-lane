import json
import unittest

import numpy as np
from scipy.special import expit

from scripts.emotic.d9_clip_face_signal_eval import apply_calibration, fit_calibration, fold_ids
from scripts.emotic.d9_face_expected_gain_fit import fit_and_crossfit, infer


def example():
    rng = np.random.default_rng(167)
    n = 36
    ids = np.asarray([f'image_{i:02d}' for i in range(n)])
    owners = np.repeat(np.arange(n), 1 + (np.arange(n) % 3 == 0))
    face_available = rng.random(len(owners)) > .15
    face = rng.normal(size=(len(owners), 5))
    nonface = rng.normal(size=face.shape)
    fixed = np.where(face_available[:, None], .2*face + .8*nonface, nonface)
    adjusted = np.where(face_available[:, None], .25*face + .75*nonface, nonface)
    cosine = rng.uniform(-.5, .5, (n, 5))
    labels = (rng.random(face.shape) < expit(cosine[owners] * 5 + fixed)).astype(float)
    rows = dict(image_ids=ids, inverse=owners, reliable=face_available, text_cosine=cosine,
                targets=labels, face_prob=expit(face), nonface_prob=expit(nonface),
                fixed_logits=fixed, face_logits=adjusted, fold_ids=fold_ids(ids))
    rows['bce_gain'] = gains(rows)
    return rows


def gains(rows):
    owners = rows['inverse']
    def image_loss(key):
        logits = rows[key]
        person_bce = np.mean(np.logaddexp(0., logits) - rows['targets'] * logits, axis=1)
        return np.bincount(owners, weights=person_bce) / np.bincount(owners)
    return image_loss('fixed_logits') - image_loss('face_logits')


class NestedGainFitTest(unittest.TestCase):
    def test_changed_held_truth_cannot_change_outer_predictions(self):
        rows = example()
        _, baseline, _ = fit_and_crossfit(rows)
        held = rows['fold_ids'] == 1
        owners = rows['inverse']
        changed = {**rows, 'targets': np.where(held[owners, None], 1 - rows['targets'], rows['targets'])}
        changed['bce_gain'] = gains(changed)
        self.assertGreater(np.max(np.abs(rows['bce_gain'] - changed['bce_gain'])), 0.)
        _, modified, _ = fit_and_crossfit(changed)
        for arm in ('visual', 'visual_text'):
            np.testing.assert_array_equal(baseline[arm][held], modified[arm][held])

    def test_sealed_calibration_replay_and_inference_without_supervision(self):
        rows = example()
        x, owners, folds = rows['text_cosine'], rows['inverse'], rows['fold_ids']
        y = np.stack([rows['targets'][owners == i].mean(axis=0) for i in range(len(x))])
        prior_oof = np.empty_like(x)
        for k in np.unique(folds):
            keep = folds != k
            params = fit_calibration(x[keep], y[keep])
            prior_oof[~keep] = apply_calibration(params, x[~keep])
        state, _, report = fit_and_crossfit({**rows, 'calibrated_teacher': prior_oof})
        np.testing.assert_allclose(state['calibration'], fit_calibration(x, y), rtol=0, atol=1e-10)
        self.assertLessEqual(report['previous_oof_teacher_max_abs'], 1e-10)
        public = {key: val for key, val in rows.items() if key not in ('targets', 'fold_ids', 'bce_gain')}
        outputs = infer(public, json.loads(json.dumps(state)))
        for predictions in outputs.values():
            self.assertEqual(predictions.shape, (len(x), 2))
            self.assertTrue(np.isfinite(predictions).all())
            self.assertTrue((predictions >= 0).all())


if __name__ == '__main__':
    unittest.main()
