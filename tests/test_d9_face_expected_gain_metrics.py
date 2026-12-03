import unittest

import numpy as np

from scripts.emotic.d9_face_expected_gain_metrics import evaluate


def example():
    inverse = np.array([1, 0, 2, 0, 3, 4])
    reliable = np.array([True, True, True, False, False, True])
    targets = np.ones((len(inverse), 5))
    targets[inverse == 1] = 0.
    fixed = np.zeros_like(targets)
    face = fixed.copy()
    face[reliable] = 1.
    rows = dict(image_ids=np.arange(5), sample_ids=np.arange(len(inverse)), inverse=inverse,
                eligible=np.array([True, True, False, False, True]),
                choose_face=np.array([True, True, False, False, False]),
                reliable=reliable, targets=targets, fixed_logits=fixed, face_logits=face)
    visual = np.array([[.03,.01], [.01,.03], [.02,.01], [.99,.01], [.01,.01]])
    return rows, dict(visual=visual, visual_text=visual.copy())


class ExpectedGainMetricsTest(unittest.TestCase):
    def test_original_decisions_and_grouped_paired_interval(self):
        rows, preds = example()
        report, arrays = evaluate(rows, preds, smoke=True)
        self.assertEqual((report['images'], report['reliable_images'], report['eligible_images']), (5,4,3))
        expected = [True, False, False, False, False]
        np.testing.assert_array_equal(arrays['visual_choose_face'], expected)
        np.testing.assert_array_equal(arrays['visual_all_reliable_choose_face'], [True,False,True,False,False])
        np.testing.assert_array_equal(arrays['visual_logits'],
                                      np.where(np.array(expected)[rows['inverse'], None],
                                               rows['face_logits'], rows['fixed_logits']))
        saving = np.log(2.) - np.logaddexp(0., -1.)
        observed = report['policies']['visual']
        self.assertEqual((observed['n_selected'], observed['wins'], observed['losses']), (1,1,0))
        self.assertAlmostEqual(observed['selected_mean_gain'], saving/2)
        self.assertAlmostEqual(observed['delta_bce_vs_fixed'], -saving/10)
        rng = np.random.default_rng(1)
        ref = []
        for _ in range(report['bootstrap_draws']):
            ref.append(-saving/2 * np.mean(rng.integers(5, size=5) == 0))
        np.testing.assert_allclose(report['contrasts']['visual_minus_fixed']['image_bce_ci95'],
                                   np.quantile(ref, [.025,.975]), atol=1e-13)
        for field in ('mAP_ci95', 'image_bce_ci95'):
            np.testing.assert_array_equal(report['contrasts']['visual_text_minus_visual'][field], [0.,0.])

    def test_empty_cut_and_label_flip(self):
        rows, preds = example()
        flipped = dict(rows, targets=1.-rows['targets'])
        report, original = evaluate(rows, preds, smoke=True)
        revised, other = evaluate(flipped, preds, smoke=True)
        np.testing.assert_array_equal(original['visual_logits'], other['visual_logits'])
        self.assertEqual(revised['policies']['visual']['losses'], report['policies']['visual']['wins'])
        rows['eligible'][:] = False
        rows['choose_face'][:] = False
        empty, arrays = evaluate(rows, preds, smoke=True)
        self.assertIsNone(empty['forecast']['visual_text']['eligible']['mae_net'])
        self.assertIsNone(empty['policies']['visual_text']['win_rate'])
        np.testing.assert_array_equal(arrays['visual_text_logits'], rows['fixed_logits'])

    def test_negative_magnitude_rejected(self):
        rows, preds = example()
        preds['visual_text'][0, 1] = -1.
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            evaluate(rows, preds, smoke=True)


if __name__ == '__main__':
    unittest.main()
