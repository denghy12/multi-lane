import unittest

from multi_lane.track_a.runner import TASK_PROTOCOLS, config_task_sizes, seen_indices, task_indices
from scripts.emotic.d9_delayed_train import OUT, run_root


class DelayedProtocolTest(unittest.TestCase):
    def test_stages_cover_each_class_once(self):
        for name, widths in [('b10c4',[10,4,4,4,4]), ('b4c2',[4]+[2]*11)]:
            sizes = config_task_sizes(dict(protocol_id=f'emotic_{name}_v0.1',task_sizes=widths))
            self.assertEqual(sizes, TASK_PROTOCOLS[name])
            labels = []
            for t, width in enumerate(widths):
                new = task_indices(t,sizes)
                self.assertEqual(len(new),width)
                labels.extend(new)
                self.assertEqual(tuple(labels),seen_indices(t,sizes))
            self.assertEqual(labels,list(range(26)))

    def test_output_separation_and_legacy_default(self):
        self.assertEqual(run_root('b5c3','formal'),OUT/'formal')
        self.assertEqual(len({run_root(k,'formal') for k in ('b10c4','b4c2','b5c3')}),3)
        with self.assertRaises(ValueError):
            config_task_sizes(dict(protocol_id='emotic_b4c2_v0.1',task_sizes=TASK_PROTOCOLS['b10c4']))
