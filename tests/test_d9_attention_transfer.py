import unittest
from unittest.mock import Mock
import torch

from scripts.emotic.d9_attention_capture import observe, summaries
from scripts.emotic.d9_attention_fit import scores
from multi_lane.track_a.summary_logit_fusion import masked_weights


class AttentionTransferTest(unittest.TestCase):
    def test_receiver_preserves_existing_selector_consumer(self):
        observed, native = {}, {}
        def block(*args, **kwargs):
            kwargs['selector_spatial_weights'].update({2:'original'})
            return 31
        self.assertEqual(observe(block,observed)(0,0,0,[2],9,selector_spatial_weights=native),31)
        self.assertEqual(native,observed)
        native.pop(2)
        self.assertEqual(observed,{2:'original'})

    def test_other_layers_untouched(self):
        block=Mock(return_value=42)
        self.assertEqual(observe(block,{})(0,0,0,[0],8),42)
        block.assert_called_once_with(0,0,0,[0],8)

    def test_concentrated_and_flat_attention(self):
        x=torch.zeros(2,196)
        x[0]=1/196
        x[1,12]=1
        torch.testing.assert_close(summaries(x),torch.tensor([[20/196,1],[1.,0.]]))

    def test_initial_and_missing_face(self):
        x=scores(torch.zeros(2,2))
        self.assertEqual(x.tolist(),[[1.,0,0],[1.,0,0]])
        w=masked_weights(x,torch.tensor([True,False]))
        self.assertGreater(w[0,0].item(),.5)
        self.assertEqual(w[1,2].item(),0)
