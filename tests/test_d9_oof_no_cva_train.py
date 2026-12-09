from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from multi_lane.track_a.d9_joint_data import JointEMOTIC
from multi_lane.track_a.runner import compute_asymmetric_training_loss, compute_training_loss
from scripts.emotic.d9_oof_no_cva_train import PairData, native_update


class TrainingTests(unittest.TestCase):
    def test_optimized_dataset_replays_joint_receiver_pixels_and_rng(self):
        transform = transforms.Compose([transforms.RandomResizedCrop(8), transforms.RandomHorizontalFlip(),
                                        transforms.ToTensor()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'main.png'
            Image.frombytes('L', (16,16), bytes(range(256))).convert('RGB').save(path)
            source = SimpleNamespace(file_paths=[path]*2, body_bboxes=[(2,1,14,12)]*2, train=True,
                                     transforms_by_view={k: (transform, transforms.ToTensor())
                                                         for k in ('full','person','face')},
                                     _crop_person=lambda img, box: img.crop(box),
                                     _crop_face=lambda img, i: img.crop((4,3,10,9)),
                                     targets=[[0],[1]], classes=['one','two'],
                                     face_training_valid=[True,False], face_reliable=[False,True])
            torch.manual_seed(541)
            historical = [JointEMOTIC.__getitem__(source, i) for i in range(2)]
            endpoint = torch.get_rng_state()
            torch.manual_seed(541)
            data = PairData(source, [0,1], [0,1])
            for i, (views, y) in enumerate(historical):
                p, f, target, valid, rel = data[i]
                self.assertTrue(torch.equal(views['person'], p) and torch.equal(views['face'], f))
                self.assertTrue(torch.equal(target, y.float()))
                self.assertEqual((valid, rel), (i == 0, i == 1))
            self.assertTrue(torch.equal(endpoint, torch.get_rng_state()))

    def test_separate_views_and_face_loss_mask(self):
        class Lane(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Parameter(torch.tensor(.6))
                self.adapter = nn.Parameter(torch.tensor(.1))

            def lane_logits(self, value, all_seen_lanes):
                return ((self.head+self.adapter) * value)[:,None]

        p = torch.tensor([[.1,.4],[.6,.3],[-.5,-.1]])
        f = torch.tensor([[.4,-.2],[8.,-8.],[.7,.4]])
        target = torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
        valid = torch.tensor([True,False,True])
        models = {name: Lane() for name in ('person','face')}
        primary = [m.head for m in models.values()]
        adapters = [m.adapter for m in models.values()]
        expected = {}
        for name, pixels, y in [('person',p,target), ('face',f[valid],target[valid])]:
            logits = models[name].lane_logits(pixels, False)[:,0]
            expected[name] = [torch.autograd.grad(
                loss(logits,y,[0,1],1.,'legacy_full_zero'), param, retain_graph=True)[0]
                for loss, param in [(compute_training_loss,models[name].head),
                                    (compute_asymmetric_training_loss,models[name].adapter)]]
        opt = torch.optim.SGD([*primary,*adapters], lr=.02)
        with patch.object(torch.Tensor, 'cuda', lambda self, **kw: self):
            native_update((p,f,target,valid,valid), models, (primary,adapters),opt,[0,1],'fp32')
        for name, model in models.items():
            for grad, value in zip(expected[name], (model.head.grad, model.adapter.grad)):
                torch.testing.assert_close(value, grad, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
