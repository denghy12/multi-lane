import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from multi_lane.track_a.d9_validation_perturbations import (
    VIEW_NAMES, ValidationPerturbations, build_validation_views, normalize_views,
)
from multi_lane.track_a.runner import build_transforms


def pattern(width, height):
    y, x = np.indices((height, width))
    return Image.fromarray(np.stack((x % 251, y % 251, (x + y) % 251), -1).astype(np.uint8))


class ValidationPerturbationsTest(unittest.TestCase):

    def test_center_bit_exact_and_flip_only_after_crop(self):
        _, reference = build_transforms("clip", input_mode="full")
        for width, height in ((259, 256), (256, 259), (421, 359), (359, 421)):
            with self.subTest(size=(width, height)):
                image = pattern(width, height)
                raw, _ = build_validation_views(image, None, uint8=True)
                views = normalize_views(raw.unsqueeze(0))[0]
                self.assertTrue(torch.equal(views[0], reference(image)))
                self.assertTrue(torch.equal(views[1], views[0].flip((-1,))))

    def test_independent_horizontal_and_vertical_offsets(self):
        image = pattern(256, 256)
        raw, _ = build_validation_views(image, (100, 100, 110, 110), uint8=True)
        offsets = {"center": (16, 16), "left": (8, 16), "right": (24, 16),
                   "up": (16, 8), "down": (16, 24)}
        for name, (x, y) in offsets.items():
            reference = TF.pil_to_tensor(image.crop((x, y, x + 224, y + 224)))
            self.assertTrue(torch.equal(raw[VIEW_NAMES.index(name)], reference), name)

    def test_common_eligibility_and_continuous_coordinate_boundaries(self):
        image = pattern(256, 256)
        _, eligible = build_validation_views(image, (24, 24, 232, 232), uint8=True)
        self.assertTrue(eligible)
        for box in ((23.999, 24, 232, 232), (24, 24, 232, 232.001),
                    (24, 25, 24, 26), (100, 100, 10, 10),
                    (-12, 50, -2, 70), (1, 2, np.nan, 4), None):
            _, eligible = build_validation_views(image, box, uint8=True)
            self.assertFalse(eligible, box)

        # Actual resized size is 256 x 258. Using a common 2.56 scale on y
        # would incorrectly admit the first person's y0 just below the window.
        image = pattern(100, 101)
        self.assertFalse(build_validation_views(image, (20, 9.78, 50, 50), uint8=True)[1])
        self.assertTrue(build_validation_views(image, (20, 9.80, 50, 50), uint8=True)[1])

    def test_people_and_labels_kept_even_when_box_is_invalid(self):
        class Source(SimpleNamespace):
            def __len__(self):
                return len(self.targets)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "people.png"
            pattern(256, 256).save(path)
            source = Source(train=False, splits=["val"], sample_ids=["val:a#0", "val:a#1"],
                            file_paths=[path, path], classes=list(range(26)), targets=[[4], [1, 7]],
                            body_bboxes=[None, (100, 100, 120, 120)])
            data = ValidationPerturbations(source, uint8=True)
            self.assertEqual(len(data), 2)
            a, b = data[0], data[1]
            self.assertEqual((a["eligible"], b["eligible"]), (False, True))
            self.assertEqual(b["sample_id"], source.sample_ids[1])
            self.assertEqual(b["target"].nonzero().flatten().tolist(), [1, 7])
            self.assertTrue(torch.equal(a["views"], b["views"]))
            expected, _ = build_validation_views(pattern(256, 256), None)
            self.assertTrue(torch.equal(normalize_views(b["views"]), expected))
