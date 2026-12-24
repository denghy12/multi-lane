"""Complete TRAIN out-of-fold predictions without training any visual model."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from multi_lane.track_a import runner as r
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read, write
from scripts.bold.capture import Images, source, capture_pixels, cpu_readout, fold_heads, save_npz
from scripts.bold.data import directory
from scripts.bold.fusion import load
from scripts.emotic import run_d9_relation_training as d9

ORIGINAL = directory("formal")
OUT = Path("output/bold_tune/seed1")


def extra_file(t, f):
    return OUT / "extra" / f"fold{f}" / f"task{t}.npz"


class CachedImages(Images):
    """Cache deterministic validation transforms on CPU by image within one movie fold."""
    def __init__(self, data, ids, cache):
        super().__init__(data, ids)
        self.cache = cache

    def __getitem__(self, i):
        key = self.names[i]
        if key not in self.cache:
            self.cache[key] = super().__getitem__(i)
        return self.cache[key]


def missing(data, fold, existing):
    present = set(existing)
    return [i for i, key in enumerate(data.images)
            if data.folds[i] == fold and key not in present]


@torch.inference_mode()
def capture(fold, smoke=False):
    data = source("train")
    arm = f"fold{fold}"
    base = ORIGINAL/"branches"/arm
    cfg = read(base/"config.json")
    assert cfg["arm"] == arm and cfg["seed"] == 1 and not cfg["smoke"]
    assert read(base/"training_complete.json")["tasks"] == 8
    model, cache = None, {}
    for t in range(1 if smoke else 8):
        start = time.monotonic()
        stage, heads = load("formal", t, arm, "train")
        dest = extra_file(t, fold)
        meta = dest.with_suffix(".json")
        if not smoke and meta.exists():
            record = read(meta)
            assert record["checkpoint"] == stage.identity["checkpoint"]
            assert record["sha256"] == sha256_file(dest)
            continue
        ids = missing(data, fold, stage.image_ids)
        if smoke:
            ids = ids[:64]
        images = CachedImages(data, ids, cache)
        assert (data.folds[images.roster] == fold).all()
        assert not set(images.names).intersection(stage.image_ids)
        if model is None:
            model = d9.load_evaluation_model(base, t).requires_grad_(False).eval()
        else:
            d9.restore(model, d9.read_state(base/"compact_checkpoints"/f"task{t}.pth", cfg, t), t)
            model.requires_grad_(False).eval()
        cols = (r.task_indices(t),)
        for new, old in zip(fold_heads(model, cols), heads):
            np.testing.assert_array_equal(new.cpu().numpy(), old)
        cls, logits = capture_pixels(model, images, cols, False, 32, 0)
        mask = np.asarray(data.face_reliable)[images.roster]
        logits[~mask, :, 2] = 0.
        np.testing.assert_allclose(cpu_readout(cls, mask, *heads, cols), logits, atol=1e-5, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1., atol=1e-5, rtol=0)
        rows = np.asarray(data.sample_ids)[images.roster]
        assert not any(set(cols[0]).intersection(data.targets[i]) for i in images.roster)
        if not smoke:
            expected = np.asarray(data.sample_ids)[data.folds == fold]
            np.testing.assert_array_equal(np.sort(np.r_[stage.roster_ids, rows]), np.sort(expected))
            save_npz(dest, cls=cls, ids=rows)
            write(meta, dict(sha256=sha256_file(dest), checkpoint=stage.identity["checkpoint"],
                             reused=len(stage.roster_ids), added=len(rows), fold=fold, task=t))
        print("fold", fold, "task", t, "existing", len(stage.roster_ids), "extra", len(rows),
              "seconds", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=range(7))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    r.set_seed(1, True)
    torch.use_deterministic_algorithms(True)
    capture(args.fold, args.smoke)
