"""Share decoded pixels and deterministic resized views across the eight workers."""
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from scripts.bold.data import Data, DATA, BASE
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.openai_clip_loader import sha256_file

ROOT = BASE / "pixels"


def fingerprint():
    return dict(rows=sha256_file(DATA / "annotations/train.jsonl"),
                transforms=sha256_file("multi_lane/track_a/runner.py"),
                dataset=sha256_file("scripts/bold/data.py"))


def locations(source):
    sizes = np.array([row["image_height"]*row["image_width"]*3 for row in source.face_records], dtype=np.int64)
    return np.r_[0, sizes.cumsum()]


def open_cache(source, mode):
    source.locations = locations(source)
    source.rgb = np.memmap(ROOT/"rgb.bin", dtype="uint8", mode=mode, shape=(int(source.locations[-1]),))
    source.stable = np.memmap(ROOT/"views.bin", dtype="uint8", mode=mode,
                              shape=(len(source), 3, 224, 224, 3))


def prepare(i):
    with Image.open(dataset.file_paths[i]) as im:
        full = im.convert("RGB")
    lo, hi = dataset.locations[i:i+2]
    dataset.rgb[lo:hi] = np.asarray(full).reshape(-1)
    images = [full, dataset._crop_person(full, dataset.body_bboxes[i]), dataset._crop_face(full, i)]
    for j, (v, image) in enumerate(zip(("full", "person", "face"), images)):
        ev = dataset.transforms_by_view[v][1]
        dataset.stable[i, j] = ev(image).permute(1, 2, 0).numpy()
    return i


class CachedTrain(Data):
    def __init__(self, check=True):
        super().__init__("train", packed=True)
        if check and read(ROOT / "ready.json") != fingerprint():
            raise ValueError("Stale TRAIN image cache")
        open_cache(self, "c")
        self.post = {}
        for view in ("person", "face"):
            aug, stable = self.transforms_by_view[view]
            if repr(aug.transforms[:2]) != repr(stable.transforms[:2]):
                raise ValueError("The cached transforms are no longer shared")
            self.post[view] = transforms.Compose(aug.transforms[2:])

    def __getitem__(self, i):
        raw = self.face_records[i]
        lo, hi = self.locations[i:i+2]
        rgb = self.rgb[lo:hi].reshape(raw["image_height"], raw["image_width"], 3)
        x = {"full": self.transforms_by_view["full"][0](Image.fromarray(rgb))}
        stable = self.stable[i]
        for j, v in enumerate(("full", "person", "face")):
            if j:
                x[v] = self.post[v](Image.fromarray(stable[j]))
            x["evidence_"+v] = torch.from_numpy(stable[j]).permute(2, 0, 1)
        x["evidence_face_reliable"] = torch.tensor(self.face_reliable[i], dtype=torch.bool)
        x["face_training_valid"] = torch.tensor(self.face_training_valid[i], dtype=torch.bool)
        y = torch.zeros(26, dtype=torch.long)
        y[self.targets[i]] = 1
        return x, y


def build():
    global dataset
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/"ready.json").exists():
        assert read(ROOT/"ready.json") == fingerprint()
        return
    torch.set_num_threads(1)
    dataset = Data("train", packed=True)
    open_cache(dataset, "w+")
    with ProcessPoolExecutor(max_workers=16) as pool:
        for i, j in enumerate(pool.map(prepare, range(len(dataset)), chunksize=20)):
            if i != j:
                raise RuntimeError("Incorrect cache order")
            if i % 2000 == 0:
                print(i, flush=True)
    dataset.rgb.flush()
    dataset.stable.flush()
    cached = CachedTrain(check=False)
    for i in np.random.default_rng(1).choice(len(dataset), 160, replace=False):
        torch.manual_seed(int(i))
        x, y = dataset[i]
        state = torch.get_rng_state()
        torch.manual_seed(int(i))
        q, z = cached[i]
        if (not torch.equal(state, torch.get_rng_state()) or not torch.equal(y, z)
                or any(not torch.equal(x[k], q[k]) for k in x)):
            raise ValueError(f"Changed crop, mask, RNG or target at {i}")
    write(ROOT/"ready.json", fingerprint())
    print("160 pixel, target, mask and worker RNG replays verified", flush=True)


if __name__ == "__main__":
    build()
