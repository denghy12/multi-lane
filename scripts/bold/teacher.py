"""BoLD CLIP views, nested movie-held-out G teachers and untouched Val predictions."""
import argparse
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.special import expit
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

from multi_lane.track_a import openai_clip_model, runner as r
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.r1_crossvit_experiment import write, read
from scripts.bold.data import BASE, Data, directory
from scripts.emotic.d9_cocoer_vi_teacher import ContextImages
from scripts.emotic.d9_vi_repair_teacher import TRAINING, fit_model, temperature
from scripts.emotic.d9_viewclip_capture import PROMPTS
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.run_d9_relation_training import save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths

FEATURES = BASE / "frozen_clip"
SHARDS = 8


class Pixels:
    def __init__(self, split, rank):
        self.data = Data(split)
        self.rows = list(range(rank, len(self.data), SHARDS))
        self.transform = ContextImages(None, []).transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        d, i = self.data, self.rows[index]
        with Image.open(d.file_paths[i]) as im:
            full = im.convert("RGB")
        return (i, self.transform(full), self.transform(d._crop_person(full, d.body_bboxes[i])),
                self.transform(d._crop_face(full, i)), d.face_reliable[i])


@torch.inference_mode()
def encode(rank):
    from open_clip.tokenizer import tokenize
    r.set_seed(1, False)
    path = input_paths().clip_checkpoint
    assert sha256_file(path) == OPENAI_VIT_B16_SHA256
    model = openai_clip_model.build_model(torch.jit.load(
        str(path), map_location="cpu").state_dict()).float().eval().cuda().requires_grad_(False)
    text = normalize(model.encode_text(tokenize(list(PROMPTS)).cuda()).float(), dim=-1).cpu().numpy()
    for split in ["train", "val"]:
        dest = FEATURES / f"{split}_{rank}.npz"
        if dest.with_suffix(".json").exists():
            assert read(dest.with_suffix(".json"))["sha256"] == sha256_file(dest)
            continue
        data = Pixels(split, rank)
        rows, features = [], []
        for i, full, person, face, mask in DataLoader(data, batch_size=20, num_workers=2,
                                                     prefetch_factor=1, pin_memory=True):
            batch = torch.cat((full, person, face[mask]))
            z = normalize(model.encode_image(batch.cuda()).float(), dim=-1).cpu()
            n = len(i)
            out = torch.zeros(n, 3, 512)
            out[:, 0], out[:, 1], out[mask, 2] = z[:n], z[n:2*n], z[2*n:]
            features.append(torch.cat((out.flatten(1), mask.float()[:, None]), 1))
            rows.extend(i.tolist())
        assert rows == data.rows
        x = torch.cat(features).numpy()
        assert np.isfinite(x).all() and x.shape == (len(data), 1537)
        save_npz(dest, text=text, rows=np.array(rows), x=x,
                 ids=np.asarray(data.data.sample_ids)[rows])
        write(dest.with_suffix(".json"), dict(sha256=sha256_file(dest), pixels=len(data)))
        print("encoded", split, rank, len(rows), flush=True)


@lru_cache(maxsize=2)
def bank(split):
    src = Data(split)
    x = torch.zeros(len(src), 1537)
    seen = np.zeros(len(src), int)
    text = None
    for i in range(SHARDS):
        path = FEATURES / f"{split}_{i}.npz"
        if read(path.with_suffix(".json"))["sha256"] != sha256_file(path):
            raise ValueError(path)
        with np.load(path) as z:
            rows = z["rows"]
            np.testing.assert_array_equal(z["ids"], np.asarray(src.sample_ids)[rows])
            if text is not None:
                np.testing.assert_allclose(text, z["text"], rtol=0, atol=1e-5)
            text = z["text"]
            x[rows] = torch.from_numpy(z["x"])
            seen[rows] += 1
    assert (seen == 1).all()
    np.testing.assert_array_equal(x[:, -1], src.face_reliable)
    assert not torch.count_nonzero(x[x[:, -1] == 0, 1024:1536])
    return src, x, torch.from_numpy(text)


def fit(job):
    mode, t, outer = job
    dest = directory(mode) / "teachers" / f"task{t}" / f"fold{outer}.pt"
    if dest.with_suffix(".json").exists():
        assert read(dest.with_suffix(".json"))["sha256"] == sha256_file(dest)
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, x, vocab = bank("train")
    smoke = mode == "smoke"
    rows, _ = data.people(t, smoke=smoke)
    fold = data.folds
    cols = list(r.task_indices(t))
    y = torch.tensor([[int(c in target) for c in cols] for target in data.targets], dtype=torch.float32)
    # The held-out roster also includes unscored people, but they never receive a loss.
    rows = np.array(rows)
    train = rows[fold[rows] != outer]
    held = np.flatnonzero(fold == outer)
    assert not np.intersect1d(held, train).size

    def train_on(ix):
        return fit_model("align", x[ix], y[ix], vocab[cols], torch.device("cpu"),
                         1 if smoke else TRAINING["epochs"])

    model = train_on(train)
    scale = 1.
    if outer >= 0:
        inner = (outer+1) % 7
        cal, fit_rows = train[fold[train] == inner], train[fold[train] != inner]
        assert len(cal) and len(fit_rows)
        nested = train_on(fit_rows)
        with torch.no_grad():
            scale = temperature(nested(x[cal]).numpy(), y[cal].numpy())
        prediction = x[held]
    else:
        prediction = bank("val")[1]
    with torch.no_grad():
        logits = model(prediction)
    save_atomic(dest, dict(state=model.state_dict(), logits=logits))
    write(dest.with_suffix(".json"), dict(task=t, outer=outer, temperature=scale,
          people=len(train), sha256=sha256_file(dest)))
    print(mode, t, outer, len(train), scale, flush=True)


def assemble(mode, t):
    data, _, _ = bank("train")
    val = bank("val")[0]
    root = directory(mode) / "teachers" / f"task{t}"
    rows = data.people(t, smoke=mode == "smoke")[0]
    cols = r.task_indices(t)
    y = np.array([[int(c in data.targets[i]) for c in cols] for i in rows])
    logits = np.full((len(data), len(cols)), np.nan)
    scales = np.ones((len(data), 1))
    for outer in range(-1, 7):
        path = root / f"fold{outer}.pt"
        record = read(path.with_suffix(".json"))
        assert sha256_file(path) == record["sha256"]
        z = torch.load(path, map_location="cpu", weights_only=True)["logits"].double().numpy()
        if outer == -1:
            val_z = z
        else:
            ix = data.folds == outer
            logits[ix] = z
            scales[ix] = record["temperature"]
    assert np.isfinite(logits).all() and np.isfinite(val_z).all()
    global_t = temperature(logits[rows], y)
    for src, split, probs in [(data, "train", expit(logits/scales)), (val, "val", expit(val_z/global_t))]:
        save_npz(root/f"{split}.npz", q=probs, ids=np.array(src.sample_ids), slot=src.folds,
                 face=np.array(src.face_reliable), temperature=global_t)
    print("calibrated", mode, t, global_t, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.rank is not None:
        encode(args.rank)
    else:
        for mode in ("smoke", "formal"):
            tasks = range(2 if mode == "smoke" else 8)
            with ProcessPoolExecutor(max_workers=8 if mode == "smoke" else 12, mp_context=get_context("spawn")) as pool:
                jobs = [(mode, t, f) for t in tasks for f in range(-1, 7)]
                list(pool.map(fit, jobs))
            for t in tasks:
                assemble(mode, t)
