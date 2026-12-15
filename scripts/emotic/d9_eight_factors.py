"""Extend the eight matched Task 0 Full controls and rescore the historical archive."""
import argparse
import os
from dataclasses import asdict
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.emotic import d9_task0_factors as f
from scripts.emotic.d9_task0_factors import read, write, r, compact, digest

ROOT = Path("output/d9_eight_factors/seed1")
PREVIOUS = Path("../multi-lane-main-d9-task0-factors") / f.BASE / "formal"
CURRENT = f.D9 / "no_adapter/formal"
COUNTS = [5353, 4394, 861, 9931, 4352, 2536, 627, 1526]
ARMS = [*f.ARMS, "archive"]
SPLITS = ("val", "test")


def order_hash(names):
    return digest("\n".join(names).encode())


def replay_task0_sampler(train, history):
    # Task 0 did not persist the CPU RNG. Replay the loader's seed draws only.
    # Validation and Test consume one more draw each during the actual rescore.
    view = r.dataset_view(train, r.task_indices(0), include_sample_id=True)
    ids = [train.sample_ids[i] for i in view.indices]
    assert len(history) == 30 and len(ids) == COUNTS[0]
    loader = DataLoader(range(len(ids)), batch_size=64, shuffle=True, num_workers=0)
    for epoch in history:
        observed = [ids[i] for b in loader for i in b.tolist()]
        assert order_hash(observed) == epoch["order"], epoch["epoch"]


def load_compact(model, state):
    assert set(state) == set(compact(model))
    missing, extra = model.load_state_dict(state, strict=False)
    assert not extra and all(k.startswith("visual_encoder.") for k in missing)


def train_stage(model, source, task, arm, dest, smoke):
    joint, bf16 = arm[1] == "1", arm[2] == "1"
    classes = r.task_indices(task)
    train = r.dataset_view(source, classes, include_sample_id=True)
    assert len(train) == COUNTS[task]
    model.activate_task(task)
    _, _, groups = r.build_optimizer_groups(model, 0.)
    opt = torch.optim.Adam(groups, lr=.0125)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    scaler = torch.cuda.amp.GradScaler(enabled=not bf16)
    history = []
    for epoch in range(1, 2 if smoke else 31):
        start = time.monotonic()
        model.train()
        ids, pixels, losses, skips = [], f.hashlib.sha256(), [], 0
        # Only the joint stream has an explicit task/epoch seed.
        for step, (x, y, names) in enumerate(f.loader(train, joint, task*10000+epoch)):
            ids.extend(names)
            probe = x[:, :, ::16, ::16]
            if arm[0] == "1":
                probe = probe * torch.tensor(r.CLIP_IMAGE_STD)[None,:,None,None] + torch.tensor(
                    r.CLIP_IMAGE_MEAN)[None,:,None,None]
            pixels.update((probe*255).round().byte().numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16):
                logits = model.current_all_logits(x.cuda(non_blocking=True))
                loss = r.compute_training_loss(logits, y.cuda(non_blocking=True), classes, 1., "legacy_full_zero")
            before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            skips += int(scaler.get_scale() < before)
            losses.append(loss.item())
            if smoke and step == 1:
                break
        assert np.isfinite(losses).all() and len(set(ids)) == len(ids) == (128 if smoke else len(train))
        assert skips < len(losses)
        sched.step()
        row = dict(task=task, epoch=epoch, batches=len(losses), skipped=skips,
                   loss=float(np.mean(losses)), order=order_hash(ids), pixel_probe=pixels.hexdigest(),
                   seconds=time.monotonic()-start)
        history.append(row)
        write(dest/"history.json", history)
        print(arm, task, epoch, row["loss"], skips, round(row["seconds"],2), flush=True)
    return sum(h["skipped"] for h in history)


@torch.no_grad()
def score(model, source, task, dest, split, smoke):
    view = r.dataset_view(source, r.seen_indices(task), include_sample_id=True)
    ids, targets, scores = [], [], []
    model.eval()
    for step, (x, y, names) in enumerate(f.loader(view)):
        with torch.autocast("cuda", dtype=torch.float16):
            z = model.seen_logits(x.cuda(non_blocking=True))
        ids.extend(names)
        targets.append(y)
        scores.append(z.float().cpu().sigmoid())
        if smoke and step == 1:
            break
    p, y = torch.cat(scores), torch.cat(targets)
    assert torch.isfinite(p).all() and len(set(ids)) == len(ids) == (128 if smoke else len(view))
    result = asdict(r.compute_metrics(task, p, y, .5))
    np.savez_compressed(dest/(split+".npz"), ids=np.asarray(ids), targets=y.numpy(), scores=p.numpy())
    write(dest/(split+".json"), result)
    return result["mAP"]


def run(phase, arm):
    smoke = phase == "smoke"
    archive = arm == "archive"
    root = ROOT/phase/arm
    root.mkdir(exist_ok=True, parents=True)
    model, init = f.init_model()
    norm = "none" if archive or arm[0] == "0" else "clip"
    sources = {s: f.data(s, norm, not archive and arm[1]=="1").source for s in ("train", *SPLITS)}
    start = PREVIOUS/arm
    cfg = dict(phase=phase, arm=arm, seed=1, classes=r.CLASS_ORDER, train_counts=COUNTS,
               git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
               gpu=os.environ["CUDA_VISIBLE_DEVICES"], normalization=norm, eval_precision="fp16")
    if archive:
        cfg.update(source=str(f.OLD), mode="eval_only")
    else:
        orig = read(start/"config.json")
        assert orig["init_sha256"] == init and orig["arm"] == arm and orig["epochs"] == 30
        assert orig["normalization"] == norm and orig["seed"] == 1 and orig["adapter"] is False
        cfg.update(source=str(start), task0_config=orig, task0_sha256=digest((start/"task0.pt").read_bytes()))
        load_compact(model, torch.load(start/"task0.pt", map_location="cpu"))
        if arm[1] == "0":
            replay_task0_sampler(sources["train"], read(start/"history.json"))
    if (root/"config.json").exists():
        assert read(root/"config.json") == cfg
    write(root/"config.json", cfg)
    for task in range(2 if smoke else 8):
        dest = root/f"task{task}"
        dest.mkdir(exist_ok=True)
        if (dest/"done.json").exists():
            if not archive:
                load_compact(model, torch.load(dest/"model.pt", map_location="cpu"))
                model.restore_task(task)
                torch.set_rng_state(torch.load(dest/"rng.pt", map_location="cpu"))
            continue
        checks = {}
        skipped = 0
        if archive:
            state = torch.load(f.OLD/"checkpoints"/f"task{task}.pth", map_location="cpu")["model"]
            load_compact(model, {k:state[k] for k in compact(model)})
            model.restore_task(task)
            del state
        elif task:
            skipped = train_stage(model, sources["train"], task, arm, dest, smoke)
        else:
            skipped = read(start/"complete.json")["skipped"]
            write(dest/"history.json", read(start/"history.json"))
        if not archive:
            state = compact(model)
            torch.save(state, dest/"model.pt")
            if arm == "111" and (task == 0 or not smoke):
                ref = torch.load(CURRENT/"compact_checkpoints"/f"task{task}.pth", map_location="cpu")["branches"]["full"]
                checks["max_parameter_error"] = max(float((v.float()-ref[k].float()).abs().max()) for k,v in state.items())
                del ref
        scores = {s:score(model, sources[s], task, dest, s, smoke) for s in SPLITS}
        if not smoke:
            if archive:
                checks["test_delta"] = scores["test"]-read(f.OLD/"task_metrics.json")[task]["mAP"]
            elif task == 0:
                checks["task0_delta"] = max(abs(scores[s]-read(start/(s+".json"))["mAP"]) for s in SPLITS)
            if arm == "111":
                for s in SPLITS:
                    ref = read(CURRENT/"evaluation"/s/f"task{task}.json")["metrics"]["full"]["all"]
                    checks[s+"_delta"] = scores[s]-ref["mAP"]
        if not archive:
            torch.save(torch.get_rng_state(), dest/"rng.pt")
        row = dict(task=task, scores=scores, skipped=skipped, checks=checks)
        print("completed", arm, row, flush=True)
        write(dest/"done.json", row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["smoke","formal"])
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(args.phase, args.arm)
