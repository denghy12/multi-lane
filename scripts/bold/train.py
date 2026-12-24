"""Train the historical Full-only baseline and one complete or OOF three-view path."""
import argparse
import fcntl
import os
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a import runner as r
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit import compact, restore_rng, rng_state
from multi_lane.track_a.r1_crossvit_experiment import write, read
from scripts.emotic import run_d9_relation_training as d9
from scripts.emotic.d9_equal_update_budget import check_epoch_budget
from scripts.emotic.d9_full_train_oof_stage1 import write_identity
from scripts.emotic.d9_sample_training import describe_cohort
from scripts.emotic.run_r1_frozen_cross_view import input_paths
from scripts.bold.data import Data, DATA, PackedLoader, directory


def config_for(arm, smoke, budgets):
    inputs = input_paths()
    legacy = arm == "multilane"
    cfg = dict(arm=arm, seed=1, dataset="BoLD", smoke=smoke, protocol=os.environ.get("BOLD_PROTOCOL","B5-C3"),
               task_sizes=list(r.TASK_SIZES), epochs=1 if smoke else 30,
               workers=2, batch_size=64, micro_batch_size=64, lr=.0125, weight_decay=0.,
               optimizer="Adam", scheduler="cosine", clip_checkpoint=str(inputs.clip_checkpoint),
               clip_checkpoint_sha256=sha256_file(inputs.clip_checkpoint),
               train_sha256=sha256_file(DATA / "annotations/train.jsonl"),
               val_sha256=sha256_file(DATA / "annotations/val.jsonl"))
    if legacy:
        cfg.update(mode="legacy", precision="fp16", initialization_threads=72,
                   adapter=False, normalization="none", loss="legacy_full_zero")
    else:
        cfg.update(mode="sample_full" if arm == "full" else "sample_holdout",
                   precision="bf16", initialization_threads=2, normalization="clip",
                   branches_only=True, protect_branches=True, branches=d9.branch_configs(inputs),
                   equal_updates=dict(mode="match_full_epoch_size", tasks=budgets))
    return cfg


def legacy_epoch(model, source, rows, task, epoch, optimizer, scaler):
    classes = r.task_indices(task)
    loader = DataLoader(r.LabelView(source, rows, classes), batch_size=64, shuffle=True,
                        pin_memory=True, num_workers=2, prefetch_factor=1)
    losses, skipped = [], 0
    model.train()
    start = time.monotonic()
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model.current_all_logits(x.cuda(non_blocking=True))
            loss = r.compute_training_loss(logits, y.cuda(non_blocking=True), classes,
                                           1., "legacy_full_zero")
        before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < before)
        losses.append(loss.item())
    if not np.isfinite(losses).all() or skipped == len(losses):
        raise FloatingPointError("Unstable Full model")
    return dict(task=task, epoch=epoch, loss=float(np.mean(losses)), skipped=skipped,
                updates=len(losses)-skipped, examples=len(rows), seconds=time.monotonic()-start,
                lr=optimizer.param_groups[0]["lr"])


@torch.no_grad()
def legacy_score(model, task, source, root):
    model.eval()
    view = r.LabelView(source, range(len(source)), r.seen_indices(task), True)
    ids, ys, scores = [], [], []
    for x, y, names in DataLoader(view, batch_size=64, num_workers=2, pin_memory=True):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model.seen_logits(x.cuda(non_blocking=True))
        scores.append(logits.float().cpu().sigmoid())
        ids.extend(names)
        ys.append(y)
    p, y = torch.cat(scores), torch.cat(ys)
    if ids != source.sample_ids or not torch.isfinite(p).all():
        raise RuntimeError("Full-only validation failed")
    dest = root / "val"
    dest.mkdir(exist_ok=True)
    np.savez(dest / f"task{task}.npz", ids=np.asarray(ids), targets=y.numpy(), scores=p.numpy())
    mask = y.bool().any(1)
    print("Val mAP", task, r.compute_metrics(task, p[mask], y[mask], .5).mAP, flush=True)
    # The historical trajectory drew two DataLoader base seeds after each task.
    # Preserve the second draw without reading or evaluating hidden Test labels.
    torch.empty((), dtype=torch.int64).random_()


def run(mode, arm, root):
    legacy = arm == "multilane"
    smoke = mode == "smoke"
    tasks = range(min(2,len(r.TASK_SIZES)) if smoke else len(r.TASK_SIZES))
    fold = int(arm[4:]) if arm.startswith("fold") else None
    if not legacy and os.environ.get("BOLD_CACHE") == "1":
        from scripts.bold.cache import CachedTrain
        source = CachedTrain()
        print("Using verified deterministic image cache", flush=True)
    else:
        source = Data("train", legacy=legacy, packed=not legacy)
    val = Data("val", legacy=True) if legacy else None
    budgets, rosters = {}, []
    for t in tasks:
        ids, size = source.people(t, fold, smoke)
        rosters.append(ids)
        budgets[str(t)] = dict(examples=size, updates=(size+63)//64, last_batch_size=(size-1)%64+1)
        write_identity(root / f"cohort{t}.json", describe_cohort(source, ids, r.task_indices(t)))
    cfg = config_for(arm, smoke, budgets)
    write_identity(root / "config.json", cfg)
    torch.use_deterministic_algorithms(True)
    r.set_seed(1, True)
    if legacy:
        torch.set_num_threads(72)
        model = r.MultiLaneModel(r.load_openai_clip_visual(Path(cfg["clip_checkpoint"])),
                                 r.TASK_SIZES, adapter_mode="disabled").float().cuda()
        torch.set_num_threads(2)
    else:
        torch.set_num_threads(2)
        model = d9.make_model(cfg)
        d9.DataLoader = PackedLoader
        if os.environ.get("BOLD_GRAPH") == "1":
            from scripts.bold.graph import Steps
            d9.update_batch = Steps()
            print("Using CUDA graph for complete BF16 batches", flush=True)
    recovery = root / "latest.pth"
    for t in tasks:
        final = root / "compact_checkpoints" / f"task{t}.pth"
        if final.exists():
            state = d9.read_state(final, cfg, t)
            if legacy:
                missing, extra = model.load_state_dict(state["model"], strict=False)
                if extra or any(not n.startswith("visual_encoder.") for n in missing):
                    raise ValueError("Full checkpoint mismatch")
                model.restore_task(t)
            else:
                d9.restore(model, state, t)
            restore_rng(state["rng"])
            continue
        model.activate_task(t)
        if legacy:
            if t == 0:
                params = [p for p in model.parameters() if p.requires_grad]
                if sum(p.numel() for p in params) != 689178:
                    raise ValueError("Historic model size changed")
                sha = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in params))
                write_identity(root / "initial.json", dict(sha256=sha.hexdigest()))
            _, _, groups = r.build_optimizer_groups(model, 0.)
            opt = torch.optim.Adam(groups, lr=.0125, weight_decay=0.)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
            scaler = torch.cuda.amp.GradScaler()
        else:
            primary, adapters, opt, sched = d9.optimizer_for_task(model, cfg, t)
        history = []
        if recovery.exists():
            state = d9.read_state(recovery, cfg)
            if state["task"] == t:
                if legacy:
                    model.load_state_dict(state["model"], strict=False)
                    scaler.load_state_dict(state["scaler"])
                else:
                    d9.restore(model, state, t)
                opt.load_state_dict(state["optimizer"])
                sched.load_state_dict(state["scheduler"])
                history = state["history"]
                restore_rng(state["rng"])
            elif state["task"] != t-1:
                raise ValueError("Unexpected checkpoint chain")
        people = rosters[t]
        audit = {**cfg, "equal_updates": {**cfg.get("equal_updates", {}),
                  "smoke_extra_examples": budgets[str(t)]["examples"]-len(people)}}
        print(arm, "task", t, "unique", len(people), "budget", budgets[str(t)], flush=True)
        for epoch in range(len(history)+1, cfg["epochs"]+1):
            if legacy:
                row = legacy_epoch(model, source, people, t, epoch, opt, scaler)
            else:
                row = d9.train_epoch(model, source, people, t, epoch, cfg, primary, adapters, opt, {})
                check_epoch_budget(t, epoch, audit, opt, sched, row)
            sched.step()
            history.append(row)
            write(root / f"history{t}.json", history)
            write(root / "progress.json", row)
            print(arm, t, epoch, row.get("mean_batch_losses", row.get("loss")),
                  "skips", row["skipped"], "s", round(row["seconds"], 2),
                  "MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)
            if epoch % 5 == 0 or epoch == cfg["epochs"]:
                weights = dict(model=compact(model)) if legacy else d9.snapshot(model)
                state = dict(config=cfg, task=t, history=history, rng=rng_state(), **weights)
                d9.save_atomic(recovery, dict(**state, optimizer=opt.state_dict(),
                               scheduler=sched.state_dict(), scaler=scaler.state_dict() if legacy else None))
        if legacy:
            legacy_score(model, t, val, root)
            state["rng"] = rng_state()
        d9.save_atomic(final, {k:v for k,v in state.items() if k not in ("optimizer","scheduler","scaler")})
    write(root/"training_complete.json", dict(tasks=len(tasks), arm=arm, mode=mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "formal"])
    parser.add_argument("arm", choices=["multilane", "full", *(f"fold{f}" for f in range(7))])
    args = parser.parse_args()
    root = directory(args.mode) / "branches" / args.arm
    root.mkdir(parents=True, exist_ok=True)
    with (root / "train.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root/"training_complete.json").exists():
            run(args.mode, args.arm, root)
