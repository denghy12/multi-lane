"""Optional exact CUDA replays for fixed-size three-view batches only.

Keep the actual variable-size Face loss, finite checks, Adam and sampler eager.
The recorded part ends at the three heads and resumes with their two gradients.
"""
from copy import deepcopy
import gc
import time

import torch
from multi_lane.track_a import runner as r
from multi_lane.track_a.r1_crossvit_experiment import read
from multi_lane.track_a.r1_crossvit import rng_state, restore_rng
from scripts.emotic import run_d9_relation_training as d9
from scripts.bold.data import directory, PackedLoader
from scripts.bold.cache import CachedTrain

eager = d9.update_batch


class Steps:
    def __init__(self):
        self.path = None
        self.task = -1
        self.steps = 0

    def __call__(self, model, batch, classes, config, primary, adapters, optimizer,
                 precision, gate_opts, permutation_seed=0):
        if self.task != model.current_task_id:
            self.path = None
            self.task = model.current_task_id
            self.steps = 0
            gc.collect()
            torch.cuda.empty_cache()
        images, labels = batch
        n = len(labels)
        valid = int(images["face_training_valid"].sum())
        reliable = int(images["evidence_face_reliable"].sum())
        self.steps += 1
        if (self.steps <= 3 or not valid or n != 64 or precision != "bf16"
                or gate_opts or config["micro_batch_size"] != n):
            return eager(model, batch, classes, config, primary, adapters, optimizer,
                         precision, gate_opts, permutation_seed)
        optimizer.zero_grad(set_to_none=True)
        if self.path is None:
            self.path = Record(model, images, primary, adapters)
        totals = self.path.step(images, labels, valid, classes)
        grads = [p.grad for p in (*primary, *adapters) if p.grad is not None]
        norms = torch.stack(torch._foreach_norm(grads))
        if not torch.isfinite(norms).all() or not torch.isfinite(totals).all():
            raise FloatingPointError("Nonfinite graph values")
        optimizer.step()
        return totals.tolist(), [[0.]*3]*2, n, valid, reliable, 0.


class CapturedIndex(torch.overrides.TorchFunctionMode):
    """Avoid host-to-device lane indexing during forward graph capture."""
    def __init__(self, task):
        self.lane = [task]
        self.idx = torch.tensor(self.lane, device="cuda")

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.__getitem__:
            x, key = args
            if isinstance(key, list) and key == self.lane:
                args = x, self.idx
            if isinstance(key, tuple):
                args = x, tuple(self.idx if isinstance(k, list) and k == self.lane else k for k in key)
        return func(*args, **(kwargs or {}))


class Record:
    def __init__(self, model, images, primary, adapters):
        self.inputs = {k: v.cuda().clone() for k,v in images.items()}
        self.params = [*primary, *adapters]
        # Warm up the exact forward/backward on a non-default stream.
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        index = self.index = CapturedIndex(model.current_task_id)

        def build():
            with index, torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(self.inputs, sample_branch_only=True, independent_branches=True)
                return tuple(out["all_columns"][v] for v in d9.VIEWS)

        def gradients(z):
            torch.autograd.backward(z, self.first, inputs=primary, retain_graph=True)
            torch.autograd.backward(z, self.second, inputs=adapters, retain_graph=True)

        with torch.cuda.stream(stream):
            z = build()
            self.first = [torch.zeros_like(x) for x in z]
            self.second = [torch.zeros_like(x) for x in z]
            gradients(z)
            del z
            for p in self.params:
                p.grad = None
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.forward, stream=stream):
            self.z = build()
        with torch.cuda.graph(self.backward, stream=stream):
            gradients(self.z)
        self.grads = [p.grad for p in self.params]

    def step(self, x, labels, valid, classes):
        for k, v in x.items():
            self.inputs[k].copy_(v, non_blocking=True)
        self.forward.replay()
        proxies = [z.detach().requires_grad_(True) for z in self.z]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = dict(all_columns=dict(zip(d9.VIEWS, proxies)))
            fused, bce, asl = d9.losses(outputs, labels.cuda().float(), self.inputs["face_training_valid"],
                                         len(labels), valid, classes, protect_branches=True)
        for dest, loss in [(self.first, bce), (self.second, asl)]:
            for target, grad in zip(dest, torch.autograd.grad(loss+fused, proxies, retain_graph=loss is bce)):
                target.copy_(grad)
        self.backward.replay()
        for p, grad in zip(self.params, self.grads):
            p.grad = grad
        return torch.stack((fused.detach(), bce.detach(), asl.detach()))


def trial():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    r.set_seed(1, True)
    root = directory("formal") / "branches/full"
    cfg = read(root/"config.json")
    task = 1
    model = d9.load_evaluation_model(root, 0)
    model.activate_task(task)
    model.train()
    primary, adapters, opt, _ = d9.optimizer_for_task(model, cfg, task)
    params = [*primary, *adapters]
    cls = r.task_indices(task)
    source = CachedTrain()
    rows = source.people(task)[0][:64*6]
    batches = list(PackedLoader(r.LabelView(source,rows,cls),batch_size=64,num_workers=0))
    original = [p.detach().clone() for p in params]
    state = deepcopy(opt.state_dict())
    rng = rng_state()
    reference = []
    for path in [eager, Steps()]:
        if path is not eager:
            with torch.no_grad():
                for p, old in zip(params,original):
                    p.copy_(old)
            opt.load_state_dict(state)
            restore_rng(rng)
        for i,batch in enumerate(batches):
            row = path(model,batch,cls,cfg,primary,adapters,opt,"bf16",{})
            if path is eager:
                reference.append((row,[(p.detach().cpu(),None if p.grad is None else p.grad.cpu())
                                       for p in params]))
            else:
                expected, records = reference[i]
                assert row == expected, (row, expected)
                for p,(value,gradient) in zip(params,records):
                    torch.testing.assert_close(p.detach().cpu(), value, rtol=0, atol=0)
                    if gradient is None:
                        assert p.grad is None
                    else:
                        torch.testing.assert_close(p.grad.cpu(), gradient, rtol=0, atol=0)
                print("batch", i, "identical", flush=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(2):
            for batch in batches:
                path(model,batch,cls,cfg,primary,adapters,opt,"bf16",{})
        torch.cuda.synchronize()
        print("eager" if path is eager else "graphs", time.monotonic()-start,
              torch.cuda.max_memory_allocated()/2**20, flush=True)


def check_epochs():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    r.set_seed(1, True)
    root = directory("formal") / "branches/fold1"
    cfg = read(root/"config.json")
    model = d9.make_model(cfg)
    for t in [0, 1]:
        state = d9.read_state(root / f"compact_checkpoints/task{t}.pth", cfg, t)
        d9.restore(model, state, t)
        restore_rng(state["rng"])
    task = 2
    model.activate_task(task)
    primary, adapters, opt, sched = d9.optimizer_for_task(model, cfg, task)
    d9.DataLoader = PackedLoader
    d9.update_batch = Steps()
    source = CachedTrain()
    ids = source.people(task, 1)[0]
    reference = read(root/"history2.json")
    for epoch in (1, 2):
        row = d9.train_epoch(model, source, ids, task, epoch, cfg, primary, adapters, opt, {})
        sched.step()
        expected = reference[epoch-1]
        for key in ("updates", "examples", "mean_batch_losses", "skipped", "sampling"):
            assert row[key] == expected[key], (key, row[key], expected[key])
        print("Identical", epoch, row["mean_batch_losses"], "s", row["seconds"],
              "was", expected["seconds"], flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["epochs"]:
        check_epochs()
    else:
        trial()
