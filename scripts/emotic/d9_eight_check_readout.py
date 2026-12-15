"""Isolate changes from CPU and GPU sigmoid using identical pre-sigmoid logits."""
import numpy as np
import torch
from scripts.emotic.d9_eight_factors import ROOT, PREVIOUS, SPLITS, load_compact, f, write


@torch.no_grad()
def verify():
    root = ROOT/"formal"
    torch.use_deterministic_algorithms(True)
    models = {}
    for arm in f.ARMS:
        model, _ = f.init_model()
        load_compact(model, torch.load(PREVIOUS/arm/"task0.pt", map_location="cpu"))
        models[arm] = model.eval()
    checks = {}
    for split in SPLITS:
        for flag, norm in enumerate(("none", "clip")):
            arms = [arm for arm in models if arm[0]==str(flag)]
            predictions = {arm:[] for arm in arms}
            ids, labels = [], []
            for x, y, names in f.loader(f.data(split,norm)):
                x = x.cuda(non_blocking=True)
                ids.extend(names)
                labels.append(y)
                for arm in arms:
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = models[arm].seen_logits(x)
                    z = logits.float()
                    predictions[arm].append((z.cpu().sigmoid(),z.sigmoid().cpu()))
            for arm in arms:
                old = PREVIOUS/arm
                new = root/arm/"task0"
                cpu, gpu = [torch.cat(p).numpy() for p in zip(*predictions[arm])]
                for directory, expected in [(new,cpu),(old,gpu)]:
                    with np.load(directory/(split+".npz")) as data:
                        np.testing.assert_array_equal(data["ids"],ids)
                        np.testing.assert_array_equal(data["targets"],torch.cat(labels).numpy())
                        np.testing.assert_array_equal(data["scores"],expected)
                sa = np.argsort(cpu,axis=0)
                sb = np.argsort(gpu,axis=0)
                checks[arm+"_"+split] = dict(identical_logits=True,
                    cpu_reproduces_eight=True, gpu_reproduces_task0=True,
                    max_probability_gap=float(np.max(np.abs(cpu-gpu))),
                    changed_rank_positions=int((sa!=sb).sum()))
                print(arm,split,checks[arm+"_"+split],flush=True)
    write(root/"readout_check.json", checks)


if __name__ == "__main__":
    verify()
