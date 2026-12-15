"""Reproduce archived Test AP with the original GPU sigmoid and audit CPU outputs."""
import numpy as np
import torch
from scripts.emotic.d9_eight_factors import ROOT, load_compact, f, r, read, write, compact


@torch.no_grad()
def verify():
    root = ROOT/"formal"
    torch.use_deterministic_algorithms(True)
    model, _ = f.init_model()
    model.eval()
    source = f.data("test", "none").source
    old = read(f.OLD/"task_metrics.json")
    rows = []
    for task in range(8):
        state = torch.load(f.OLD/"checkpoints"/f"task{task}.pth", map_location="cpu")["model"]
        load_compact(model, {k:state[k] for k in compact(model)})
        model.restore_task(task)
        del state
        view = r.dataset_view(source, r.seen_indices(task), include_sample_id=True)
        ids, labels, cpu, gpu = [], [], [], []
        for x, y, names in f.loader(view):
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model.seen_logits(x.cuda(non_blocking=True))
            z = logits.float()
            cpu.append(z.cpu().sigmoid())
            gpu.append(z.sigmoid().cpu())
            ids.extend(names)
            labels.append(y)
        y, a, b = map(torch.cat, (labels,cpu,gpu))
        cpu_score = r.compute_metrics(task,a,y,.5)
        gpu_score = r.compute_metrics(task,b,y,.5)
        np.testing.assert_allclose(gpu_score.per_class_ap,old[task]["per_class_ap"],atol=1e-9,rtol=0)
        with np.load(root/"archive"/f"task{task}"/"test.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            np.testing.assert_array_equal(y.numpy(),z["targets"])
            np.testing.assert_array_equal(a.numpy(),z["scores"])
        row = dict(task=task,gpu_mAP=gpu_score.mAP,cpu_mAP=cpu_score.mAP,
                   max_probability_gap=float((a-b).abs().max()))
        rows.append(row)
        print(row,flush=True)
    write(root/"archive_check.json",rows)


if __name__ == "__main__":
    verify()
