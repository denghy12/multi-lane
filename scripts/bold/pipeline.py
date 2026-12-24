"""Schedule captures as each stage finishes and score paired Validation results."""
import concurrent.futures
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.bold.data import directory

LOG = Path("logs/bold_b5c3/seed1")
ARMS = ["full"] + [f"fold{i}" for i in range(7)]


def run(module, args, log, gpu=""):
    with (LOG/log).open("a") as stream:
        status = subprocess.run([sys.executable, "-u", "-m", "scripts.bold." + module, *map(str,args)],
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                stdout=stream, stderr=subprocess.STDOUT)
        if status.returncode:
            raise RuntimeError(f"{module} failed. See {log}")


def available():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True)
    return sorted((int(load), -int(memory), int(gpu))
                  for gpu,memory,load in (row.split(",") for row in rows.splitlines()))


def phase(mode):
    root = directory(mode)
    tasks = range(2 if mode == "smoke" else 8)
    todo = [(t, a) for t in tasks for a in ARMS]
    jobs = {}
    t_eval = 0
    current = None
    print(time.ctime(), "phase", mode, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        while t_eval < len(tasks):
            for gpu in list(jobs):
                if jobs[gpu].done():
                    jobs.pop(gpu).result()
            if current is not None and current.done():
                current.result()
                print(time.ctime(), "scored", mode, t_eval, flush=True)
                current = None
                t_eval += 1
                if t_eval == len(tasks):
                    break
            ready = []
            for t, arm in todo[:]:
                if not (root/"branches"/arm/f"compact_checkpoints/task{t}.pth").exists():
                    continue
                splits = ["train", "val"] if arm == "full" else ["train"]
                if all((root/"capture"/arm/split/f"task{t}.json").exists() for split in splits):
                    todo.remove((t, arm))
                else:
                    ready.append((t, arm))
            if ready:
                for load, negative_memory, gpu in available():
                    if gpu in jobs or -negative_memory < 4700:
                        continue
                    t, arm = ready.pop(0)
                    todo.remove((t, arm))
                    print(time.ctime(), "capturing", mode, t, arm, gpu, flush=True)
                    jobs[gpu] = pool.submit(run, "capture", [mode,arm,t],
                                            f"cap_{mode}_{arm}.log", gpu)
                    if not ready:
                        break
            teacher = root / f"teachers/task{t_eval}"
            if (current is None and not any(t == t_eval for t,a in todo)
                    and (teacher / "train.npz").exists() and (teacher / "val.npz").exists()
                    and (root/f"branches/multilane/compact_checkpoints/task{t_eval}.pth").exists()
                    and all((root/"capture"/a/f"train/task{t_eval}.json").exists() for a in ARMS)
                    and (root/f"capture/full/val/task{t_eval}.json").exists()):
                current = pool.submit(run, "fusion", [mode,t_eval], f"gate_{mode}{t_eval}.log")
            time.sleep(4 if ready or current or jobs else 12)
        for job in jobs.values():
            job.result()
    print(time.ctime(), "finished", mode, flush=True)


if __name__ == "__main__":
    with (LOG/"pipeline.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for mode in ("smoke", "formal"):
            phase(mode)
