"""Lock the pilot decision before testing any of the prespecified arms."""
import argparse
from pathlib import Path

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


def select(phase):
    run = Path('output/d9_oof_shrink/seed1') / phase
    pilot = run / 'pilot'
    metrics = pilot / 'val_metrics.json'
    seal = pilot / 'validation_seal.json'
    require_digest(metrics, read(seal)['inputs']['pilot/val_metrics.json'])
    stages = read(metrics)['stages']
    if [s['task'] for s in stages] != [0, 6]:
        raise ValueError('Pilot requires exactly tasks 0 and 6')
    names = ['fixed', 'A', 'B', 'C', 'D']
    scores = {k: sum(s['metrics'][k]['mAP'] for s in stages) / 2 for k in names}
    bce = {k: sum(s['metrics'][k]['image_bce'] for s in stages) / 2 for k in names}
    best = max(names, key=lambda k: (scores[k], -bce[k]))
    result = dict(selected=best, pilot_mean_mAP=scores, pilot_mean_image_bce=bce,
                  criterion='mean of Task 0 and 6 current-head Validation mAP, then lower mean BCE',
                  validation_seal_sha256=sha256_file(seal))
    lock = run / 'selection.json'
    if lock.exists():
        if read(lock) != result:
            raise ValueError('Sealed pilot decision differs')
    else:
        if any(run.glob('*/test_metrics.json')):
            raise ValueError('Cannot make the selection after evaluation')
        write_json(lock, result)
    print('Pilot selected', best, scores, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['formal', 'smoke'])
    select(parser.parse_args().phase)
