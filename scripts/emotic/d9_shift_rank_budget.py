"""Verify that only the additional loss varies between paired training arms."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def audit(root, smoke):
    arms = ('baseline', 'rank')
    configs = [read(root / arm / 'config.json') for arm in arms]
    for cfg, arm, weight in zip(configs, arms, (0., .1)):
        if cfg['arm'] != arm or cfg['rank_weight'] != weight or cfg['smoke'] != smoke:
            raise ValueError(f'Unexpected training arm in {root / arm}')
    for field in set(configs[0]) | set(configs[1]):
        if field not in ('arm', 'rank_weight') and configs[0].get(field) != configs[1].get(field):
            raise ValueError(f'Unmatched experiment configuration: {field}')

    records = [read(root / arm / 'history/task7.json') for arm in arms]
    for field in ('train_ids_sha256', 'initial_full_sha256', 'old_state_before_sha256'):
        if not records[0][field] or records[0][field] != records[1][field]:
            raise ValueError(f'Training population or initialization differs: {field}')
    for rec in records:
        if not rec['old_state_unchanged'] or rec['old_state_before_sha256'] != rec['old_state_after_sha256']:
            raise ValueError('An old-task parameter has changed')
    epochs = 1 if smoke else 30
    n_people = 256 if smoke else 1526
    if any(len(r['epochs']) != epochs for r in records):
        raise ValueError('Incomplete training history')
    for a, b in zip(records[0]['epochs'], records[1]['epochs']):
        for field in ('epoch', 'people', 'updates', 'eligible_people', 'eligible_pairs', 'input_sha256'):
            if a[field] != b[field]:
                raise ValueError(f'Different inputs or budget in epoch {a["epoch"]}: {field}')
        if a['people'] != n_people or a['updates'] != (n_people + 63) // 64:
            raise ValueError('Unexpected training budget')

    rows = records[1]['epochs']
    probe = rows[0]['gradient_probe']
    if not probe or any(not math.isfinite(probe[k]) or probe[k] <= 0 for k in
                        ('shifted_logit_norm', 'primary_head_weight_norm', 'adapter_norm')):
        raise ValueError('The rank loss must reach the shifted predictions, head and adapter')
    totals = {k: sum(row[k] for row in rows) for k in
              ('updates', 'eligible_pairs', 'reversed_pairs', 'constrained_updates')}
    if not (0 < totals['constrained_updates'] <= totals['updates']
            and 0 < totals['reversed_pairs'] <= totals['eligible_pairs']):
        raise ValueError('The proposed ranking treatment never fired or had invalid counts')
    result = dict(task=7, seed=1, smoke=smoke, epochs=epochs, people_per_epoch=n_people,
                  train_ids_sha256=records[0]['train_ids_sha256'],
                  initial_full_sha256=records[0]['initial_full_sha256'],
                  input_digest_by_epoch=[r['input_sha256'] for r in rows],
                  old_parameters_unchanged=True, rank=totals, gradient_probe=probe,
                  checkpoint_sha256={arm: hashlib.sha256(
                      (root / arm / 'compact_checkpoints/task7.pth').read_bytes()).hexdigest() for arm in arms})
    (root / 'paired_budget.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"paired inputs verified for {epochs} epochs; rank treatment: {totals}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    opt = parser.parse_args()
    audit(opt.root, opt.smoke)
