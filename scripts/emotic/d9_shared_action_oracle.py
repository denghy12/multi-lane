"""Task 0 person versus original-image oracle using a TRAIN-fixed action menu."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_oracle_metrics as metrics
from scripts.emotic import d9_oracle_source as source
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


def summarize_existing(data):
    """Compare the actual trained gate with its same-roster donors, without using labels to select."""
    logits = np.concatenate((data['pca128'][None], data['pca128_swaps']))
    targets = data['labels']
    people = np.logaddexp(0., logits * np.where(targets == 1, -1., 1.)).mean(2)
    image_weight = 1. / (len(data['image_ids']) * data['scored_counts'][data['inverse']])
    bce = people @ image_weight
    maps = batch_map(logits, targets)
    return dict(mAP=float(maps[0]), image_bce=float(bce[0]),
                swap_mAP_mean=float(maps[1:].mean()), swap_image_bce_mean=float(bce[1:].mean()),
                swap_mAP_each=maps[1:].tolist(), swap_image_bce_each=bce[1:].tolist(),
                movable_images=data['movable_images'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'formal'])
    parser.add_argument('--out', type=Path, default=Path('output/d9_shared_action_oracle/seed1'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out / args.mode
    out.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == 'smoke'
    menu = out / 'candidate_weights.npz'
    lock = out / 'train_lock.json'
    val_seal = out / 'validation_seal.json'
    script_paths = [Path(p) for p in (__file__, metrics.__file__, source.__file__)]
    signature = {p.name: sha256_file(p) for p in script_paths}
    for split in (('train', 'val') if smoke else ('train', 'val', 'test')):
        if split == 'test':
            seal = read(val_seal)
            for name, digest in seal['files'].items():
                require_digest(out / name, digest)
            if seal['code'] != signature:
                raise ValueError('Validation code differs from current rules')
        data = source.load_split(split, max_images=64 if smoke else None)
        actions = data['action_names']
        if split == 'train':
            save_npz(menu, action_names=actions, action_weights=data['action_weights'])
            global_action = None
        else:
            identity = read(lock)
            require_digest(menu, identity['menu_sha256'])
            if identity['code'] != signature:
                raise ValueError('TRAIN menu code differs')
            with np.load(menu, allow_pickle=False) as reference:
                np.testing.assert_array_equal(reference['action_names'], actions)
                np.testing.assert_array_equal(reference['action_weights'], data['action_weights'])
            global_action = identity['global_action']
        image_ids = data['image_ids']
        per_person_images = image_ids[data['inverse']]
        patterns = np.split(data['roster_reliable'], data['counts'].cumsum()[:-1])
        summary, detail = metrics.evaluate_actions(
            data['logits'], data['labels'], per_person_images, data['reliable'],
            complete_patterns=dict(zip(image_ids, patterns)), global_action=global_action,
            n_swaps=20, n_bootstrap=12 if smoke else 400)
        np.testing.assert_array_equal(detail['image_ids'], image_ids)
        np.testing.assert_array_equal(detail['scored_n'], data['scored_counts'])
        np.testing.assert_array_equal(detail['roster_n'], data['counts'])
        summary.update(split=split, action_names=actions.tolist(), parity=data['parity'],
                       learned_gate=summarize_existing(data))
        predictions = out / f'{split}_predictions.npz'
        save_npz(predictions, **detail, person_image_ids=per_person_images, action_names=actions,
                 sample_ids=data['sample_ids'], labels=data['labels'], reliable=data['reliable'],
                 logits=data['logits'], roster_reliable=data['roster_reliable'], pca128=data['pca128'],
                 pca128_swap_donors=data['swap_donors'], pca128_swaps=data['pca128_swaps'])
        summary['prediction_sha256'] = sha256_file(predictions)
        write_json(out / f'{split}_summary.json', summary)
        if split == 'train':
            write_json(lock, dict(mode=args.mode, code=signature, menu_sha256=sha256_file(menu),
                                  global_action=summary['global_action'],
                                  global_action_name=actions[summary['global_action']].item(),
                                  model_sha256=sha256_file(source.WIDTH_DIR / 'fit/task0.pt')))
        if split == 'val':
            files = ('train_lock.json', 'candidate_weights.npz', 'val_summary.json', 'val_predictions.npz')
            write_json(val_seal, dict(code=signature, files={n: sha256_file(out / n) for n in files}))
        print(split, summary['methods'], summary['groups']['scored_multi'], flush=True)


if __name__ == '__main__':
    main()
