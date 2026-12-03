"""Train and evaluate expected benefits and costs of one fixed Face adjustment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_clip_face_signal_eval as previous
from scripts.emotic import d9_face_expected_gain_fit as fit
from scripts.emotic import d9_face_expected_gain_metrics as scoring
from scripts.emotic import d9_face_expected_gain_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_face_expected_gain/seed1')
PRIOR = Path('../multi-lane-main-d9-clip-face-signal') / previous.OUT
INPUT_KEYS = ('image_ids', 'sample_ids', 'inverse', 'reliable', 'face_prob', 'nonface_prob',
              'fixed_logits', 'face_logits', 'text_cosine', 'eligible')
SEALED = ('fit.json', 'fit_diagnostics.json', 'train_metrics.json', 'train_predictions.npz',
          'val_metrics.json', 'val_predictions.npz')


def fingerprints(prior):
    return dict(parent_validation_sha256=sha256_file(prior / 'validation_seal.json'),
                code={key: sha256_file(Path(path)) for key, path in
                      dict(driver=__file__, model=model.__file__, fit=fit.__file__,
                           scoring=scoring.__file__, calibration=previous.__file__).items()})


def verify(directory, prior):
    lock = read(directory / 'validation_seal.json')
    if lock['provenance'] != fingerprints(prior) or set(lock['files']) != set(SEALED):
        raise ValueError('Invalid expected-gain model seal')
    for name, checksum in lock['files'].items():
        require_digest(directory / name, checksum)


def load_rows(prior, split):
    name = f'{split}_predictions.npz'
    manifest = read(prior / ('test_manifest.json' if split == 'test' else 'validation_seal.json'))
    if split == 'test':
        require_digest(prior / 'validation_seal.json', manifest['validation_seal_sha256'])
    require_digest(prior / name, manifest['files'][name])
    with np.load(prior / name, allow_pickle=False) as source:
        rows = {key: source[key] for key in (*INPUT_KEYS, 'targets', 'bce_gain', 'fold_ids', 'choose_face',
                'fixed_image_bce', 'face_image_bce', 'calibrated_teacher')}
    if not np.array_equal(rows['fixed_image_bce'] - rows['face_image_bce'], rows['bce_gain']):
        raise ValueError('Stored original-image gain differs from the two prior actions')
    return rows


def inference_rows(rows):
    return {key: rows[key] for key in INPUT_KEYS}


def text_swap(rows, state, forecasts, smoke):
    """Swap whole raw text-score vectors, keeping branch data, learned model and outcomes fixed."""
    inputs = inference_rows(rows)
    owners = rows['inverse']
    counts = np.bincount(owners)
    faces = np.bincount(owners, weights=rows['reliable']).astype(int)
    keys = np.column_stack((counts, faces))
    _, category = np.unique(keys, axis=0, return_inverse=True)
    groups = [np.flatnonzero(category == k) for k in np.unique(category)]
    image_index = np.arange(len(counts))
    rng = np.random.default_rng(1)
    eligible = rows['eligible']
    observed = forecasts['visual_text']
    selected = eligible & (observed[:, 0] > observed[:, 1])
    actual = np.mean(selected * rows['bce_gain'])
    swapped = []
    for _ in range(10 if smoke else 200):
        donors = image_index.copy()
        for group in groups:
            donors[group] = rng.permutation(group)
        trial = fit.infer(dict(inputs, text_cosine=inputs['text_cosine'][donors]), state)['visual_text']
        choose = eligible & (trial[:, 0] > trial[:, 1])
        swapped.append(float(np.mean(choose * rows['bce_gain'])))
    return dict(draws=len(swapped), actual_gain=float(actual), shuffled_mean_gain=float(np.mean(swapped)),
                actual_minus_shuffled=float(actual-np.mean(swapped)),
                one_sided_p=float((1 + np.sum(np.asarray(swapped) >= actual)) / (1 + len(swapped))),
                movable_eligible_images=sum(int(eligible[group].sum()) for group in groups if len(group) > 1),
                shuffled_policy_gains=swapped)


def report(directory, split, rows, predictions, smoke, state=None):
    metrics, arrays = scoring.evaluate(rows, predictions, smoke=smoke)
    if state is not None:
        metrics['text_swap'] = text_swap(rows, state, predictions, smoke)
    arrays.update(image_ids=rows['image_ids'], sample_ids=rows['sample_ids'], inverse=rows['inverse'],
                  targets=rows['targets'], fold_ids=rows['fold_ids'], eligible=rows['eligible'])
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', metrics)
    print(f'{split}: evaluated {len(rows["image_ids"])} original images', flush=True)


def run(split, smoke):
    phase = 'smoke' if smoke else 'formal'
    directory, prior = OUT / phase, PRIOR / phase
    directory.mkdir(parents=True, exist_ok=True)
    previous.verify(prior, previous.PRIOR / phase)
    if split == 'val':
        if (directory / 'validation_seal.json').exists():
            verify(directory, prior)
            return
        train = load_rows(prior, 'train')
        state, oof, diagnostics = fit.fit_and_crossfit(train)
        write_json(directory / 'fit.json', state)
        write_json(directory / 'fit_diagnostics.json', diagnostics)
        report(directory, 'train', train, oof, smoke)
        val = load_rows(prior, 'val')
        predictions = fit.infer(inference_rows(val), read(directory / 'fit.json'))
        report(directory, 'val', val, predictions, smoke, state)
        write_json(directory / 'validation_seal.json', dict(provenance=fingerprints(prior),
                   files={name: sha256_file(directory / name) for name in SEALED}))
    else:
        verify(directory, prior)
        state = read(directory / 'fit.json')
        test = load_rows(prior, 'test')
        predictions = fit.infer(inference_rows(test), state)
        report(directory, 'test', test, predictions, smoke, state)
        write_json(directory / 'test_manifest.json', dict(
            validation_seal_sha256=sha256_file(directory / 'validation_seal.json'),
            upstream_test_manifest_sha256=sha256_file(prior / 'test_manifest.json'),
            files={name: sha256_file(directory / name) for name in ('test_predictions.npz','test_metrics.json')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val','test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.split, args.smoke)
