"""Immutable EMOTIC order definitions. Native heads use contiguous *slots*."""
from copy import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ORDERS = {'A': None, 'R1': 101, 'R2': 102}
SIZES = {'b10c4': (10, 4, 4, 4, 4), 'b5c3': (5, 3, 3, 3, 3, 3, 3, 3),
         'b6c5': (6, 5, 5, 5, 5), 'b8c6': (8, 6, 6, 6)}
ROOT = Path('output/emotic_order')
# Hash of sorted {original TRAIN image: outer fold} in the verified seed-1 results.
FOLD_DIGEST = {
    'b10c4': '04eadbaf8b4ebb7c6facc49a39405bd02d4ed22d73d2dbe02a2cb72d907ba43a',
    'b5c3': '62f22c62aa61f4b9aef7643f2c028dbe91a53c11628f591a08f660a0f5f8eb2f',
    'b6c5': '3f1496d1bae50a155d86a37ed36257553903fe9626297a1012338151f8c288ad',
    'b8c6': '1feeea7836bf5a7af82f07c859d2b25fca13e8dae93862cf483089e8d1c7749c',
}
SOURCE_SHA = {
    'b10c4': '9019fc9bbddb1f37c23de36f14bf86be1161332977a255f2248580bd0fa3f50b',
    'b5c3': '8d0050702ddd9e0c6d4c7025b56c122eaa7da76ed879f0811b789e69cab6e9c6',
    'b6c5': 'd95d380771f3ad099360beb22b1057a84a75d19088275358672532e3b125233e',
    'b8c6': '43d5f52a666c96d77441a1f488f0ba81b96e1ff45e8947325eb96a65fed4df33',
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def spec_for(protocol, tag, alphabet):
    alphabet = list(alphabet)
    if len(set(alphabet)) != 26 or sorted(alphabet) != alphabet or sum(SIZES[protocol]) != 26:
        raise ValueError('Expected the original 26 unique alphabetical EMOTIC classes')
    seed = ORDERS[tag]
    ids = list(range(26)) if seed is None else np.random.Generator(np.random.PCG64(seed)).permutation(26).tolist()
    names = [alphabet[i] for i in ids]
    tasks = []
    start = 0
    for i, k in enumerate(SIZES[protocol]):
        stop = start + k
        tasks.append(dict(task=i, slots=list(range(start, stop)), canonical_ids=ids[start:stop],
                          classes=names[start:stop], seen_ids=ids[:stop]))
        start = stop
    return dict(order=tag, order_seed=seed, train_seed=1, algorithm='alphabetic' if seed is None else 'PCG64',
                names=names, slot_to_id=ids, id_to_slot=np.argsort(ids).tolist(), order_sha256=digest(names),
                tasks=tasks, protocol=protocol, fold_assignment_sha256=FOLD_DIGEST[protocol])


def relabel(source, spec):
    """Translate native IDs once. Do not touch boxes, sample IDs, masks or the original dataset."""
    if (list(source.classes) != sorted(spec['names']) or
            spec != spec_for(spec['protocol'], spec['order'], source.classes)):
        raise ValueError('Expected unmapped alphabetic TRAIN labels and an intact order')
    result = copy(source)
    result.classes = list(spec['names'])
    result.category_names = dict(enumerate(result.classes))
    result.category2name = dict(result.category_names)
    result.class2idx = {name: i for i, name in result.category_names.items()}
    inverse = spec['id_to_slot']
    result.targets = [sorted(inverse[c] for c in target) for target in source.targets]
    return result


def native_map(manifest, protocol):
    if (manifest['seed'] != 1 or manifest['mode'] != 'formal' or manifest['n_folds'] != 7
            or tuple(manifest['task_sizes']) != SIZES[protocol]
            or [f['fold'] for f in manifest['folds']] != list(range(7))):
        raise ValueError('Not the expected sevenfold experiment')
    pairs = [(image, f['fold']) for f in manifest['folds'] for image in f['holdout_images']]
    assignment = dict(pairs)
    if (len(assignment) != len(pairs) or sorted(assignment) != sorted(manifest['all_image_ids'])
            or digest(assignment) != FOLD_DIGEST[protocol]):
        raise ValueError(f'Changed or overlapping image folds for {protocol}: {digest(assignment)}')
    return assignment


def reference(protocol):
    if protocol == 'b5c3':
        path = Path('../multi-lane-main-d9-fold-count/output/d9_fold_count_eight/seed1/k7/formal/folds.json')
    else:
        path = Path('../multi-lane-main-d9-seven-benchmark/output/d9_seven_benchmark/seed1') / protocol / 'formal/folds.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA[protocol]:
        raise ValueError(f'Historical folds file changed: {path}')
    data = json.loads(raw)
    return data, native_map(data, protocol)


def run_dir(spec):
    return ROOT / spec['order'] / spec['protocol'] / 'formal'


def locked(spec):
    root = run_dir(spec)
    raw = (root / 'folds.json').read_bytes()
    audit = json.loads((root / 'audit.json').read_text())
    manifest = json.loads(raw)
    if (manifest.get('class_order') != spec or audit['folds_sha256'] != hashlib.sha256(raw).hexdigest()
            or audit['status'] != 'PASS' or audit['fold_checks'] != 7 * len(spec['tasks'])):
        raise ValueError(f'Unverified or mismatched order: {root}')
    native_map(manifest, spec['protocol'])
    return root, manifest
