"""Evaluate current branch checkpoints on EMOTIC pixels and complete person rosters."""
from pathlib import Path

import numpy as np

from scripts.emotic import d9_prob_channel_source as source
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_prob_channel_policy import apply_policy


def predict_original(model, fit, cls, reliable):
    """Choose one channel action for this image only, before querying its labels."""
    _, candidates, native = source.live_candidates(model, cls, reliable)
    block = dict(roster_native_logits=native, roster_logits=candidates, roster_reliable=reliable,
                 roster_inverse=np.zeros(len(cls), dtype=np.int64), image_ids=[0])
    policy = apply_policy(fit, block)
    action = int(policy['switched'][0])
    return dict(q=policy['q'], q_logits=policy['q_logits'], action=action,
                greedy=int(policy['greedy'][0]), logits=candidates[:, action])


def get_live_split(model, split, smoke=False, fit=None):
    """Re-forward evaluation images and optionally run the frozen decision rule per original.

    Reading evaluation metadata restricts the image census. The predictor gets only
    the complete roster's CLS and Face masks. Scoring joins official person IDs later.
    """
    from scripts.emotic.d9_prob_channel_capture import iter_live_originals, read_scored_targets

    if split not in ('val', 'test') or model.smoke != smoke:
        raise ValueError(f'Unsupported live evaluation {split}/{smoke}')
    provenance = model.branch_identity
    branches = Path(provenance['source_path'])
    for path, key in (('compact_checkpoints/task0.pth', 'checkpoint_sha256'),
                      ('config.json', 'config_sha256'), ('train_image_roles.json', 'roles_sha256')):
        require_digest(branches / path, provenance[key])
    targets = read_scored_targets(split)
    wanted = np.unique([group_key(p, split) for p in targets])
    if smoke:
        wanted = source._even(wanted, 100)
    captured = []
    decisions = []
    for index, current in enumerate(iter_live_originals(branches, split, image_ids=wanted)):
        if index >= len(wanted):
            raise ValueError(f'Unexpected extra original in {split} live forward')
        expected = wanted[index]
        if current['image_id'] != expected:
            raise ValueError(f'Fresh raw-image forward order differs on {expected}')
        if [group_key(p, split) for p in current['sample_ids']] != [expected] * len(current['cls']):
            raise ValueError(f'Incomplete or mislabeled fresh roster for {expected}')
        if fit is not None:
            decisions.append(predict_original(model, fit, current['cls'], current['reliability']))
        captured.append(current)
    if len(captured) != len(wanted):
        raise ValueError(f'Missing complete originals in {split} live forward')
    arrays = {k: np.concatenate([c[k] for c in captured]) for k in
              ('sample_ids', 'cls', 'reliability', 'raw_logits')}
    people = arrays['sample_ids']
    scored = np.fromiter((p in targets for p in people), dtype=bool, count=len(people))
    selected_originals = set(wanted.tolist())
    expected_ids = {p for p in targets if group_key(p, split) in selected_originals}
    if set(people[scored]) != expected_ids:
        raise ValueError('Fresh pixel forward missed scored members of the official cohort')
    labels = np.zeros((len(people), 5), dtype=np.float32)
    labels[scored] = np.stack([targets[p] for p in people[scored]])
    arrays.update(score_mask=scored, branch_seen=np.zeros(len(people), dtype=bool), targets=labels,
                  head_weight=model.head_weights.numpy(), head_bias=model.head_biases.numpy())
    identity = {k: provenance[k] for k in ('source_path', 'checkpoint_sha256', 'config_sha256', 'roles_sha256')}
    identity.update(task=0, split=split, live_pixels=True)
    block = source.block_from_stage(model, split, smoke, *source.stage_from_arrays(arrays, split, smoke, identity))
    if fit is not None:
        live = dict(q=np.concatenate([d['q'] for d in decisions]),
                    greedy=np.asarray([d['greedy'] for d in decisions]),
                    switched=np.asarray([d['action'] for d in decisions]),
                    logits=np.concatenate([d['logits'] for d in decisions]))
        batched = apply_policy(fit, block)
        for key in ('greedy', 'switched'):
            np.testing.assert_array_equal(live[key], batched[key])
        np.testing.assert_allclose(live['q'], batched['q'], atol=1e-12, rtol=0)
        owner = block['roster_inverse']
        np.testing.assert_allclose(live['logits'], block['roster_logits'][np.arange(len(owner)),
                                   batched['switched'][owner]], atol=1e-9, rtol=0)
        block['live_policy'] = live
    return block
