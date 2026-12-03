"""Replay fixed and +5-point Face mixtures on the sealed equal90 CLS cohorts."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_exposure_capture as capture
from scripts.emotic import d9_cls_exposure_eval as prior_fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import score_native_cls
from scripts.emotic.d9_cls_anchored_gate_eval import load_heads
from scripts.emotic.d9_cls_exposure_gate import make_gate
from scripts.emotic.d9_cls_exposure_gate_only_eval import PRIOR, matched_stages


OUT = Path('output/d9_clip_face_signal/seed1')
ACTION = (.60, .15, .25)
PARITY_ATOL = 1e-12


@torch.no_grad()
def replay_actions(stage, heads):
    """Both actions use one three-view mixture per original and the same frozen readout."""
    model = make_gate('fixed', heads)
    prepared = model.prepare(stage)
    fixed, base = model.forward_prepared(prepared)
    increased = base.new_tensor(ACTION).view(1, 3, 1).expand_as(base)
    adjusted, _ = model.forward_prepared(prepared, gate_override=increased)

    # The frozen projection must reproduce each mixture of native logits.
    scored = SimpleNamespace(cls=stage.cls[stage.score_rows], roster_reliable=stage.reliable)
    reference, branch = score_native_cls(scored, heads)  # [scored person, view, class]
    torch.testing.assert_close(fixed, reference, rtol=0, atol=PARITY_ATOL)
    expected = torch.where(stage.reliable[:, None], (branch * base.new_tensor(ACTION)[None, :, None]).sum(1),
                           reference)
    torch.testing.assert_close(adjusted, expected, rtol=0, atol=PARITY_ATOL)
    # Identical relative Full/Person shares after masking Face. Remove roundoff
    # so mathematically tied actions cannot be recorded as a win on these rows.
    adjusted = torch.where(stage.reliable[:, None], adjusted, fixed)
    logits = branch.transpose(1, 2).contiguous()
    return dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                reliable=stage.reliable.numpy(), targets=stage.targets.numpy(), probs=logits.sigmoid().numpy(),
                branch_logits=logits.numpy(), fixed_logits=fixed.numpy(), face_logits=adjusted.numpy())


def read_action_rows(split, smoke=False):
    """Read TRAIN's sealed unseen role or the complete official Val/Test cohort.

    Row arrays follow sample_ids; inverse indexes image_ids. probs and branch_logits
    are [person, class, view] in Full, Person, Face order. Only reliable Face
    rows are eligible to supply a Face prediction for the teacher comparison.
    """
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown Task 0 split: {split}')
    phase = 'smoke' if smoke else 'formal'
    prior = PRIOR / phase
    if split == 'test' and not (OUT / phase / 'validation_seal.json').is_file():
        raise ValueError('Seal the new validation analysis before reading Test actions')
    prior_fit.verify_seal(prior)
    parent_sha = sha256_file(prior / 'validation_seal.json')
    if split == 'test':
        manifest = read(prior / 'test_manifest.json')
        if (manifest['validation_seal_sha256'] != parent_sha or
                set(manifest['files']) != {'test.npz', 'test.json', 'test_predictions.npz', 'test_metrics.json'}):
            raise ValueError('Prior Test actions require the sealed equal90 Test cohort')
        for name, expected in manifest['files'].items():
            require_digest(prior / name, expected)
    stage = capture.read_stage(prior, split, smoke, seal_sha=parent_sha if split == 'test' else None)
    if stage.identity['source'] != 'equal90' or stage.identity['task'] != 0:
        raise ValueError('Expected the frozen equal90 Task 0 classifier')
    if split == 'train':
        stage = matched_stages(prior, stage)['unseen']
        if not smoke and (len(stage.image_ids), len(stage.sample_ids)) != capture.HELD_OUT_COUNTS:
            raise ValueError('The held-out TRAIN image or scored-person roster changed')
    rows = replay_actions(stage, load_heads(stage))
    if split != 'train':
        with np.load(prior / f'{split}_predictions.npz', allow_pickle=False) as saved:
            for key in ('image_ids', 'sample_ids', 'inverse', 'reliable', 'targets'):
                np.testing.assert_array_equal(rows[key], saved[key])
            np.testing.assert_allclose(rows['fixed_logits'], saved['fixed_old_logits'], rtol=0, atol=PARITY_ATOL)
    return rows
