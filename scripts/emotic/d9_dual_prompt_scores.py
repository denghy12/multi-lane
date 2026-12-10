"""Frozen EMOTIC CLIP positive, negative and alternate-positive scores on identical crops."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, set_seed
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight import CLIP
from scripts.emotic.d9_image_gate_extract import OriginalImages, pack_images, keep_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_capture import BATCH, WORKERS, PROMPTS, score_batch
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


ROOT = Path('output/d9_k7_dual_prompt/seed1')
TEXT = dict(positive=PROMPTS,
            negative=tuple(f'This photo does not show {c.lower()} emotion.' for c in CLASS_ORDER),
            alternate=tuple(f'a person expressing {c.lower()}.' for c in CLASS_ORDER))


def original(split):
    path = CLIP/f'{split}_clip.npz'
    meta = read(path.with_suffix('.json'))
    seal = CLIP/'validation_seal.json'
    if split == 'test':
        require_digest(seal, meta['identity']['validation_seal_sha256'])
    elif meta['sha256'] != read(seal)[split + '_clip_sha256']:
        raise ValueError('Original positive score archive differs from validation seal')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    ids = data['roster_ids']
    if len(set(ids)) != len(ids) or list(data['classes']) != list(CLASS_ORDER) or list(data['view_order']) != list(VIEWS):
        raise ValueError('Duplicate IDs or unexpected class/view order')
    return data, meta


@torch.inference_mode()
def capture(split):
    from open_clip.tokenizer import default_bpe, tokenize
    set_seed(1, tf32=False)
    torch.use_deterministic_algorithms(True)
    paths = input_paths()
    data, meta = original(split)
    prior = meta['identity']
    groups = ('positive', 'negative') if split == 'test' else tuple(TEXT)
    prompts = {k: list(TEXT[k]) for k in groups}
    tokens = {k: tokenize(p) for k, p in prompts.items()}
    if (tokens['positive'].tolist() != prior['token_ids'] or
            len(torch.cat(list(tokens.values())).unique(dim=0)) != len(groups)*len(CLASS_ORDER)):
        raise ValueError('Prompt tokenization or class ordering changed')
    seal = ROOT/'validation_seal.json'
    identity = dict(split=split, prompts=prompts, token_ids={k:t.tolist() for k,t in tokens.items()},
                    original_cache=meta['sha256'], code=sha256_file(Path(__file__)),
                    seal=sha256_file(seal) if split == 'test' else None)
    for path, key in [(paths.clip_checkpoint, 'checkpoint_sha256'), (Path(default_bpe()), 'vocab_sha256'),
                      (paths.data_root/'CVPR17_Annotations.mat', 'annotation_sha256'),
                      (paths.face_manifest_root/'manifests'/f'{split}.jsonl', 'face_manifest_sha256'),
                      (Path(openai_clip_model.__file__), 'model_code_sha256')]:
        require_digest(path, prior[key])
    if prior['checkpoint_sha256'] != OPENAI_VIT_B16_SHA256:
        raise ValueError('Expected original ViT-B/16 checkpoint')
    out = ROOT/f'{split}_scores.npz'
    record = out.with_suffix('.json')
    if record.exists():
        cached = read(record)
        if cached['identity'] != identity:
            raise ValueError('Prompt cache identity changed')
        require_digest(out, cached['sha256'])
        return
    images = OriginalImages(paths, split, np.array([], str), np.array([], bool), False,
                            original_ids=data['image_ids'].tolist())
    for current, expected in ((images.names, data['image_ids']), (images.sample_ids, data['roster_ids']),
                              (images.face_reliable, data['roster_reliable']),
                              ([len(r) for r in images.rows], data['counts'])):
        np.testing.assert_array_equal(current, expected)
    if images.person_crop_margin != prior['person_crop_margin']:
        raise ValueError('Crop geometry changed')
    transform = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                    transforms.CenterCrop(224), transforms.ToTensor(),
                                    transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)])
    images.transforms = dict.fromkeys(VIEWS, transform)
    jit = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').eval()
    model = openai_clip_model.build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    texts = [F.normalize(model.encode_text(tokens[k].cuda()).float(), dim=-1) for k in groups]

    def encode(pixels):
        scores = []
        for block in pixels.split(BATCH):
            features = F.normalize(model.encode_image(block.cuda()).float(), dim=-1)
            scores.append(torch.cat([features @ t.T for t in texts], dim=1).cpu())
        return torch.cat(scores)

    loader = DataLoader(images, batch_sampler=pack_images(map(len, images.rows), BATCH), num_workers=WORKERS,
                        prefetch_factor=1, worker_init_fn=single_thread_worker, collate_fn=keep_images)
    batches, names = [], []
    for group in loader:
        keys, scores = score_batch(group, encode, len(groups)*len(CLASS_ORDER))
        batches.append(scores)
        names.extend(keys)
    np.testing.assert_array_equal(names, data['image_ids'])
    values = torch.cat(batches).numpy()
    if not np.isfinite(values).all() or np.abs(values).max() > 1.00001 or values[~data['roster_reliable'],2].any():
        raise ValueError('Invalid cosine scores or missing-face mask')
    banks = dict(zip(groups, np.split(values, len(groups), axis=-1)))
    drift = float(np.max(np.abs(banks['positive'] - data['scores'])))
    np.testing.assert_allclose(banks['positive'], data['scores'], atol=5e-6, rtol=0)
    # All arms use the same verified canonical positive table for exact baseline replay.
    banks['positive'] = data['scores']
    save_npz(out, **{k:v for k,v in data.items() if k != 'scores'}, **banks)
    write_json(record, dict(identity=identity, sha256=sha256_file(out), positive_replay_max_abs=drift))
    print(split, 'captured', len(names), 'images; positive replay', drift, flush=True)
