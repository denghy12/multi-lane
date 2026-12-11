"""Fit CocoER's projection and FFN on the existing original-wise TRAIN folds."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_dual_prompt_scores import original
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_k7_consistent_fit import TEXT
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_capture import PROMPTS
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths


ROOT = Path('output/d9_cocoer_vi/seed1')
TRAINING = dict(seed=1, epochs=20, batch_size=64, projection_lr=6e-5,
                ffn_lr=.001, weight_decay=.01)


class ContextImages(Dataset):
    def __init__(self, source, names):
        self.source = source
        self.names = names
        self.transform = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD),
        ])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        path = self.source / self.names[index].partition(':')[2]
        with Image.open(path) as image:
            return self.transform(image.convert('RGB'))


def capture_path(split):
    return ROOT/'features'/f'{split}.npz'


@torch.inference_mode()
def capture(split):
    from open_clip.tokenizer import tokenize
    seal = ROOT/'formal/validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Validation must be sealed before accessing Test')
    old, source = original(split)
    tokens = tokenize(list(PROMPTS))
    np.testing.assert_array_equal(tokens.numpy(), source['identity']['token_ids'])
    path = capture_path(split)
    meta = path.with_suffix('.json')
    identity = dict(source=source['sha256'], checkpoint=OPENAI_VIT_B16_SHA256,
                    code=sha256_file(Path(__file__)),
                    validation=sha256_file(seal) if split == 'test' else None)
    if meta.is_file():
        record = read(meta)
        if record['identity'] != identity:
            raise ValueError('Existing context feature cache has different inputs')
        require_digest(path, record['sha256'])
        return
    paths = input_paths()
    require_digest(paths.clip_checkpoint, OPENAI_VIT_B16_SHA256)
    state = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').state_dict()
    model = openai_clip_model.build_model(state).float().cuda().eval().requires_grad_(False)
    del state
    text = F.normalize(model.encode_text(tokens.cuda()).float(), dim=-1)
    data = ContextImages(paths.data_root/'cvpr_emotic', old['image_ids'])
    loader = DataLoader(data, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    chunks = [F.normalize(model.encode_image(pixels.cuda(non_blocking=True)).float(), dim=-1).cpu()
              for pixels in loader]
    vectors = torch.cat(chunks).numpy()
    text = text.cpu().numpy()
    starts = np.r_[0, old['counts'].cumsum()[:-1]]
    replay = float(np.max(np.abs(vectors @ text.T - old['scores'][starts, 0])))
    np.testing.assert_allclose(vectors @ text.T, old['scores'][starts, 0], rtol=0, atol=8e-6)
    save_npz(path, image_ids=old['image_ids'], counts=old['counts'], ids=old['roster_ids'],
             face=old['roster_reliable'], vectors=vectors, text=text)
    write_json(meta, dict(identity=identity, sha256=sha256_file(path), cosine_replay=replay))
    print('Captured', split, len(vectors), 'originals. Cosine replay max error', replay, flush=True)


def read_capture(split):
    path = capture_path(split)
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class VocabularyHead(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.classes = classes
        self.projection = nn.Linear(width, width, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.ffn = nn.Sequential(nn.GELU(), nn.Linear(width * classes, width * classes // 4),
                                 nn.GELU(), nn.Linear(width * classes // 4, 256),
                                 nn.GELU(), nn.Linear(256, classes))

    def forward(self, vectors):
        mapped = self.projection(vectors)
        return self.ffn(mapped[:, None].expand(-1, self.classes, -1).flatten(1))


def prototype_loss(mapped, text):
    # Match CocoER train.py's normalization along the replicated class axis.
    repeated = mapped[:, None].expand(-1, len(text), -1)
    target = text[None].expand(len(mapped), -1, -1)
    unit_image = repeated / (repeated.norm(dim=1, keepdim=True) + 1e-8)
    unit_text = target / (target.norm(dim=1, keepdim=True) + 1e-8)
    return (1 - (unit_image * unit_text).sum(dim=1)).mean()


def fit_model(x, y, text):
    seed = TRAINING['seed']
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = VocabularyHead(x.shape[1], y.shape[1])
    trace = []
    for parameters, lr, project in (
            (model.projection.parameters(), TRAINING['projection_lr'], True),
            (model.ffn.parameters(), TRAINING['ffn_lr'], False)):
        optimizer = torch.optim.AdamW(parameters, lr=lr, betas=(.9, .96),
                                      weight_decay=TRAINING['weight_decay'])
        history = []
        for _ in range(TRAINING['epochs']):
            loss_sum = 0.
            for rows in torch.randperm(len(x), generator=generator).split(TRAINING['batch_size']):
                optimizer.zero_grad(set_to_none=True)
                if project:
                    loss = prototype_loss(model.projection(x[rows]), text)
                else:
                    loss = F.binary_cross_entropy_with_logits(model(x[rows]), y[rows])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite CocoER teacher objective')
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(rows)
            history.append(loss_sum / len(x))
        trace.append(history)
        if project:
            model.projection.requires_grad_(False)
    return model.eval(), trace


def fit_path(task):
    return ROOT/'teacher'/f'task{task}.json'


def fit_teacher(task):
    data = read_capture('train')
    x = torch.from_numpy(data['vectors'])
    text = torch.from_numpy(data['text'][list(task_indices(task))])
    path = TEXT/f'fit/task{task}.npz'
    require_digest(path, read(TEXT/'validation_seal.json')['files'][f'fit/task{task}.npz'])
    people = data['ids']
    owner = np.repeat(np.arange(len(x)), data['counts'])
    np.testing.assert_array_equal([group_key(p, 'train') for p in people], data['image_ids'][owner])
    index = {person: row for row, person in enumerate(people)}
    with np.load(path, allow_pickle=False) as prior:
        rows = np.array([index[p] for p in prior['ids']])
        np.testing.assert_array_equal(data['face'][rows], prior['face'])
        group_fold = dict(zip(prior['images'], prior['image_folds']))
        slots = np.array([group_fold.get(name, -1) for name in data['image_ids']])
        np.testing.assert_array_equal(slots[owner[rows]], prior['person_fold'])
        y = torch.as_tensor(prior['labels'], dtype=x.dtype)
    q = np.full((len(x), y.shape[1]), np.nan)
    models, reports = {}, {}
    for fold in (-1, 0, 1, 2):
        train = np.ones(len(rows), dtype=bool) if fold == -1 else slots[owner[rows]] != fold
        infer = slots == fold
        model, trace = fit_model(x[owner[rows[train]]], y[train], text)
        with torch.inference_mode():
            q[infer] = model(x[infer]).sigmoid().numpy()
        models[str(fold)] = model.state_dict()
        reports[str(fold)] = dict(people=int(train.sum()), positives=y[train].sum(0).int().tolist(),
                                  originals=len(set(owner[rows[train]])), loss=trace)
    if not np.isfinite(q).all():
        raise ValueError('Incomplete predictions from CocoER teacher')
    record = fit_path(task)
    save_atomic(record.with_suffix('.pt'), models)
    save_npz(record.with_suffix('.npz'), ids=people, face=data['face'], q=q[owner], slot=slots[owner])
    write_json(record, dict(task=task, training=TRAINING, cohort=sha256_file(path),
                            embeddings=sha256_file(capture_path('train')),
                            probabilities=sha256_file(record.with_suffix('.npz')),
                            weights=sha256_file(record.with_suffix('.pt')), folds=reports))
    print('Teacher fitted', task, len(rows), 'calibration people', flush=True)


def training_q(task):
    record = fit_path(task)
    archive = record.with_suffix('.npz')
    require_digest(archive, read(record)['probabilities'])
    with np.load(archive, allow_pickle=False) as data:
        return {p: i for i, p in enumerate(data['ids'])}, data['face'], data['q'], data['slot']


@torch.inference_mode()
def deployment_q(task, vectors):
    record = fit_path(task)
    checkpoint = record.with_suffix('.pt')
    require_digest(checkpoint, read(record)['weights'])
    model = VocabularyHead(vectors.shape[1], len(task_indices(task))).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['-1'])
    return model(torch.from_numpy(vectors)).sigmoid().numpy().astype(np.float64)
