"""Cache independent whole-image CLIP cosine scores on the sealed Task 0 originals."""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_clip_face_signal/seed1')
PRIOR = Path('../multi-lane-main-d9-cls-exposure/output/d9_cls_exposure/seed1')
LABELS = tuple(CLASS_ORDER[i] for i in task_indices(0))
PROMPTS = tuple(f'This photo shows {label.lower()} emotion.' for label in LABELS)
BATCH = 64
WORKERS = 2


def roster(split, smoke, directory):
    source = PRIOR / directory.name
    seal = source / 'validation_seal.json'
    manifest = seal
    name = 'match.npz' if split == 'train' else f'{split}.npz'
    provenance = {'prior_validation_sha256': sha256_file(seal)}
    if split == 'test':
        current = directory / 'validation_seal.json'
        if not current.is_file():
            raise ValueError('Seal current Validation before reading Test images')
        provenance['validation_seal_sha256'] = sha256_file(current)
        manifest = source / 'test_manifest.json'
        require_digest(seal, read(manifest)['validation_seal_sha256'])
    path = source / name
    digest = read(manifest)['files'][name]
    require_digest(path, digest)
    provenance.update(roster_source=str(path), roster_sha256=digest, manifest_sha256=sha256_file(manifest))
    with np.load(path, allow_pickle=False) as archive:
        names = archive['unseen_image_ids' if split == 'train' else 'image_ids']
    if (names.ndim != 1 or len(names) == 0 or names.tolist() != sorted(set(names.tolist()))
            or (not smoke and len(names) != {'train':496, 'val':1642, 'test':2446}[split])):
        raise ValueError('Unexpected number or order of sealed original images')
    for name in names:
        prefix, sep, rel = str(name).partition(':')
        if not sep or prefix != split or not rel or Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError(f'Unexpected original image ID {name}')
    return names, provenance


class WholeImages(Dataset):
    def __init__(self, root, ids):
        self.root, self.ids = root, ids
        self.transform = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = str(self.ids[index])
        with Image.open(self.root / name.partition(':')[2]) as source:
            return name, self.transform(source.convert('RGB'))


@torch.inference_mode()
def capture(split, smoke=False, device='cuda'):
    from open_clip.tokenizer import default_bpe, tokenize

    directory = OUT / ('smoke' if smoke else 'formal')
    ids, provenance = roster(split, smoke, directory)
    paths = input_paths()
    require_digest(paths.clip_checkpoint, OPENAI_VIT_B16_SHA256)
    tokens = tokenize(list(PROMPTS))
    if tokens.shape != (len(LABELS), 77) or len(torch.unique(tokens, dim=0)) != len(LABELS):
        raise ValueError('Expected one distinct CLIP text sequence per Task 0 label')
    provenance.update(checkpoint=str(paths.clip_checkpoint), checkpoint_sha256=OPENAI_VIT_B16_SHA256,
                      tokenizer_vocab_sha256=sha256_file(Path(default_bpe())), token_ids=tokens.tolist(),
                      code_sha256=sha256_file(Path(__file__)), model_code_sha256=sha256_file(Path(openai_clip_model.__file__)),
                      split=split, smoke=smoke, labels=list(LABELS), prompts=list(PROMPTS), device=device,
                      batch=BATCH, workers=WORKERS, image_root=str(paths.data_root / 'cvpr_emotic'),
                      preprocessing='OpenAI CLIP RGB, bicubic shorter edge 224, center crop 224, CLIP normalization',
                      scores='L2-normalized whole-image and text embedding cosine, no logit scale')
    dest = directory / f'{split}_teacher.npz'
    meta = dest.with_suffix('.json')
    if meta.is_file():
        saved = read(meta)
        if saved['identity'] != provenance:
            raise ValueError('Teacher capture identity changed')
        require_digest(dest, saved['sha256'])
        return
    scripted = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').eval()
    model = openai_clip_model.build_model(scripted.state_dict()).float().to(device).eval().requires_grad_(False)
    del scripted
    text = F.normalize(model.encode_text(tokens.to(device)).float(), dim=-1)
    loader = DataLoader(WholeImages(paths.data_root / 'cvpr_emotic', ids), batch_size=BATCH, shuffle=False,
                        num_workers=WORKERS, pin_memory=device == 'cuda')
    order, predictions = [], []
    for batch_ids, pixels in loader:
        image = F.normalize(model.encode_image(pixels.to(device)).float(), dim=-1)
        predictions.append((image @ text.T).cpu().numpy())
        order.extend(batch_ids)
    scores = np.concatenate(predictions)
    if (order != ids.tolist() or scores.shape != (len(ids), len(LABELS)) or not np.isfinite(scores).all()
            or np.max(np.abs(scores)) > 1.00001):
        raise ValueError('Invalid independent image/text scores or original-image alignment')
    save_npz(dest, image_ids=ids, scores=scores)
    write_json(meta, dict(identity=provenance, split=split, images=len(ids), sha256=sha256_file(dest)))
    print(split, len(ids), 'independent CLIP scores', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    set_seed(1, tf32=False)
    torch.use_deterministic_algorithms(True)
    capture(args.split, args.smoke)
