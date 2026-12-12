"""Recover only the missing Person and reliable Face CLIP embeddings."""
import argparse
import fcntl
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_vi_teacher import ContextImages
from scripts.emotic.d9_dual_prompt_scores import original
from scripts.emotic.d9_image_gate_extract import OriginalImages
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


ROOT = Path('output/d9_vi_repair/seed1')
PRIOR = Path('../multi-lane-main-d9-cocoer-vi/output/d9_cocoer_vi/seed1')
FEATURES = ROOT / 'features'
BATCH = 32
CHUNK = 128
PREVIOUS_CAPTURE_SHA = "5e77df3706d64eda613806591acf15d0105efa665719aad3eb713abee503c600"


def context(split):
    path = PRIOR / 'features' / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def idle_cards(*, share=False):
    cmd = ['nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu',
           '--format=csv,noheader,nounits']
    try:
        records = subprocess.check_output(cmd, text=True, timeout=5).splitlines()
        cards = [list(map(int, row.split(','))) for row in records]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    if share:
        return [i for i, used, free, util in sorted(cards, key=lambda card: (card[3], -card[2]))
                if free >= 12 * 1024 and util <= 10]
    return [i for i, used, free, util in cards if used < 256 and util < 3]


def claim_gpu(*, share=False):
    for index in idle_cards(share=share):
        handle = (FEATURES / f'gpu{index}.lock').open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        if index in idle_cards(share=share):
            return torch.device(f'cuda:{index}'), handle
        handle.close()
    return torch.device('cpu'), None


def encode_crops(images, model, device, start, stop):
    pixels = []
    for i in range(start, stop):
        _, _, persons, faces, reliable = images[i]
        pixels.extend((persons, faces[reliable]))
    crops = torch.cat(pixels)
    encoded = torch.cat([F.normalize(model.encode_image(batch.to(device)), dim=-1).cpu()
                         for batch in crops.split(BATCH)])
    chunks = []
    pos = 0
    for persons, faces in zip(pixels[::2], pixels[1::2]):
        n, m = len(persons), len(faces)
        chunks.append((encoded[pos:pos+n], encoded[pos+n:pos+n+m]))
        pos += n + m
    return torch.cat([p for p, _ in chunks]).numpy(), torch.cat([f for _, f in chunks]).numpy()


@torch.inference_mode()
def worker(split, chunks, directory, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    paths = input_paths()
    ref = context(split)
    images = OriginalImages(paths, split, np.array([], str), np.array([], bool),
                            False, original_ids=ref['image_ids'].tolist())
    np.testing.assert_array_equal(images.names, ref['image_ids'])
    np.testing.assert_array_equal(images.sample_ids, ref['ids'])
    np.testing.assert_array_equal(images.face_reliable, ref['face'])
    images.transforms = dict.fromkeys(VIEWS, ContextImages(None, []).transform)
    jit = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').eval()
    model = openai_clip_model.build_model(jit.state_dict()).float().eval().requires_grad_(False)
    del jit
    device = torch.device('cpu')
    lock = None
    last_check = 0.
    try:
        for start, stop in chunks:
            path = directory / f'{start}.npz'
            with path.with_suffix('.lock').open('a') as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.is_file():
                    continue
                if lock is None and time.monotonic() - last_check > 20:
                    device, lock = claim_gpu(share=split == 'test')
                    last_check = time.monotonic()
                    if lock is not None:
                        model.to(device)
                t0 = time.monotonic()
                person, face = encode_crops(images, model, device, start, stop)
                save_npz(path, person=person, face=face)
                print(split, start, stop, str(device), len(person)+len(face), 'crops',
                      round(time.monotonic()-t0, 2), 's', flush=True)
    finally:
        if lock is not None:
            lock.close()


def capture(split, workers, threads, smoke):
    if split == 'test' and (smoke or not (ROOT/'formal/validation_seal.json').is_file()):
        raise ValueError('Only sealed formal evaluation may access Test')
    paths = input_paths()
    old, meta = original(split)
    ref = context(split)
    for name, key in [('ids', 'roster_ids'), ('face', 'roster_reliable'),
                      ('counts', 'counts'), ('image_ids', 'image_ids')]:
        np.testing.assert_array_equal(ref[name], old[key])
    require_digest(paths.clip_checkpoint, OPENAI_VIT_B16_SHA256)
    for path, key in [(paths.data_root/'CVPR17_Annotations.mat', 'annotation_sha256'),
                      (paths.face_manifest_root/'manifests'/f'{split}.jsonl', 'face_manifest_sha256')]:
        require_digest(path, meta['identity'][key])
    identity = dict(source=meta['sha256'], code=sha256_file(Path(__file__)),
                    full=sha256_file(PRIOR/'features'/f'{split}.npz'), batch=BATCH, chunk=CHUNK)
    directory = FEATURES / split
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'source.json'
    if manifest.exists():
        previous = read(manifest)
        compatible = dict(identity, code=PREVIOUS_CAPTURE_SHA)
        if previous != identity and previous != compatible:
            raise ValueError('Incompatible crop cache')
        identity = previous
    else:
        write_json(manifest, identity)
    out = FEATURES / f'{split}.npz'
    if out.with_suffix('.json').exists():
        require_digest(out, read(out.with_suffix('.json'))['sha256'])
        return
    n = len(ref['counts'])
    chunks = [(i, min(i+CHUNK, n)) for i in range(0, n, CHUNK)]
    if smoke:
        chunks = chunks[:1]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, split, chunks, directory, threads) for _ in range(workers)]
        for job in jobs:
            job.result()
    persons, faces = [], []
    for start, _ in chunks:
        with np.load(directory/f'{start}.npz', allow_pickle=False) as data:
            persons.append(data['person'])
            faces.append(data['face'])
    limit = int(ref['counts'][:chunks[-1][1]].sum())
    face = ref['face'][:limit]
    crops = np.zeros((limit, 2, 512), dtype=np.float32)
    crops[:, 0] = np.concatenate(persons)
    crops[face, 1] = np.concatenate(faces)
    scores = crops @ ref['text'].T
    diff = float(np.max(np.abs(scores - old['scores'][:limit, 1:])))
    np.testing.assert_allclose(scores, old['scores'][:limit, 1:], rtol=0, atol=1e-5)
    print('checked', split, len(crops), 'people. Max cosine error', diff, flush=True)
    if not smoke:
        save_npz(out, ids=ref['ids'], crops=crops)
        write_json(out.with_suffix('.json'), dict(identity=identity, sha256=sha256_file(out),
                                                  max_cosine_error=diff))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    capture(args.split, 1 if args.smoke else args.workers, args.threads, args.smoke)
