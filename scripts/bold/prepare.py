"""Build one scored single-frame sample per official BoLD person row."""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.model_zoo.retinaface import RetinaFace

from multi_lane.track_a.face_manifest import clip_box
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.bold.geometry import choose_frames, match, unpack, visible


def movie_folds(rows, seed=1):
    """Group all clips of a movie. Balance instance counts without inspecting labels."""
    counts = Counter(Path(row[0]).parent.as_posix() for row in rows)
    movies = sorted(counts)
    random.Random(seed).shuffle(movies)
    loads = [0] * 7
    slots = {}
    for movie in sorted(movies, key=counts.get, reverse=True):
        slot = loads.index(min(loads))
        slots[movie] = slot
        loads[slot] += counts[movie]
    return slots


def load_rows(root):
    readme = (root / "BOLD_public/README.md").read_text()
    names = re.findall(r"\| \d+\.([^|]+) \|", readme)
    if len(names) != 26 or set(names) != set(CLASS_ORDER):
        raise ValueError("Unexpected BoLD label schema")
    order = [names.index(label) for label in CLASS_ORDER]
    splits = {}
    seen = set()
    for split, count in (("train", 9222), ("val", 1153), ("test", 2864)):
        path = (root / "test_meta.csv" if split == "test"
                else root / "BOLD_public/annotations" / f"{split}.csv")
        with path.open() as stream:
            rows = list(csv.reader(stream))
        if len(rows) != count or len({tuple(r[:2]) for r in rows}) != count:
            raise ValueError(f"{split}: unexpected number of unique people")
        movies = {Path(row[0]).parent.as_posix() for row in rows}
        if movies & seen:
            raise ValueError("Cross-split movie overlap")
        seen.update(movies)
        splits[split] = rows
    return splits, names, order


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    os.replace(tmp, path)


def init_worker(checkpoint):
    global detector
    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(checkpoint), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    detector = RetinaFace(session=session)
    detector.prepare(ctx_id=0, input_size=(640, 640), det_thresh=.5)


def detect(image):
    boxes, points = detector.detect(image)
    faces = []
    height, width = image.shape[:2]
    for box, landmarks in zip(boxes, points if points is not None else []):
        clipped = clip_box(box[:4].copy(), width, height)
        if clipped is not None:
            faces.append(dict(bbox=clipped.tolist(), keypoints=landmarks.tolist(),
                              score=float(box[4])))
    return faces


def process_clip(job):
    root, out, split, clip, people = job
    source = root / "BOLD_public"
    poses = np.load((source / "joints" / clip).with_suffix(".npy"), allow_pickle=False)
    capture = cv2.VideoCapture(str(source / "videos" / clip), cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_N_THREADS, 1])
    records = {}
    try:
        num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not num_frames:
            raise ValueError(f"Cannot open {clip}")
        tracks, origin = unpack(poses, num_frames)
        chosen, reasons = choose_frames(people, tracks)
        # Decode from the beginning to avoid seek inaccuracy near GOP boundaries.
        for t in range(max(chosen) + 1):
            if not capture.grab():
                raise IOError(f"Cannot decode {clip}, frame {t}")
            if t not in chosen:
                continue
            success, image = capture.retrieve()
            if not success:
                raise IOError(f"Cannot retrieve {clip}, frame {t}")
            height, width = image.shape[:2]
            rel = Path("frames") / split / Path(clip).with_suffix("") / f"{t:04d}.jpg"
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dest), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise IOError(dest)
            faces = detect(cv2.imread(str(dest)))
            matches = match(tracks, t, faces, width, height)
            for pid in chosen[t]:
                kps = tracks[pid][t]
                key = f"{split}:{clip}@{t}"
                records[pid] = dict(
                    image_id=key, sample_id=f"{key}#person={pid}",
                    image_path=rel.as_posix(), image_width=width, image_height=height,
                    frame_index=t, pose_frame_index=t + origin,
                    people_in_image=len(chosen[t]), people_in_clip=len(people),
                    frame_reason=reasons[pid], pose_points=int(visible(kps).sum()),
                    detected_faces=faces, **matches[pid])
    finally:
        capture.release()
    if len(records) != len(people):
        raise ValueError(f"Incomplete clip {clip}")
    return clip, records


def annotate(split, rows, records, order, folds):
    for idx, row in enumerate(rows):
        clip = row[0]
        pid, start, end = map(int, row[1:4])
        labels = positives = vad = None
        if split != "test":
            if len(row) != 37:
                raise ValueError(f"Invalid label row: {clip}")
            labels = [float(row[4 + i]) for i in order]
            positives = [i for i, value in enumerate(labels) if value >= .5]
            vad = list(map(float, row[30:33]))
        elif any(row[4:]):
            raise ValueError("Unexpected test label")
        movie = Path(clip).parent.as_posix()
        yield dict(split=split, row_index=idx, movie_id=movie, clip=clip,
                   person_id=pid, start_frame=start, end_frame=end,
                   fold=folds.get(movie), person_key=f"{split}:{clip}#person={pid}",
                   scores=labels, target_indices=positives, vad=vad,
                   **records[clip][pid])


def build_split(pool, root, out, split, rows, order, folds, limit):
    clips = defaultdict(list)
    for row in rows:
        clips[row[0]].append(tuple(map(int, row[1:4])))
    if limit:
        # Use different source movies, favoring multi-person cases in smoke.
        keys = sorted(clips, key=lambda clip: (len(clips[clip]) < 2,
                                               hashlib.sha256(clip.encode()).digest()))
        clips = {key: clips[key] for key in keys[:limit]}
        rows = [row for row in rows if row[0] in clips]
    jobs = [(root, out, split, clip, people) for clip, people in clips.items()]
    records = {}
    for i, (clip, result) in enumerate(pool.imap_unordered(process_clip, jobs, chunksize=4), 1):
        records[clip] = result
        if i % 500 == 0 or i == len(jobs):
            print(f"{split}: decoded {i}/{len(jobs)} clips", flush=True)
    manifest = list(annotate(split, rows, records, order, folds))
    if len({r["sample_id"] for r in manifest}) != len(rows):
        raise ValueError("Duplicate image-person ID")
    dest = out / "annotations" / f"{split}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".tmp").open("w") as stream:
        for row in manifest:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    os.replace(dest.with_suffix(".tmp"), dest)
    summary = dict(
        people=len(manifest), clips=len(clips), frames=len({r["image_id"] for r in manifest}),
        body_boxes=sum(r["valid_person"] for r in manifest),
        valid_faces=sum(r["valid_face"] for r in manifest),
        reliable_faces=sum(r["face_reliable"] for r in manifest),
        ambiguous=sum(r["ambiguous_match"] for r in manifest),
        reasons=dict(Counter(r["frame_reason"] for r in manifest)),
        movies=len({r["movie_id"] for r in manifest}),
        multi_frames=len({r["image_id"] for r in manifest if r["people_in_image"] > 1}))
    print(split, summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/BoLD"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Smoke clips per split")
    args = parser.parse_args()
    splits, names, order = load_rows(args.root)
    folds = movie_folds(splits["train"])
    config = dict(
        source_order=names, class_order=CLASS_ORDER, class_to_source=order,
        detector=args.checkpoint.name, sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cv2=cv2.__version__, numpy=np.__version__, onnxruntime=ort.__version__,
        workers=args.workers, limit=args.limit, seed=1, movie_folds=folds)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", config)
    summary = {}
    with get_context("fork").Pool(args.workers, initializer=init_worker,
                                  initargs=(args.checkpoint,)) as pool:
        for split, rows in splits.items():
            summary[split] = build_split(pool, args.root, args.out, split, rows, order,
                                         folds, args.limit)
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
