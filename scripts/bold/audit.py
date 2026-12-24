"""Read back saved BoLD data and verify row identity, split, image and box invariants."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def require(condition, key):
    if not condition:
        raise ValueError(f"Consistency check failed for {key}")


def inside(box, width, height):
    return (box is not None and 0 <= box[0] < box[2] <= width
            and 0 <= box[1] < box[3] <= height)


def audit(root, source, out):
    config = json.loads((root / "config.json").read_text())
    require(not config["limit"], "audit needs full run")
    summary = json.loads((root / "summary.json").read_text())
    seen_movies, paths = set(), set()
    report, flags = {}, []
    out.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val", "test"):
        meta = (source / "test_meta.csv" if split == "test" else
                source / "BOLD_public/annotations" / f"{split}.csv")
        with meta.open() as stream:
            raw = list(csv.reader(stream))
        with (root / "annotations" / f"{split}.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        require(len(raw) == len(rows) == summary[split]["people"], split)
        require(len({r["person_key"] for r in rows}) == len(rows), split)
        movies = {p["movie_id"] for p in rows}
        require(not movies & seen_movies, "movie overlap")
        seen_movies |= movies
        counts = Counter()
        images, clips = defaultdict(list), defaultdict(set)
        for i, (orig, p) in enumerate(zip(raw, rows)):
            key = p["person_key"]
            require(p["split"] == split and p["row_index"] == i, key)
            require(p["clip"] == orig[0] and p["person_id"] == int(orig[1]), key)
            require(p["movie_id"] == str(Path(orig[0]).parent), key)
            if split == "test":
                require(all(p[x] is None for x in ("scores", "target_indices", "vad")), key)
            else:
                scores = [float(orig[4 + j]) for j in config["class_to_source"]]
                require(len(scores) == 26 and p["scores"] == scores, key)
                require(p["target_indices"] == [j for j, y in enumerate(scores) if y >= .5], key)
                require(p["vad"] == list(map(float, orig[30:33])), key)
                counts["no_positive"] += not p["target_indices"]
            fold = config["movie_folds"].get(p["movie_id"])
            require(fold == p["fold"] and (fold in range(7)) == (split == "train"), key)
            if p["frame_reason"] == "window":
                lo, hi = sorted(map(int, orig[2:4]))
                require(lo <= p["frame_index"] <= hi and p["pose_points"] >= 4, key)
            w, h = p["image_width"], p["image_height"]
            box = p["body_bbox"]
            require(inside(box, w, h) == p["valid_person"], key)
            counts["head_only"] += p["head_only"]
            counts["body_missing"] += not p["valid_person"]
            tiny = bool(box and min(box[2]-box[0], box[3]-box[1]) < 24)
            counts["body_short_under_24"] += tiny
            if p["face_bbox"]:
                require(inside(p["face_bbox"], w, h), key)
                det = p["detected_faces"][p["matched_face_index"]]
                require(det["bbox"] == p["face_bbox"] and det["score"] == p["face_detection_score"], key)
            require(p["valid_face"] == (p["face_bbox"] is not None and not p["ambiguous_match"]), key)
            require(inside(p["face_crop_bbox"], w, h) == p["valid_face"], key)
            require(p["face_reliable"] == (p["valid_face"] and p["face_short_side"] >= 24
                                          and p["face_detection_score"] >= .6), key)
            if p["face_reliable"]:
                counts["reliable"] += 1
            elif p["ambiguous_match"]:
                counts["ambiguous"] += 1
            elif not p["valid_face"]:
                counts["unmatched"] += 1
            elif p["face_short_side"] < 24:
                counts["too_small"] += 1
            else:
                counts["low_score"] += 1
            if tiny or not p["valid_person"] or p["frame_reason"] != "window" or p["ambiguous_match"]:
                flags.append({k: p[k] for k in ("sample_id", "image_path", "pose_points",
                              "frame_reason", "head_only", "valid_person", "ambiguous_match", "body_bbox")})
            images[p["image_path"]].append(p)
            clips[p["clip"]].add(p["image_path"])
        for path, group in images.items():
            item = group[0]
            require(path not in paths and all(r["people_in_image"] == len(group)
                    and r["image_id"] == item["image_id"] for r in group), path)
            paths.add(path)
            with Image.open(root / path) as frame:
                frame.load()
                require(frame.size == (item["image_width"], item["image_height"]), path)
            matched = [r["matched_face_index"] for r in group if r["matched_face_index"] is not None]
            require(len(set(matched)) == len(matched), path)
            if len(group) > 1:
                n = sum(r["face_reliable"] for r in group)
                counts["all_on" if n == len(group) else "some_on" if n else "all_off"] += 1
                counts["multi_people"] += len(group)
        counts["clips_needing_extra_frames"] = sum(len(v) > 1 for v in clips.values())
        counts["multi_clips"] = len({p["clip"] for p in rows if p["people_in_clip"] > 1})
        require(len(images) == summary[split]["frames"] and len(clips) == summary[split]["clips"], split)
        report[split] = {**summary[split], **counts}
        if split == "train":
            report[split]["fold_people"] = dict(sorted(Counter(r["fold"] for r in rows).items()))
        print(split, report[split], flush=True)
    require({p.relative_to(root).as_posix() for p in (root / "frames").rglob("*.jpg")} == paths,
            "saved image file inventory")
    for name, data in [("audit", report), ("flags", flags)]:
        (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"Verified {len(paths)} distinct images. Flagged {len(flags)} rows for review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("datasets/BoLD"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.source, args.out)
