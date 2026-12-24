"""BoLD frame choice and target-specific crops. Boxes use half-open pixel xyxy."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from multi_lane.track_a.face_manifest import clip_box, expand_box, person_face_score


def visible(joints, threshold=0.2):
    return (np.isfinite(joints).all(axis=-1) & (joints[..., :2] > 0).all(axis=-1)
            & (joints[..., 2] >= threshold))


def unpack(data, frames):
    # The .npy timestamps are movie-relative. The *whole clip* defines the origin.
    if data.ndim != 2 or data.shape[1] != 56 or not len(data):
        raise ValueError("Expected a non-empty N x 56 array")
    tracks = defaultdict(dict)
    origin = int(data[:, 0].min())
    for row in data:
        t, pid = int(row[0]) - origin, int(row[1])
        if 0 <= t < frames:
            if t in tracks[pid]:
                raise ValueError("Duplicate pose in track")
            tracks[pid][t] = row[2:].reshape(18, 3)
    return tracks, origin


def choose_frames(people, tracks):
    """Cover the most remaining annotated targets first. No emotion or face inputs."""
    candidates, reasons = {}, {}
    for pid, start, end in people:
        track = tracks[pid]
        times = np.asarray(sorted(track), dtype=int)
        if not len(times):
            raise ValueError(f"No in-video poses for person {pid}")
        joints = np.stack([track[t] for t in times])
        points = visible(joints)
        counts = points.sum(axis=1)
        quality = np.where(points, np.minimum(joints[:, :, 2], 1), 0).sum(axis=1)
        inside = (times >= min(start, end)) & (times <= max(start, end))
        good = counts >= 4
        if (good & inside).any():
            eligible, reason = good & inside, "window"
        elif good.any():
            eligible, reason = good, "outside_window"
        else:
            eligible, reason = counts == counts.max(), "weak_pose"
        center = (start + end) / 2
        distance = np.abs(times - center) / max(1, abs(end - start) + 1)
        # Penalize fragmentary skeletons near the center without selecting on faces.
        cost = distance + 0.20 * (1 - quality / max(float(quality.max()), 1))
        candidates[pid] = {int(t): float(v) for t, v in zip(times[eligible], cost[eligible])}
        reasons[pid] = reason
    remaining = set(candidates)
    selected = {}
    while remaining:
        costs = defaultdict(list)
        for pid in sorted(remaining):
            for t, value in candidates[pid].items():
                costs[t].append(value)
        best = min(costs, key=lambda t: (-len(costs[t]), sum(costs[t]), t))
        covered = sorted(pid for pid in remaining if best in candidates[pid])
        selected[best] = covered
        remaining.difference_update(covered)
    return selected, reasons


def head_only(joints):
    good = visible(joints)
    return bool(not good[1:14].any() and good[[0, 14, 15, 16, 17]].sum() >= 2)


def pose_box(track, frame, width, height):
    """Use nearby observations of the same joint to stabilize padded body bounds."""
    current = track[frame]
    keep = visible(current)
    head_view = head_only(current)
    if keep.sum() < 4 and not head_view:
        keep = visible(current, 0.05)
    if not keep.any():
        return None
    neighbors = np.stack([track[t] for t in range(frame - 2, frame + 3) if t in track])
    coords = current[:, :2].copy()
    reliable = visible(neighbors)
    for j in np.flatnonzero(keep):
        adjacent = neighbors[reliable[:, j], j, :2]
        if len(adjacent) >= 3:
            coords[j] = 0.5 * (coords[j] + np.median(adjacent, axis=0))
    xy = coords[keep]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    w, h = hi - lo
    # Shoulder width, nose-neck distance and interocular spacing estimate head size.
    estimates = []
    for a, b, scale in [(2, 5, .52), (0, 1, 1.05), (14, 15, 2.5), (16, 17, 1.1)]:
        if keep[a] and keep[b]:
            estimates.append(scale * np.linalg.norm(coords[a] - coords[b]))
    if head_view:
        # In profile, a nose and a single ear are more useful than foreshortened
        # interocular distance. Bound the estimate in terms of observed extent.
        if keep[0] and (keep[16] != keep[17]):
            ear = 16 if keep[16] else 17
            estimates.append(1.65 * np.linalg.norm(coords[0] - coords[ear]))
        size = max(estimates, default=1.65 * max(w, h))
        size = max(8., min(size, 2.6 * max(w, h)))
        center = (lo[0] + hi[0]) / 2
        return expand_box([center - 1.04 * size, lo[1] - .97 * size,
                           center + 1.04 * size, hi[1] + 2.15 * size],
                          width, height, 0)
    head = float(np.median(estimates)) if estimates else max(h * .20, w * .23)
    head = max(8, min(head, max(15, 1.3 * max(w, h))))
    margin_x = max(5, .12 * w, .38 * head, (.30 * h - w) / 2)
    x1, y1 = lo - [margin_x, max(5, .08 * h, .42 * head)]
    x2, y2 = hi + [margin_x, max(5, .09 * h, .36 * head)]
    if keep[1]:
        neck_y = coords[1, 1]
        y1 = min(y1, neck_y - 2.0 * head)
        # In close-ups OpenPose often stops at the shoulders. Include the
        # visible torso below the neck, bounded by the frame and body scale.
        if not keep[8:14].any() and (keep[2] or keep[5]):
            y2 = max(y2, neck_y + 2.0 * head)
    for j in (0, 14, 15, 16, 17):
        if keep[j]:
            x, y = coords[j]
            y1, y2 = min(y1, y - 1.0 * head), max(y2, y + .65 * head)
            x1, x2 = min(x1, x - .65 * head), max(x2, x + .65 * head)
    return expand_box([x1, y1, x2, y2], width, height, 0)


def affinity(body, joints, face):
    """Constrain EMOTIC's body/face assignment with corresponding head landmarks."""
    if body is None:
        return None
    score = person_face_score(body, face["bbox"], face["score"])
    if score is None:
        return None
    x1, y1, x2, y2 = face["bbox"]
    scale = np.array([x2 - x1, y2 - y1])
    good = visible(joints, .1)
    # OpenPose indexes subject right eye first. SCRFD orders eye points by image x.
    errors = []
    for pose_idx, landmark in ((0, 2), (14, 0), (15, 1)):
        if good[pose_idx]:
            delta = (joints[pose_idx, :2] - face["keypoints"][landmark]) / scale
            errors.append(np.linalg.norm(delta))
    if not errors:
        return None
    distance = float(np.median(errors))
    if distance > .48:
        return None
    return .45 * score + .55 * (1 - distance)


def match(tracks, t, faces, width, height):
    """Compete with other visible tracks too, so bystanders cannot donate a face."""
    ids = sorted(pid for pid in tracks if t in tracks[pid])
    bodies = [pose_box(tracks[pid], t, width, height) for pid in ids]
    n = len(faces)
    weights = np.zeros((len(ids), n + len(ids)))
    for i, pid in enumerate(ids):
        for j, face in enumerate(faces):
            weights[i, j] = affinity(bodies[i], tracks[pid][t], face) or 0.
    result = {}
    for i, j in zip(*linear_sum_assignment(-weights)):
        pid, score = ids[i], float(weights[i, j])
        face = faces[j] if j < n and score > 0 else None
        ambiguous = False
        short = 0.
        if face:
            rival = max(np.delete(weights[i], j).max(initial=0),
                        np.delete(weights[:, j], i).max(initial=0))
            ambiguous = bool(score - rival <= .08)
            x1, y1, x2, y2 = face["bbox"]
            short = min(x2 - x1, y2 - y1)
        valid = bool(face and not ambiguous)
        reliable = valid and short >= 24 and face["score"] >= .6
        result[pid] = dict(
            head_only=head_only(tracks[pid][t]),
            body_bbox=bodies[i], valid_person=bodies[i] is not None,
            matched_face_index=int(j) if face else None,
            face_bbox=face["bbox"] if face else None,
            face_crop_bbox=expand_box(face["bbox"], width, height, .15) if valid else None,
            face_short_side=short, face_detection_score=face["score"] if face else None,
            match_score=score if face else None, ambiguous_match=ambiguous,
            valid_face=valid, face_reliable=reliable)
    return result
