import unittest
import numpy as np

from scripts.bold.geometry import choose_frames, unpack, match
from scripts.bold.prepare import annotate, movie_folds


def pose(x):
    a = np.zeros((18, 3))
    for i, dx, y in [(0, 0, 45), (1, 0, 75), (2, -32, 75), (5, 32, 75),
                     (14, -8, 38), (15, 8, 38), (8, -20, 120), (11, 20, 120)]:
        a[i] = x + dx, y, .9
    return a


def face(x):
    return dict(bbox=[x-16, 25, x+16, 65], score=.95,
                keypoints=[[x-8, 38], [x+8, 38], [x, 45]])


class TestBoLD(unittest.TestCase):
    def test_movie_origin_and_uncovered_person(self):
        rows = [np.r_[n + 400, pid, pose(pid*90).flatten()]
                for pid, times in [(1, [0, 1]), (2, [1, 2]), (3, [3])] for n in times]
        tracks, origin = unpack(np.stack(rows), 4)
        self.assertEqual(origin, 400)
        frames, _ = choose_frames([(3, 3, 3), (2, 1, 2), (1, 0, 1)], tracks)
        self.assertEqual(frames, {1: [1, 2], 3: [3]})

    def test_fallback(self):
        weak = pose(50)
        weak[2:] = 0
        tracks = {0: {5: weak}, 1: {5: pose(100)}}
        frames, reasons = choose_frames([(1, 0, 2), (0, 4, 6)], tracks)
        self.assertEqual(frames, {5: [0, 1]})
        self.assertEqual(reasons, {1: "outside_window", 0: "weak_pose"})

    def test_close_up(self):
        points = pose(50)
        points[8:14] = 0
        record = match({0: {0: points}}, 0, [], 120, 128)[0]
        self.assertEqual(record["body_bbox"][-1], 128)
        self.assertIsNone(record["face_crop_bbox"])

    def test_profile_with_no_shoulders(self):
        points = np.zeros((18, 3))
        points[[0, 14, 16]] = [[128, 164, .7], [122, 153, .5], [96, 171, .8]]
        record = match({2: {0: points}}, 0, [], 480, 360)[2]
        self.assertTrue(record["head_only"])
        x, y, xx, yy = record["body_bbox"]
        self.assertTrue(x < 85 and xx > 145 and y < 120 and yy > 260)
        self.assertFalse(record["face_reliable"])

    def test_one_to_one(self):
        tracks = {0: {1: pose(50)}, 1: {1: pose(100)}}
        pairs = match(tracks, 1, [face(100), face(50)], 150, 140)
        self.assertEqual(pairs[0]["matched_face_index"], 1)
        self.assertTrue(pairs[1]["face_reliable"])
        self.assertFalse(match(tracks, 1, [], 150, 140)[0]["valid_face"])
        tracks[1] = tracks[0]
        pairs = match(tracks, 1, [face(50)], 150, 140)
        self.assertFalse(any(r["valid_face"] for r in pairs.values()))

    def test_schema(self):
        people = {"003/x.mp4/a.mp4": {1: {}}}
        row = [next(iter(people)), "1", "2", "3"]
        sample = next(annotate("test", [row], people, [], {}))
        self.assertIsNone(sample["scores"])
        train = row + ["0.5"] + ["0"] * 25 + ["1"] * 7
        sample = next(annotate("train", [train], people, list(reversed(range(26))), {}))
        self.assertEqual(sample["target_indices"], [25])
        rows = [[f"003/{i}.mp4/a.mp4"] for i in range(105)]
        self.assertEqual(movie_folds(rows), movie_folds(rows[::-1]))
        self.assertEqual(set(movie_folds(rows).values()), set(range(7)))
