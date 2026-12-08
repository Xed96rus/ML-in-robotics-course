import unittest

from pose.data import JOINTS, read_labels
from tools.penn_action import VIDEO_SHA, prepare_sample


class TestPennAction(unittest.TestCase):
    def test_video_matches_visible_labels(self):
        _, path = prepare_sample()
        labels = read_labels(path, VIDEO_SHA, width=480, height=270, frames=74)
        self.assertEqual(len(labels), 74 * len(JOINTS))
        self.assertEqual(sum(p is not None for p in labels.values()), 815)
        self.assertEqual(labels[0, "left_shoulder"], (187.25, 5))
        self.assertIsNone(labels[0, "right_shoulder"])
