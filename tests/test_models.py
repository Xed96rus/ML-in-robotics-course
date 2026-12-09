"""Проверки настоящих весов на одном размеченном кадре Penn Action."""

import unittest

import cv2
import numpy as np

from pose.data import JOINTS, capture_video, read_labels
from pose.models import mediapipe_pose, open_mediapipe, open_yolo, yolo_pose
from tools.penn_action import VIDEO_SHA, prepare_sample


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        video, path = prepare_sample()
        cap = capture_video(video)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
            ok, cls.frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise OSError("Не удалось прочитать кадр 25")
        labels = read_labels(path, VIDEO_SHA, 480, 270, 74)
        cls.reference = np.array([labels[25, joint] for joint in JOINTS], dtype=float)

    def check_pose(self, points):
        self.assertEqual(points.shape, (12, 2))
        detected = np.isfinite(points).all(axis=1)
        self.assertGreaterEqual(detected.sum(), 4)
        width, height = 480, 270
        self.assertTrue(((points[detected] >= 0) & (points[detected] < [width, height])).all())
        distances = np.linalg.norm(points[detected] - self.reference[detected], axis=1)
        self.assertLess(np.median(distances), 0.1 * np.hypot(width, height))

    def test_mediapipe(self):
        with open_mediapipe() as model:
            self.check_pose(mediapipe_pose(model, self.frame, 0, threshold=0.5))

    def test_yolo(self):
        model = open_yolo()
        self.check_pose(yolo_pose(model, self.frame, threshold=0.5))
        empty = yolo_pose(model, np.zeros_like(self.frame), threshold=0.5)
        self.assertTrue(np.isnan(empty).all())
