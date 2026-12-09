import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pose.data import FULL_JOINTS, JOINTS, METHODS
from run_experiment import read_poses
from tools.synthetic_h36m import ACTIONS, CAMERAS, camera_rows, limb_report


class TestSyntheticH36M(unittest.TestCase):
    def test_alignment_uses_all_actions(self):
        lengths = [[3, 5, 6, 5], [3, 6, 5, 6], [3, 5, 6, 6], [3, 5, 5, 6], [3, 5, 6, 6]]
        rows = [2, 0, 3, 1]
        timelines = {a: {"index": [list(range(n)) for n in group]} for a, group in zip(ACTIONS, lengths)}
        counts = {(a, cam): group[i] for a, group in zip(ACTIONS, lengths) for cam, i in zip(CAMERAS, rows)}
        self.assertEqual(camera_rows(timelines, counts), dict(zip(CAMERAS, rows)))
        counts[ACTIONS[0], CAMERAS[0]] = 10
        with self.assertRaises(ValueError):
            camera_rows(timelines, counts)

    def test_subset_is_applied_before_inference(self):
        frames = [np.full((2, 4, 3), i, dtype=np.uint8) for i in range(5)]
        with patch("run_experiment.capture_video") as opencap, patch("run_experiment.fingerprint"), \
                patch("run_experiment.open_mediapipe"), patch("run_experiment.mediapipe_pose") as mp, \
                patch("run_experiment.yolo_pose") as yolo:
            cap = opencap.return_value
            cap.get.side_effect = lambda prop: 25.0 if prop == cv2.CAP_PROP_FPS else 0
            cap.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
            mp.return_value = yolo.return_value = np.zeros((12, 2))
            result = read_poses("video", None, .5, .5, frame_indices=[0, 2, 4], intensity=.5)
            for detector in (mp, yolo):
                self.assertEqual([int(call.args[1][0, 0, 0]) for call in detector.call_args_list], [0, 1, 2])
            self.assertEqual(result["intensity"], .5)
            self.assertEqual([call.args[2] for call in mp.call_args_list], [0, 40, 80])
            self.assertEqual(list(result["time_ms"]), [0, 40, 80])
            self.assertEqual(yolo.call_count, 3)

    def test_no_reference_is_different_from_zero_errors(self):
        data = {"size": (60, 80), "ms_per_frame": [1, 2, 4, 3], "time_ms": [0, 40]}
        for method in METHODS:
            data[method] = np.full((2, len(JOINTS), 2), 10.)
        data["yolo"][0, JOINTS.index("right_wrist")] = np.nan
        labels = {(0, "right_wrist"): (10., 10.), (1, "left_elbow"): (13., 14.),
                  (0, "right_knee"): None}
        table = limb_report(data, labels).set_index(["limb", "method"])
        arm, leg = table.loc["arms", "yolo"], table.loc["legs", "yolo"]
        self.assertEqual((arm.visible_labels, arm.missing_visible, arm.common_error_pct), (2, 1, 5.))
        self.assertEqual((leg.found, leg.possible, leg.coverage_pct), (12, 12, 100.))
        self.assertTrue(np.isnan(leg.missing_visible) and np.isnan(leg.common_error_pct))

    def test_full_pose_requires_head_and_all_limbs_in_the_same_frame(self):
        data = {"size": (60, 80), "ms_per_frame": [1, 2, 4, 3], "time_ms": [0, 40], "joints": FULL_JOINTS}
        for method in METHODS:
            data[method] = np.full((2, 17, 2), 10.)
        data["yolo"][0, FULL_JOINTS.index("nose")] = np.nan
        data["yolo"][1, FULL_JOINTS.index("left_knee")] = np.nan
        report = limb_report(data, {(0, "nose"): (10., 10.)}).set_index(["limb", "method"])
        for group, found, complete in [("arms", 12, 2), ("legs", 11, 1), ("limbs", 23, 1), ("body", 32, 0)]:
            row = report.loc[group, "yolo"]
            self.assertEqual((row.found, row.complete_frames), (found, complete))
        self.assertEqual(report.loc[("body", "yolo"), "missing_visible"], 1)
