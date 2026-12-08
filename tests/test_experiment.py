import unittest
from unittest.mock import Mock

import numpy as np

from pose.data import JOINTS, METHODS
from pose.evaluation import angle_report, joint_report, summary, video_counts
from pose.fusion import combine, fill_short_gaps
from pose.models import yolo_pose


class TestExperiment(unittest.TestCase):
    def test_hidden_frame_breaks_gap_and_angles_need_three_points(self):
        reference = np.full((5, len(JOINTS), 2), np.nan)
        reference[:, JOINTS.index("right_hip")] = [1., 0.]
        reference[:, JOINTS.index("right_knee")] = [0., 0.]
        reference[:, JOINTS.index("right_ankle")] = [0., 1.]
        knee = JOINTS.index("right_knee")
        reference[2, knee] = np.nan
        data = {method: reference.copy() for method in METHODS}
        data["size"] = (60, 80)
        data["yolo"][1:4, knee] = np.nan
        data["mediapipe"][0, JOINTS.index("right_ankle")] = [-1., 0.]
        point = joint_report(data, reference).query("method == 'yolo' and joint == 'right_knee'").iloc[0]
        self.assertEqual((point.visible, point.missing, point.longest_missing_frames), (4, 2, 1))
        angle = angle_report(data, reference).query("method == 'mediapipe' and joint == 'right_knee'").iloc[0]
        self.assertEqual((angle.matched, angle.mae_deg, angle.common, angle.common_mae_deg), (4, 22.5, 2, 45))

    def test_yolo_portrait_padding_and_joint_order(self):
        frame = np.zeros((480, 240, 3), dtype=np.uint8)
        prediction = np.zeros((1, 56, 2), dtype=np.float32)
        prediction[0, 4, 1] = .9
        skeleton = prediction[0, 5:, 1].reshape(17, 3)
        skeleton[:] = [[200 + i, 100 + i, .8] for i in range(17)]
        skeleton[5, 0] = 190  # Поле слева от исходного кадра
        skeleton[6, 2] = .1
        net = Mock()
        net.forward.return_value = prediction
        points = yolo_pose(net, frame, threshold=.5)
        self.assertTrue(np.isnan(points[:2]).all())
        np.testing.assert_allclose(points[2:], [[i, 100 + i] for i in range(7, 17)])

    def test_conflict_and_internal_gaps(self):
        a = np.array([[[0., 0]], [[1, 1]], [[np.nan, np.nan]], [[2, 2]], [[9, 9]], [[20, 20]]])
        b = np.array([[[0., 0]], [[10, 1]], [[np.nan, np.nan]], [[2, 2]], [[2.1, 2.1]], [[30, 30]]])
        merged = combine(a, b, distance=2)[:, 0]
        np.testing.assert_allclose(merged[[1, 4]], [[1, 1], [2.1, 2.1]])
        time = np.array([0, 10, 30, 40, 50, 60])
        filled = fill_short_gaps(merged, time, max_gap=1)
        np.testing.assert_allclose(filled[2], [1 + 2 / 3, 1 + 2 / 3])
        self.assertTrue(np.isnan(filled[-1]).all())
        np.testing.assert_equal(fill_short_gaps(merged, time, max_gap=0), merged)

    def test_shared_error_missing_and_interpolated_points(self):
        data = {"size": (60, 80), "time_ms": [0], "ms_per_frame": [2, 3, 6, 5.5]}
        for method in METHODS:
            data[method] = np.full((1, len(JOINTS), 2), np.nan)
            data[method][0, 0] = [3., 4.]
        data["fusion"][0, 1] = [0., 2.]
        labels = {(0, JOINTS[0]): (0., 0.), (0, JOINTS[1]): (0., 0.), (0, JOINTS[2]): None}
        counts = video_counts(data, labels)
        baseline = summary("total", "all", "yolo", counts["yolo"])
        full = summary("total", "all", "fusion", counts["fusion"])
        self.assertEqual((baseline["marked"], baseline["visible"], baseline["missing_pct"]), (3, 2, 50))
        self.assertEqual((full["mean_error_pct"], full["common_error_pct"]), (3.5, 5))
        self.assertEqual((full["filled_visible"], full["filled_error_pct"]), (1, 2))
        empty = summary("total", "all", "fusion", video_counts(data, {})["fusion"])
        self.assertIsNone(empty["missing_pct"])
        self.assertIsNone(empty["mean_error_pct"])


if __name__ == "__main__":
    unittest.main()
