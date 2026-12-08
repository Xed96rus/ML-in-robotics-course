"""Оценка общих точек позы в пикселях исходного кадра."""

import cv2
import mediapipe as mp
import numpy as np

from pose.data import WEIGHTS

MP_IDS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO_IDS = list(range(5, 17))
MP_FULL_IDS = [0, 2, 5, 7, 8] + MP_IDS
COCO_FULL_IDS = list(range(17))
INPUT_SIZE = (640, 480)


def open_mediapipe():
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(WEIGHTS / "pose_landmarker_full.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def open_yolo():
    net = cv2.dnn.readNetFromONNX(str(WEIGHTS / "yolo11n-pose.onnx"))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def filter_points(points, width, height, threshold):
    x, y, score = points.T
    valid = (score >= threshold) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return np.where(valid[:, None], points[:, :2], np.nan)


def mediapipe_pose(model, frame, timestamp, threshold, *, indices=MP_IDS):
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = model.detect_for_video(image, timestamp)
    if not result.pose_landmarks:
        return np.full((len(indices), 2), np.nan)
    landmarks = result.pose_landmarks[0]
    points = []
    for index in indices:
        p = landmarks[index]
        points.append((p.x * width, p.y * height, p.visibility))
    return filter_points(np.array(points), width, height, threshold)


def letterbox(frame):
    height, width = frame.shape[:2]
    target_w, target_h = INPUT_SIZE
    scale = min(target_w / width, target_h / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (target_w - w) // 2, (target_h - h) // 2
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(frame, (w, h))
    return canvas, (left, top), (w / width, h / height)


def yolo_pose(net, frame, threshold, person_threshold=0.5, *, indices=COCO_IDS):
    canvas, padding, scale = letterbox(frame)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255, INPUT_SIZE, swapRB=True)
    net.setInput(blob)
    candidates = net.forward()[0].T
    person = candidates[np.argmax(candidates[:, 4])]
    if person[4] < person_threshold:
        return np.full((len(indices), 2), np.nan)
    points = person[5:].reshape(17, 3)[indices].copy()
    points[:, :2] = (points[:, :2] - padding) / scale
    height, width = frame.shape[:2]
    return filter_points(points, width, height, threshold)
