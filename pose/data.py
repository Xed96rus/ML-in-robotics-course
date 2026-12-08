"""Общие точки тела и расположение файлов эксперимента."""

import csv
import hashlib
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "annotations"
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "weights"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

JOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
FULL_JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear") + JOINTS
BONES = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7),
         (6, 7), (6, 8), (8, 10), (7, 9), (9, 11))
METHODS = ("mediapipe", "yolo", "fusion", "fusion_no_fill")
LABEL_FIELDS = ("video_sha256", "frame", "joint", "visible", "x", "y")


def recordings(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not files:
        raise SystemExit(f"Добавь видео в {folder}/<условие>/ и повтори запуск")
    return files


def fingerprint(video):
    with video.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_labels(path, digest, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(LABEL_FIELDS)
        for (frame, joint), point in sorted(labels.items()):
            xy = ("", "") if point is None else point
            writer.writerow((digest, frame, joint, int(point is not None), *xy))
    temporary.replace(path)


def read_labels(path, digest, width, height, frames, joints=JOINTS):
    labels = {}
    if not path.exists():
        return labels
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(LABEL_FIELDS):
            raise ValueError(f"{path}: неверные столбцы разметки")
        for row in reader:
            if row["video_sha256"] != digest:
                raise ValueError(f"{path}: разметка относится к другой версии видео")
            key = (int(row["frame"]), row["joint"])
            if key in labels or key[0] < 0 or (frames is not None and key[0] >= frames) or key[1] not in joints:
                raise ValueError(f"{path}: неверная или повторная запись {key}")
            if row["visible"] == "1":
                x, y = float(row["x"]), float(row["y"])
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"{path}: точка {key} за границей кадра")
                labels[key] = (x, y)
            elif row["visible"] == "0" and not row["x"] and not row["y"]:
                labels[key] = None
            else:
                raise ValueError(f"{path}: проверь видимость и координаты {key}")
    return labels


def capture_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV не открыл видео {path}")
    return capture
