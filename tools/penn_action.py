"""Скачать запись 1698 и привести её исходную разметку к схеме курсовой."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import cv2
from scipy.io import loadmat

from pose.data import ROOT, capture_video, fingerprint, save_labels

SAMPLE = ROOT / "data" / "penn_action"
CLIP = Path("squat/1698.mp4")
REVISION = "7f316373c04c2fcbcc5eaf269554544e241ed835"
SOURCE = f"https://huggingface.co/datasets/dronefreak/Penn-Action/resolve/{REVISION}"
VIDEO_SHA = "62558f4699f7ca8c9834cf97feb77e91467b5c327edf04b058eb2ed2f9dd626e"
LABEL_SHA = "dbc2829eee16237e9b65067456f88f3765ebb8544c9d13a1e4d00555bb5193a9"
# Имена столбцов сверены на кадрах этой записи до запуска детекторов
PENN_JOINTS = (
    "head", "right_shoulder", "left_shoulder", "right_elbow", "left_elbow",
    "right_wrist", "left_wrist", "right_hip", "left_hip", "right_knee",
    "left_knee", "right_ankle", "left_ankle",
)


def fetch(url, path, digest, size, byte_range=None):
    if path.is_file() and fingerprint(path) == digest:
        return
    headers = {"Range": byte_range} if byte_range else {}
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        if byte_range and response.status != 206:
            raise OSError("Сервер не вернул запрошенную часть архива разметки")
        content = response.read(size + 1)
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Файл отличается от проверенной версии: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def prepare_sample(folder=SAMPLE):
    video = folder / "raw" / CLIP
    annotation = folder / "source" / "1698.mat"
    fetch(f"{SOURCE}/data/test/1698.mp4", video, VIDEO_SHA, 490191)
    # Смещение и длина элемента labels/1698.mat в tar закреплённой ревизии
    fetch(f"{SOURCE}/original/labels_mat.tar?clip=1698", annotation, LABEL_SHA, 3109,
          byte_range="bytes=8381952-8385060")

    data = loadmat(annotation)
    height, width, count = map(int, data["dimensions"][0])
    cap = capture_video(video)
    try:
        actual = tuple(round(cap.get(prop)) for prop in (
            cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if actual != (height, width, count) or any(data[k].shape != (count, 13) for k in ("x", "y", "visibility")):
        raise ValueError("Размеры или число кадров видео и разметки расходятся")

    labels = {}
    for frame in range(count):
        for column, joint in enumerate(PENN_JOINTS[1:], start=1):
            point = None
            if data["visibility"][frame, column]:
                # Визуализатор авторов использует пиксельные индексы MATLAB от 1
                x = float(data["x"][frame, column]) - 1
                y = float(data["y"][frame, column]) - 1
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Видимая точка за границей кадра: {frame}, {joint}")
                point = (x, y)
            labels[frame, joint] = point
    label_file = folder / "annotations" / f"{CLIP}.csv"
    save_labels(label_file, VIDEO_SHA, labels)
    return video, label_file


if __name__ == "__main__":
    for path in prepare_sample():
        print(path)
