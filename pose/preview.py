"""Сохранить рядом оценки MediaPipe, YOLO и объединённого метода на исходном видео."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from pose.data import BONES, RAW, RESULTS, capture_video, fingerprint


def draw_pose(image, points, recovered, title, size):
    width, height = size
    scale = np.array([width / image.shape[1], height / image.shape[0]])
    panel = cv2.resize(image, size)
    coords = [tuple(np.rint(p * scale).astype(int)) if np.isfinite(p).all() else None for p in points]
    for a, b in BONES:
        if coords[a] is not None and coords[b] is not None:
            cv2.line(panel, coords[a], coords[b], (235, 180, 55), 2, cv2.LINE_AA)
    for i, point in enumerate(coords):
        if point is not None:
            color = (0, 165, 255) if recovered[i] else (65, 225, 85)
            cv2.circle(panel, point, 3, color, -1, cv2.LINE_AA)
    panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title, (7, 23), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def render(video, archive, output, reference=None):
    if not archive.exists():
        raise SystemExit(f"Сначала обработай видео через run_experiment.py: {video}")
    with np.load(archive, allow_pickle=False) as data:
        if str(data["sha256"]) != fingerprint(video):
            raise ValueError(f"{video}: исходный файл изменился, повтори обработку")
        methods = ("mediapipe", "yolo", "fusion")
        predictions = [data[method] for method in methods]
        restored = np.isfinite(predictions[2][:, :, 0]) & ~np.isfinite(data["fusion_no_fill"][:, :, 0])
        width, height = data["size"]
        fps = float(data["fps"])
    scale = min(510 / width, 560 / height, 2)
    size = (max(2, 2 * round(width * scale / 2)), max(2, 2 * round(height * scale / 2)))
    output_size = (3 * size[0], size[1] + 32)
    if reference is not None:
        if reference.shape != predictions[0].shape:
            raise ValueError("Разметка и видео имеют разное число кадров или суставов")
        output_size = (2 * size[0], 2 * (size[1] + 32))
        example = int(np.isfinite(reference).all(axis=2).sum(axis=1).argmax())
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = capture_video(video)
    with NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size)
    try:
        if not writer.isOpened():
            raise ValueError("OpenCV не открыл MP4 для записи")
        try:
            for index in range(len(restored)):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"{video}: ошибка чтения кадра {index}")
                panels = []
                for method, points in zip(methods, predictions):
                    recovered = restored[index] if method == "fusion" else np.zeros(restored.shape[1], dtype=bool)
                    panels.append(draw_pose(frame, points[index], recovered, method, size))
                if reference is None:
                    combined = cv2.hconcat(panels)
                else:
                    ref_panel = draw_pose(frame, reference[index], np.zeros(restored.shape[1], dtype=bool),
                                          f"Penn Action | frame {index}", size)
                    combined = cv2.vconcat([cv2.hconcat([ref_panel, panels[0]]), cv2.hconcat(panels[1:])])
                    if index == example and not cv2.imwrite(str(output.with_suffix(".jpg")), combined):
                        raise OSError("Не удалось сохранить кадр сравнения")
                writer.write(combined)
        finally:
            writer.release()
        temp_path.replace(output)
    finally:
        capture.release()
        temp_path.unlink(missing_ok=True)
    print(f"Видео для сравнения: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    name = args.video.resolve().relative_to(args.raw.resolve())
    render(args.video, args.results / "predictions" / f"{name}.npz", args.results / "preview" / name / "comparison.mp4")


if __name__ == "__main__":
    main()
