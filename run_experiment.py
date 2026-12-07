"""Обработать записи из data/raw и сохранить координаты и времена."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np

from dataset import JOINTS, METHODS, RAW, RESULTS, capture_video, fingerprint, recordings
from fusion import combine, fill_short_gaps
from pose_models import mediapipe_pose, open_mediapipe, open_yolo, yolo_pose


def process_video(video, output, net, mp_threshold, yolo_threshold, agreement, max_gap):
    capture = capture_video(video)
    times, mp_frames, yolo_frames = [], [], []
    mp_seconds, yolo_seconds = 0.0, 0.0
    digest = fingerprint(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{video}: не удалось определить частоту кадров")
        with open_mediapipe() as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                if times and (width, height) != size:
                    raise ValueError(f"{video}: размер кадра изменился во время записи")
                size = (width, height)
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not np.isfinite(timestamp) or timestamp < 0 or (times and round(timestamp) <= times[-1]):
                    timestamp = times[-1] + max(1, round(1000 / fps)) if times else 0
                times.append(round(timestamp))

                start = perf_counter()
                mp_frames.append(mediapipe_pose(landmarker, frame, times[-1], mp_threshold))
                middle = perf_counter()
                yolo_frames.append(yolo_pose(net, frame, yolo_threshold))
                end = perf_counter()
                mp_seconds += middle - start
                yolo_seconds += end - middle
    finally:
        capture.release()
    if not times:
        raise ValueError(f"{video}: не удалось прочитать ни одного кадра")

    times = np.asarray(times)
    mp_frames = np.asarray(mp_frames)
    yolo_frames = np.asarray(yolo_frames)
    start = perf_counter()
    combined = combine(mp_frames, yolo_frames, agreement * np.hypot(*size))
    middle = perf_counter()
    filled = combined.copy()
    for joint in range(len(JOINTS)):
        filled[:, joint] = fill_short_gaps(combined[:, joint], times, max_gap)
    end = perf_counter()
    base_seconds = mp_seconds + yolo_seconds
    seconds = (mp_seconds, yolo_seconds, base_seconds + (end - start), base_seconds + (middle - start))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez_compressed(
            temp_path, sha256=digest, joints=JOINTS, methods=METHODS, size=size, fps=fps, time_ms=times,
            ms_per_frame=1000 * np.array(seconds) / len(times),
            mp_threshold=mp_threshold, yolo_threshold=yolo_threshold, agreement=agreement, max_gap=max_gap,
            mediapipe=mp_frames, yolo=yolo_frames, fusion_no_fill=combined, fusion=filled,
        )
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return len(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--mp-threshold", type=float, default=0.5)
    parser.add_argument("--yolo-threshold", type=float, default=0.5)
    parser.add_argument("--agreement", type=float, default=0.05, help="Допуск в долях диагонали")
    parser.add_argument("--max-gap", type=int, default=2, help="Максимальный внутренний пропуск в кадрах")
    args = parser.parse_args()
    if not all(0 <= p <= 1 for p in (args.mp_threshold, args.yolo_threshold, args.agreement)) or args.max_gap < 0:
        parser.error("Пороги должны быть в интервале [0, 1], длина пропуска — от 0")
    videos = recordings(args.raw)
    net = open_yolo()
    for video in videos:
        name = video.relative_to(args.raw)
        output = args.results / "predictions" / f"{name}.npz"
        count = process_video(video, output, net, args.mp_threshold, args.yolo_threshold, args.agreement, args.max_gap)
        print(f"{name} — обработано кадров: {count}", flush=True)


if __name__ == "__main__":
    main()
