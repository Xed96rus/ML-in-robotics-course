"""Обработать записи из data/raw и сохранить координаты и времена."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np

from pose.data import FULL_JOINTS, JOINTS, METHODS, RAW, RESULTS, capture_video, fingerprint, read_labels, recordings
from pose.evaluation import angle_report, joint_report, plot_tracking, reference_points, save_summary, summary, video_counts
from pose.fusion import combine, fill_short_gaps
from pose.models import COCO_FULL_IDS, COCO_IDS, MP_FULL_IDS, MP_IDS, mediapipe_pose, open_mediapipe, open_yolo, yolo_pose
from pose.preview import render
from tools.penn_action import CLIP, prepare_sample


def read_poses(video, net, mp_threshold, yolo_threshold, *, frame_indices=None, intensity=1.0, full_body=False):
    if not (0 <= mp_threshold <= 1 and 0 <= yolo_threshold <= 1):
        raise ValueError("Пороги моделей должны лежать в диапазоне от 0 до 1")
    if not 0 < intensity <= 1:
        raise ValueError("Коэффициент яркости должен быть больше нуля и не больше единицы")
    mp_ids = MP_FULL_IDS if full_body else MP_IDS
    yolo_ids = COCO_FULL_IDS if full_body else COCO_IDS
    levels = np.rint(intensity * np.arange(256)).astype(np.uint8) if intensity != 1 else None
    if frame_indices is not None:
        indices = list(frame_indices)
        if not indices or indices[0] < 0 or indices != sorted(set(indices)):
            raise ValueError("Номера кадров должны идти по возрастанию без повторов")
        selected = set(indices)
    digest = fingerprint(video)
    capture = capture_video(video)
    times, mp_frames, yolo_frames = [], [], []
    mp_seconds, yolo_seconds = 0.0, 0.0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{video}: не удалось определить частоту кадров")
        source_frame = -1
        with open_mediapipe() as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                source_frame += 1
                if frame_indices is not None and source_frame not in selected:
                    continue
                if levels is not None:
                    frame = cv2.LUT(frame, levels)
                height, width = frame.shape[:2]
                if times and (width, height) != size:
                    raise ValueError(f"{video}: размер кадра изменился во время записи")
                size = (width, height)
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
                if frame_indices is not None:
                    # Одинаковая шкала времени для всех выровненных камер
                    timestamp = len(times) * 1000 / fps
                if not np.isfinite(timestamp) or timestamp < 0 or (times and round(timestamp) <= times[-1]):
                    timestamp = times[-1] + max(1, round(1000 / fps)) if times else 0
                times.append(round(timestamp))

                start = perf_counter()
                mp_frames.append(mediapipe_pose(landmarker, frame, times[-1], mp_threshold, indices=mp_ids))
                middle = perf_counter()
                yolo_frames.append(yolo_pose(net, frame, yolo_threshold, indices=yolo_ids))
                end = perf_counter()
                mp_seconds += middle - start
                yolo_seconds += end - middle
    finally:
        capture.release()
    if frame_indices is not None and len(times) != len(indices):
        raise ValueError(f"{video}: часть запрошенных кадров отсутствует")
    if not times:
        raise ValueError(f"{video}: не удалось прочитать ни одного кадра")

    return {
        "joints": FULL_JOINTS if full_body else JOINTS, "sha256": digest, "size": size, "fps": fps, "time_ms": np.asarray(times), "intensity": intensity,
        "mp_threshold": mp_threshold, "yolo_threshold": yolo_threshold,
        "mediapipe": np.asarray(mp_frames), "yolo": np.asarray(yolo_frames),
        "ms_per_frame": 1000 * np.array([mp_seconds, yolo_seconds]) / len(times),
    }


def prepare_coordinates(measurements, agreement, max_gap):
    if not 0 <= agreement <= 1 or max_gap < 0:
        raise ValueError("Допуск должен лежать в диапазоне от 0 до 1, длина пропуска — от 0")
    times = measurements["time_ms"]
    distance = agreement * np.hypot(*measurements["size"])
    start = perf_counter()
    combined = combine(measurements["mediapipe"], measurements["yolo"], distance)
    middle = perf_counter()
    filled = combined.copy()
    for joint in range(combined.shape[1]):
        filled[:, joint] = fill_short_gaps(combined[:, joint], times, max_gap)
    end = perf_counter()
    mp_ms, yolo_ms = measurements["ms_per_frame"]
    full_ms = mp_ms + yolo_ms + (end - start) * 1000 / len(times)
    no_fill_ms = mp_ms + yolo_ms + (middle - start) * 1000 / len(times)
    return {
        **measurements, "joints": measurements.get("joints", JOINTS), "methods": METHODS, "agreement": agreement, "max_gap": max_gap,
        "fusion_no_fill": combined, "fusion": filled,
        "ms_per_frame": np.array([mp_ms, yolo_ms, full_ms, no_fill_ms]),
    }


def save_predictions(output, poses):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez_compressed(temp_path, **poses)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


def process_video(video, output, net, mp_threshold, yolo_threshold, agreement, max_gap):
    measurements = read_poses(video, net, mp_threshold, yolo_threshold)
    poses = prepare_coordinates(measurements, agreement, max_gap)
    save_predictions(output, poses)
    return len(poses["time_ms"])


def analyze_sample(poses, video, label_file, folder):
    archive = folder / "predictions" / f"{CLIP}.npz"
    save_predictions(archive, poses)
    labels = read_labels(label_file, poses["sha256"], *poses["size"], len(poses["time_ms"]))
    reference = reference_points(len(poses["time_ms"]), labels)
    counts = video_counts(poses, labels)
    rows = [summary("total", str(CLIP), method, counts[method]) for method in METHODS]
    save_summary(rows, folder)
    joints = joint_report(poses, reference)
    joints.to_csv(folder / "joints.csv", index=False, float_format="%.5f")
    angles = angle_report(poses, reference)
    angles.to_csv(folder / "angles.csv", index=False, float_format="%.5f")
    plot_tracking(poses, reference, folder / "tracking.png")
    render(video, archive, folder / "comparison.mp4", reference)
    return rows, joints, angles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--results", type=Path, help="Папка для результатов данного запуска")
    parser.add_argument("--penn-action", action="store_true", help="Полный эксперимент на записи 1698")
    parser.add_argument("--mp-threshold", type=float, default=0.5)
    parser.add_argument("--yolo-threshold", type=float, default=0.5)
    parser.add_argument("--agreement", type=float, default=0.05, help="Допуск в долях диагонали")
    parser.add_argument("--max-gap", type=int, default=2, help="Максимальный внутренний пропуск в кадрах")
    args = parser.parse_args()
    if not all(0 <= p <= 1 for p in (args.mp_threshold, args.yolo_threshold, args.agreement)) or args.max_gap < 0:
        parser.error("Пороги должны быть в интервале [0, 1], длина пропуска — от 0")
    if args.penn_action:
        video, label_file = prepare_sample()
        measurements = read_poses(video, open_yolo(), args.mp_threshold, args.yolo_threshold)
        poses = prepare_coordinates(measurements, args.agreement, args.max_gap)
        analyze_sample(poses, video, label_file, args.results or RESULTS / "penn_action")
        return
    videos = recordings(args.raw)
    net = open_yolo()
    for video in videos:
        name = video.relative_to(args.raw)
        output = (args.results or RESULTS) / "predictions" / f"{name}.npz"
        count = process_video(video, output, net, args.mp_threshold, args.yolo_threshold, args.agreement, args.max_gap)
        print(f"{name} — обработано кадров: {count}", flush=True)


if __name__ == "__main__":
    main()
