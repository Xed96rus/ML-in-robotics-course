"""Сравнить отслеживание рук и ног и всей позы на полных записях synthetic_h36m.zip."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

from pose.data import FULL_JOINTS, JOINTS, LABELS, METHODS, RESULTS, ROOT, capture_video, read_labels
from pose.evaluation import reference_points
from pose.models import open_yolo
from run_experiment import prepare_coordinates, read_poses, save_predictions

ACTIONS = ("Phoning", "Photo", "Smoking", "Sitting", "SittingDown")
CAMERAS = ("54138969", "55011271", "58860488", "60457274")
DATA = ROOT / "data" / "synthetic_h36m"
OUTPUT = RESULTS / "synthetic_h36m" / "full_recordings"


def prepare_archive(archive, folder=DATA):
    with ZipFile(archive) as source:
        for action in ACTIONS:
            names = [f"{action}.{camera}.mp4" for camera in CAMERAS] + ["match_gt.json"]
            for name in names:
                target = folder / action / name
                target.parent.mkdir(parents=True, exist_ok=True)
                content = source.read(f"synthetic_h36m/{action}/{name}")
                if target.is_file() and target.read_bytes() == content:
                    continue
                with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    tmp.write(content)
                Path(tmp.name).replace(target)


def camera_rows(timelines, counts):
    # Длины двух роликов одной сцены могут совпасть, сравниваем сразу все пять сцен
    rows = {}
    for camera in CAMERAS:
        matches = [i for i in range(len(CAMERAS)) if all(
            len(timelines[action]["index"][i]) == counts[action, camera] for action in ACTIONS)]
        if len(matches) != 1:
            raise ValueError(f"Не удалось однозначно определить строку разметки камеры {camera}")
        rows[camera] = matches[0]
    if len(set(rows.values())) != len(CAMERAS):
        raise ValueError("Разные камеры соответствуют одной строке разметки")
    return rows


def aligned_frames(folder=DATA):
    timelines, counts, rates = {}, {}, []
    for action in ACTIONS:
        timelines[action] = json.loads((folder / action / "match_gt.json").read_text())
        for camera in CAMERAS:
            video = folder / action / f"{action}.{camera}.mp4"
            capture = capture_video(video)
            try:
                counts[action, camera] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                rates.append(capture.get(cv2.CAP_PROP_FPS))
            finally:
                capture.release()
    if not np.allclose(rates, rates[0]) or rates[0] <= 0:
        raise ValueError("Частоты воспроизведения камер отличаются")
    rows = camera_rows(timelines, counts)
    pairs = {}
    for action, timeline in timelines.items():
        source_ids = timeline["index"][0]
        for camera, row in rows.items():
            selected = timeline["match"][row]
            indices = timeline["index"][row]
            if (not selected or selected != sorted(set(selected)) or selected[0] < 0
                    or selected[-1] >= len(indices) or [indices[i] for i in selected] != source_ids):
                raise ValueError(f"{action}, камера {camera}: моменты движения не совпадают")
            pairs[action, camera] = selected
    return pairs, counts


def limb_report(poses, labels):
    joints = tuple(poses.get("joints", JOINTS))
    reference = reference_points(len(poses["time_ms"]), labels, joints)
    groups = {"arms": JOINTS[:6], "legs": JOINTS[6:], "limbs": JOINTS, "body": joints}
    rows = []
    for group, names in groups.items():
        indices = [i for i, joint in enumerate(joints) if joint in names]
        target = reference[:, indices]
        visible = np.isfinite(target).all(axis=2)
        common = visible.copy()
        for method in METHODS:
            common &= np.isfinite(poses[method][:, indices]).all(axis=2)
        for method, time in zip(METHODS, poses["ms_per_frame"]):
            points = poses[method][:, indices]
            found = np.isfinite(points).all(axis=2)
            missing = (visible & ~found).sum()
            error = 100 * np.linalg.norm(points - target, axis=2) / np.hypot(*poses["size"])
            rows.append({"limb": group, "method": method, "frames": len(found),
                         "complete_frames": int(found.all(axis=1).sum()),
                         "possible": found.size, "found": int(found.sum()), "coverage_pct": 100 * found.mean(),
                         "visible_labels": int(visible.sum()), "missing_visible": int(missing) if visible.any() else None,
                         "common": int(common.sum()), "common_error_pct": error[common].mean() if common.any() else np.nan,
                         "ms_per_frame": time})
    return pd.DataFrame(rows)


def run(archive, folder=DATA, output=OUTPUT, *, dimmed=False):
    prepare_archive(archive, folder)
    pairs, counts = aligned_frames(folder)
    model = open_yolo()
    tables = []
    matched_tables = []
    if dimmed:
        output = output / "dimmed_sittingdown"
    for (action, camera), indices in pairs.items():
        if dimmed and action != "SittingDown":
            continue
        relative = Path(action) / f"{action}.{camera}.mp4"
        measurements = read_poses(folder / relative, model, 0.5, 0.5, full_body=True,
                                  intensity=0.5 if dimmed else 1.0)
        poses = prepare_coordinates(measurements, 0.05, 2)
        frame_count = len(poses["time_ms"])
        if frame_count != counts[action, camera]:
            raise ValueError(f"{relative}: прочитано {frame_count} кадров из {counts[action, camera]}")
        poses["source_frames"] = np.arange(frame_count)
        poses["matched_frames"] = np.asarray(indices)
        save_predictions(output / "predictions" / f"{relative}.npz", poses)
        manual = read_labels(LABELS / "synthetic_h36m" / f"{relative}.csv", poses["sha256"],
                             *poses["size"], frame_count, FULL_JOINTS)
        order = {source: aligned for aligned, source in enumerate(indices)}
        labels = {(order[f], joint): xy for (f, joint), xy in manual.items() if f in order}
        matched = {**poses, "time_ms": poses["time_ms"][indices]}
        for method in METHODS:
            matched[method] = poses[method][indices]
        for table, collection in [(limb_report(poses, manual), tables), (limb_report(matched, labels), matched_tables)]:
            table.insert(0, "camera", camera)
            table.insert(0, "action", action)
            collection.append(table)
        print(f"{action}, {camera}: {frame_count} кадров", flush=True)
    results = pd.concat(tables, ignore_index=True)
    for name, table in [("all_frames.csv", results), ("matched_frames.csv", pd.concat(matched_tables))]:
        with NamedTemporaryFile(dir=output, suffix=".csv", delete=False, mode="w") as tmp:
            table.to_csv(tmp, index=False, float_format="%.5f")
        Path(tmp.name).replace(output / name)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dimmed", action="store_true", help="Повторить SittingDown при цифровом затемнении ×0,5")
    args = parser.parse_args()
    run(args.archive, dimmed=args.dimmed)
