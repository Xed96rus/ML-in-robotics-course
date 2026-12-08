"""Сравнить методы на одних и тех же записях и видимых размеченных суставах."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from pose.data import JOINTS, LABELS, METHODS, RAW, RESULTS, fingerprint, read_labels, recordings


def reference_points(frames, labels, joints=JOINTS):
    reference = np.full((frames, len(joints), 2), np.nan)
    for (frame, joint), point in labels.items():
        if point is not None:
            reference[frame, joints.index(joint)] = point
    return reference


def video_counts(data, labels):
    width, height = data["size"]
    frames = len(data["time_ms"])
    reference = reference_points(frames, labels)
    visible = np.isfinite(reference).all(axis=2)
    common = visible.copy()
    for method in METHODS:
        common &= np.isfinite(data[method]).all(axis=2)
    before_fill = np.isfinite(data["fusion_no_fill"]).all(axis=2)

    counts = {}
    for method, time in zip(METHODS, data["ms_per_frame"]):
        points = data[method]
        valid = np.isfinite(points).all(axis=2)
        paired = visible & valid
        error = 100 * np.linalg.norm(points - reference, axis=2) / np.hypot(width, height)
        filled = paired & ~before_fill if method == "fusion" else np.zeros_like(visible)
        counts[method] = {
            "frames": frames, "frame_ms": frames * time, "possible": valid.size, "found": int(valid.sum()),
            "marked": len(labels), "visible": int(visible.sum()), "paired": int(paired.sum()),
            "error_sum": error[paired].sum(), "common": int(common.sum()), "common_error_sum": error[common].sum(),
            "filled_visible": int(filled.sum()), "filled_error_sum": error[filled].sum(),
        }
    return counts


def ratio(a, b):
    return round(a / b, 5) if b else None


def summary(scope, name, method, values):
    return {
        "scope": scope, "name": name, "method": method,
        "frames": values["frames"], "coverage_pct": ratio(100 * values["found"], values["possible"]),
        "ms_per_frame": ratio(values["frame_ms"], values["frames"]),
        "marked": values["marked"], "visible": values["visible"], "matched": values["paired"],
        "missing": values["visible"] - values["paired"],
        "missing_pct": ratio(100 * (values["visible"] - values["paired"]), values["visible"]),
        "mean_error_pct": ratio(values["error_sum"], values["paired"]),
        "common": values["common"], "common_error_pct": ratio(values["common_error_sum"], values["common"]),
        "filled_visible": values["filled_visible"], "filled_error_pct": ratio(values["filled_error_sum"], values["filled_visible"]),
    }


def plot_summary(rows, path):
    total = [row for row in rows if row["scope"] == "total"]
    metrics = [("coverage_pct", "Получено точек, %"), ("ms_per_frame", "Время, мс/кадр")]
    if any(row["visible"] for row in total):
        metrics.extend([("missing_pct", "Пропуски видимых точек, %"),
                        ("common_error_pct", "Ошибка на общих точках, % диагонали")])
    fig = Figure(figsize=(10, 3.8 * (len(metrics) // 2)))
    axes = fig.subplots(len(metrics) // 2, 2, squeeze=False)
    for ax, (field, title) in zip(axes.flat, metrics):
        values = [row[field] for row in total]
        bars = ax.bar(range(len(total)), [v if v is not None else np.nan for v in values], color="#417e91")
        ax.set_xticks(range(len(total)), ["MediaPipe", "YOLO", "Fusion", "Без заполнения"], rotation=12)
        ax.set_title(title, fontsize=11)
        ax.bar_label(bars, labels=["—" if v is None else f"{v:.2f}" for v in values], padding=2)
        ax.margins(y=.18)
        if all(v is None for v in values):
            ax.text(.5, .5, "Нет общих точек", transform=ax.transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def joint_report(data, reference):
    visible = np.isfinite(reference).all(axis=2)
    diagonal = np.hypot(*data["size"])
    rows = []
    for method in METHODS:
        found = np.isfinite(data[method]).all(axis=2)
        errors = 100 * np.linalg.norm(data[method] - reference, axis=2) / diagonal
        for i, joint in enumerate(JOINTS):
            matched = visible[:, i] & found[:, i]
            missing = visible[:, i] & ~found[:, i]
            # Скрытая точка прерывает последовательность пропусков видимого сустава
            boundaries = np.flatnonzero(np.diff(missing.astype(int), prepend=0, append=0))
            lengths = boundaries[1::2] - boundaries[::2]
            rows.append({
                "method": method, "joint": joint, "visible": int(visible[:, i].sum()),
                "matched": int(matched.sum()), "missing": int(missing.sum()),
                "longest_missing_frames": int(lengths.max(initial=0)),
                "mean_error_pct": errors[matched, i].mean() if matched.any() else np.nan,
            })
    return pd.DataFrame(rows)


def joint_angle(points, side, joint):
    names = {"knee": ("hip", "knee", "ankle"), "elbow": ("shoulder", "elbow", "wrist")}
    first, center, last = [points[:, JOINTS.index(f"{side}_{name}")] for name in names[joint]]
    a, b = first - center, last - center
    length = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide((a * b).sum(axis=1), length, out=np.full(len(points), np.nan), where=length > 0)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def angle_report(data, reference):
    rows = []
    for side in ("left", "right"):
        for joint in ("knee", "elbow"):
            expected = joint_angle(reference, side, joint)
            errors = {method: np.abs(joint_angle(data[method], side, joint) - expected) for method in METHODS}
            common = np.isfinite(list(errors.values())).all(axis=0)
            for method, error in errors.items():
                matched = np.isfinite(error)
                rows.append({"method": method, "joint": f"{side}_{joint}",
                             "reference_frames": int(np.isfinite(expected).sum()), "matched": int(matched.sum()),
                             "mae_deg": error[matched].mean() if matched.any() else np.nan,
                             "common": int(common.sum()), "common_mae_deg": error[common].mean() if common.any() else np.nan})
    return pd.DataFrame(rows)


def plot_tracking(data, reference, path):
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    series = [("Penn Action", reference, "#202735"), ("MediaPipe", data["mediapipe"], "#21758e"),
              ("YOLO", data["yolo"], "#b45c25"), ("Fusion", data["fusion"], "#72843d")]
    for col, (side, label) in enumerate([("left", "Левая сторона"), ("right", "Правая сторона")]):
        wrist = JOINTS.index(f"{side}_wrist")
        for name, points, color in series:
            style = {"color": color, "label": name, "linewidth": 1.5,
                     "linestyle": "--" if name == "Penn Action" else "-"}
            axes[0, col].plot(joint_angle(points, side, "knee"), **style)
            axes[1, col].plot(100 * points[:, wrist, 1] / data["size"][1], **style)
        axes[0, col].set_title(label)
        axes[1, col].set_xlabel("Кадр")
        axes[1, col].invert_yaxis()
    axes[0, 0].set_ylabel("Внутренний угол колена, °")
    axes[1, 0].set_ylabel("Y запястья, % высоты кадра")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.savefig(path, dpi=150)


def evaluate(raw, labels_folder, results):
    totals = defaultdict(lambda: defaultdict(int))
    rows = []
    config = None
    for video in recordings(raw):
        name = video.relative_to(raw)
        output = results / "predictions" / f"{name}.npz"
        if not output.exists():
            raise SystemExit(f"Сначала обработай {name} через run_experiment.py")
        with np.load(output, allow_pickle=False) as data:
            digest = fingerprint(video)
            if str(data["sha256"]) != digest:
                raise ValueError(f"{name}: видео изменилось, повтори обработку")
            if tuple(data["joints"]) != JOINTS or tuple(data["methods"]) != METHODS:
                raise ValueError(f"{name}: другая схема точек или методов, повтори обработку")
            current = tuple(data[key].item() for key in ("mp_threshold", "yolo_threshold", "agreement", "max_gap"))
            if config is not None and current != config:
                raise ValueError("Для сводной таблицы обработай все записи с одинаковыми параметрами")
            config = current
            labels = read_labels(labels_folder / f"{name}.csv", digest, *data["size"], len(data["time_ms"]))
            counts = video_counts(data, labels)
        condition = name.parts[0] if len(name.parts) > 1 else "(без условия)"
        for method, values in counts.items():
            rows.append(summary("video", str(name), method, values))
            for group in (("condition", condition, method), ("total", "all", method)):
                for key, value in values.items():
                    totals[group][key] += value
    for group, values in totals.items():
        rows.append(summary(*group, values))
    save_summary(rows, results)
    return rows


def save_summary(rows, results):
    table = results / "summary.csv"
    figure = results / "summary.png"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_summary(rows, figure)
    print(f"Таблица: {table}\nГрафик: {figure}")
    for row in rows:
        if row["scope"] == "total":
            print(f"{row['method']:15} {row['ms_per_frame']:7.2f} мс/кадр, "
                  f"покрытие {row['coverage_pct']:.2f}%, видимых точек в разметке: {row['visible']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    evaluate(args.raw, args.labels, args.results)


if __name__ == "__main__":
    main()
