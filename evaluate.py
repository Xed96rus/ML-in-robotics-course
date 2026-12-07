"""Сравнить методы на одних и тех же записях и видимых размеченных суставах."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import JOINTS, LABELS, METHODS, RAW, RESULTS, fingerprint, read_labels, recordings


def video_counts(data, labels):
    width, height = data["size"]
    frames = len(data["time_ms"])
    reference = np.full((frames, len(JOINTS), 2), np.nan)
    for (frame, joint), point in labels.items():
        if point is not None:
            reference[frame, JOINTS.index(joint)] = point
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
    fig, axes = plt.subplots(1 + (len(metrics) > 2), 2, figsize=(10, 3.8 * (len(metrics) // 2)), squeeze=False)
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
    plt.close(fig)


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
