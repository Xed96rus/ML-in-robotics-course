"""Ручная разметка исходных кадров одного видео."""

import argparse
import csv
from pathlib import Path

import cv2

from pose.data import JOINTS, LABEL_FIELDS, LABELS, RAW, capture_video, fingerprint, read_labels

WINDOW = "Pose annotation"


def save_labels(path, digest, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(LABEL_FIELDS)
        for (frame, joint), point in sorted(labels.items()):
            xy = ("", "") if point is None else point
            writer.writerow((digest, frame, joint, int(point is not None), *xy))
    temporary.replace(path)


def annotate_frame(image, frame, labels, save, review):
    height, width = image.shape[:2]
    scale = min(1050 / width, 700 / height, 2)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(image, (w, h))
    pending = [i for i, joint in enumerate(JOINTS) if (frame, joint) not in labels]
    if not pending and not review:
        return True
    index = 0 if review else pending[0]
    click = []

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < w and 0 <= y < h:
            click[:] = [(min(width - 1, int((x + 0.5) * width / w)),
                         min(height - 1, int((y + 0.5) * height / h)))]

    cv2.setMouseCallback(WINDOW, on_mouse)
    while index < len(JOINTS):
        canvas = cv2.copyMakeBorder(resized, 0, 62, 0, max(0, 550 - w), cv2.BORDER_CONSTANT)
        for joint in JOINTS:
            point = labels.get((frame, joint))
            if point is not None:
                xy = (int(point[0] * w / width), int(point[1] * h / height))
                cv2.circle(canvas, xy, 3, (20, 220, 30), -1)
        cv2.putText(canvas, f"Frame {frame} | {JOINTS[index]} ({index + 1}/{len(JOINTS)})",
                    (6, h + 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
        cv2.putText(canvas, "Click: visible | X: hidden | B: back | Q: save and quit",
                    (6, h + 48), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(30) & 255
        if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if key == ord("b"):
            index = max(0, index - 1)
            click.clear()
        elif key == ord("x") or click:
            labels[frame, JOINTS[index]] = click.pop() if click else None
            save()
            index += 1
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Путь к исходному видео")
    parser.add_argument("--stride", type=int, default=25, help="Интервал между кадрами для разметки")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--review", action="store_true", help="Заново пройти уже размеченные кадры")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride должен быть положительным")
    name = args.video.resolve().relative_to(args.raw.resolve())
    path = args.labels / f"{name}.csv"
    digest = fingerprint(args.video)
    capture = capture_video(args.video)
    try:
        labels = None
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if labels is None:
                height, width = image.shape[:2]
                labels = read_labels(path, digest, width, height, None)
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            if index % args.stride == 0:
                proceed = annotate_frame(image, index, labels, lambda: save_labels(path, digest, labels), args.review)
                if not proceed:
                    break
            index += 1
        if labels is None:
            raise ValueError(f"{args.video}: нет читаемых кадров")
    finally:
        capture.release()
        cv2.destroyAllWindows()
    print(f"Размечено точек: {len(labels)}. Файл: {path}")


if __name__ == "__main__":
    main()
