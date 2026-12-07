"""Объединение измерений и восстановление коротких пропусков."""

import numpy as np


def combine(mediapipe, yolo, distance):
    combined = np.full_like(mediapipe, np.nan, dtype=float)
    for frame, (mp_points, yolo_points) in enumerate(zip(mediapipe, yolo)):
        mp_valid = np.isfinite(mp_points).all(axis=1)
        yolo_valid = np.isfinite(yolo_points).all(axis=1)
        both = mp_valid & yolo_valid
        combined[frame, mp_valid & ~yolo_valid] = mp_points[mp_valid & ~yolo_valid]
        combined[frame, yolo_valid & ~mp_valid] = yolo_points[yolo_valid & ~mp_valid]

        agree = both & (np.linalg.norm(mp_points - yolo_points, axis=1) <= distance)
        combined[frame, agree] = (mp_points[agree] + yolo_points[agree]) / 2
        if frame == 0:
            continue
        previous = combined[frame - 1]
        for joint in np.flatnonzero(both & ~agree):
            candidates = np.array([mp_points[joint], yolo_points[joint]])
            distances = np.linalg.norm(candidates - previous[joint], axis=1)
            if np.min(distances) <= distance:
                combined[frame, joint] = candidates[np.argmin(distances)]
    return combined


def fill_short_gaps(coordinates, time, max_gap):
    filled = coordinates.copy()
    missing = ~np.isfinite(coordinates).all(axis=1)
    valid_indices = np.flatnonzero(~missing)
    for left, right in zip(valid_indices[:-1], valid_indices[1:]):
        gap = right - left - 1
        if 0 < gap <= max_gap:
            weights = (time[left + 1:right] - time[left]) / (time[right] - time[left])
            filled[left + 1:right] = coordinates[left] + weights[:, None] * (
                coordinates[right] - coordinates[left]
            )
    return filled
