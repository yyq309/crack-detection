"""Calibrated ground regions for fixed robot camera mounts."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def load_ground_profile(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    size = data["reference_size"]
    polygon = np.asarray(data["ground_polygon"], dtype=float)
    if (len(size) != 2 or any(type(value) is not int or value <= 0 for value in size)
            or polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or not np.all(np.isfinite(polygon) & (polygon >= 0) & (polygon <= 1))):
        raise ValueError("Invalid ground profile: expected reference size and normalized polygon")
    if cv2.contourArea(polygon.astype(np.float32)) < 0.01:
        raise ValueError("Ground profile has no usable area")
    return {"name": data["name"], "reference_size": size, "ground_polygon": polygon}


def valid_ground(profile: dict, image_size: tuple[int, int]) -> np.ndarray:
    """Use True for visible ground pixels in original RGB coordinates."""
    width, height = image_size
    reference_width, reference_height = profile["reference_size"]
    if abs((width * reference_height) / (height * reference_width) - 1) > 0.01:
        raise ValueError("Image aspect ratio differs from the camera ground profile")
    points = np.rint(profile["ground_polygon"] * (width - 1, height - 1)).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def resize_ground(ground: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Only keep pixels whose resized footprint stays inside the allowed region."""
    if ground.ndim != 2:
        raise ValueError("Ground mask must be a two-dimensional RGB-aligned array")
    if ground.shape == output_shape:
        return ground.astype(bool, copy=False)
    height, width = output_shape
    shrinking = height <= ground.shape[0] and width <= ground.shape[1]
    method = cv2.INTER_AREA if shrinking else cv2.INTER_NEAREST
    coverage = cv2.resize(ground.astype(np.float32), (width, height), interpolation=method)
    return coverage >= 0.999


def suppress_non_ground(candidate: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Remove robot pixels before any crack component, measurement, or alarm uses the mask."""
    if candidate.ndim != 2:
        raise ValueError("Crack mask must be two-dimensional")
    return np.asarray(candidate, dtype=bool) & resize_ground(ground, candidate.shape)
