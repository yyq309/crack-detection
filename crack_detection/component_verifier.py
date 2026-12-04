"""Describe a proposed crack and its surroundings for local joint rejection."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

from .dense_robot import candidate_components


def component_head(channels):
    return nn.Sequential(nn.Linear(channels, 48), nn.LayerNorm(48), nn.GELU(),
                         nn.Linear(48, 16), nn.GELU(), nn.Linear(16, 1))


def components_from_map(values, threshold, span):
    candidates, labels = candidate_components(values, threshold, span)
    return [(box, labels[box[1]:box[3], box[0]:box[2]] == index) for _, box, index in candidates]


def bounds(box, shape, padding):
    x0, y0, x1, y1 = box
    height, width = shape
    return np.s_[max(0, y0 - padding):min(height, y1 + padding),
                 max(0, x0 - padding):min(width, x1 + padding)]


def describe_components(features, values, gray, components):
    height, width = values.shape
    gy, gx = np.gradient(gray)
    edge = np.hypot(gy, gx)
    rows = []
    for (x0, y0, x1, y1), local in components:
        roi = np.s_[y0:y1, x0:x1]
        larger = bounds((x0, y0, x1, y1), values.shape, 10)
        y, x = np.nonzero(local)
        length = max(x1 - x0, y1 - y0)
        coords = np.stack((x, y), axis=1).astype(np.float32)
        coords -= coords.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(coords.T @ coords / len(coords))
        direction = eigenvectors[:, 1]
        normal = np.array([-direction[1], direction[0]])
        tangent = coords @ direction
        cross_track = coords @ normal
        cross_scale = max(1, float(np.ptp(cross_track)))
        parts = [cross_track[(tangent >= start) & (tangent <= end)]
                 for start, end in zip(np.linspace(tangent.min(), tangent.max(), 5)[:-1],
                                       np.linspace(tangent.min(), tangent.max(), 5)[1:])]
        bends = [part.mean() for part in parts if len(part)]
        foreground = gray[roi][local]
        surrounding = gray[larger]
        context_features = features[larger].mean(axis=(0, 1), dtype=np.float32)
        line_features = features[roi][local].mean(axis=0, dtype=np.float32)
        statistics = np.array([np.log1p(len(x)), np.log1p(length), len(x) / length,
                               len(x) / local.size, eigenvalues[0] / max(1, eigenvalues[1]),
                               cross_scale / length, np.std(bends) / length,
                               foreground.mean(), foreground.std(), surrounding.mean(), surrounding.std(),
                               np.quantile(edge[roi][local], 0.75), np.quantile(edge[larger], 0.90),
                               *np.quantile(values[roi][local], [0, 0.25, 0.5, 0.75, 1]),
                               float((values[larger] >= 0.55).mean()),
                               length / max(height, width)], dtype=np.float32)
        # Keep texture along the line and contrast with the surrounding material.
        rows.append(np.concatenate((statistics, line_features, line_features - context_features)))
    return np.stack(rows) if rows else np.empty((0, 20 + 2 * features.shape[-1]), dtype=np.float32)


@torch.inference_mode()
def component_scores(model, mean, std, descriptors):
    device = mean.device
    x = torch.as_tensor(descriptors, device=device)
    return model((x - mean) / std).flatten().sigmoid().cpu().numpy()


def accepted_support(components, scores, threshold, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    confirmed = 0
    for ((x0, y0, x1, y1), component), score in zip(components, scores):
        if score >= threshold:
            mask[y0:y1, x0:x1] |= component
            confirmed += 1
    return cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool), confirmed
