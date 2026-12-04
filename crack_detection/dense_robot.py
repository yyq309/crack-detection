"""Dense RGB crack evidence at a four-pixel stride."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LONG_SIDE = 1536
STRIDE = 4
PROBABILITY = 0.65
MIN_LENGTH_CELLS = 5


class LineHead(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.Linear(channels, 48), nn.ReLU(), nn.Linear(48, 16),
                         nn.ReLU(), nn.Linear(16, 1))


def ridge_channels(gray, grid_size):
    gray = gray.astype(np.float32) / 255
    channels = []
    for radius in (3, 7, 15):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
        darkness = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        brightness = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        channels.extend((darkness, brightness))
    for sigma in (0.8, 1.6, 3.2):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3) * sigma ** 2
        yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3) * sigma ** 2
        xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3) * sigma ** 2
        difference = np.hypot(xx - yy, 2 * xy)
        edge = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
        fine = np.maximum((xx + yy + difference) * 0.5, 0)
        other = np.abs((xx + yy - difference) * 0.5)
        channels.extend((fine, other, edge, (fine - other).clip(min=0)))
    maps = [cv2.resize(channel, grid_size, interpolation=cv2.INTER_AREA) for channel in channels]
    return np.stack(maps, axis=-1)


@torch.inference_mode()
def dense_features(backbone, image, device, mean, std, *, long_side=LONG_SIDE, wide_context=False):
    """Mix fine line contrast and frozen local appearance features."""
    h, w = image.shape[:2]
    ratio = min(1.0, long_side / max(w, h))
    size = tuple(max(16, round(n * ratio / 8) * 8) for n in (w, h))
    rgb = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    x = torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255
    x = (x - x.new_tensor(mean)[None, :, None, None]) / x.new_tensor(std)[None, :, None, None]
    x = x.contiguous(memory_format=torch.channels_last)
    first = backbone.layer1(backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x)))))
    second = backbone.layer2(first)
    # Adjacent cells retain a four-pixel grid, with a larger-context feature per cell.
    levels = [first[:, ::2], second[:, ::2]]
    if wide_context:
        third = backbone.layer3(second)
        fourth = backbone.layer4(third)
        levels.extend((third[:, ::8], fourth[:, ::16]))
    features = torch.cat([levels[0]] + [F.interpolate(level, size=first.shape[-2:], mode="bilinear",
                                                   align_corners=False) for level in levels[1:]], dim=1)
    features = features[0].permute(1, 2, 0).cpu().numpy()
    grid_h, grid_w = features.shape[:2]
    ridge = ridge_channels(gray, (grid_w, grid_h))
    return np.concatenate((features, ridge), axis=-1).astype(np.float16)


@torch.inference_mode()
def score_map(head, features, mean, std, device):
    x = torch.as_tensor(features.reshape(-1, features.shape[-1]), device=device, dtype=torch.float32)
    output = [head((batch - mean) / std).sigmoid().cpu().numpy().reshape(-1)
              for batch in x.split(16384)]
    return np.concatenate(output).reshape(features.shape[:2])


def candidate_components(probabilities, threshold=PROBABILITY, min_length=MIN_LENGTH_CELLS):
    mask = np.ascontiguousarray(probabilities >= threshold, dtype=np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    results = []
    for component in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[component])
        if max(w, h) < min_length or area < min_length:
            continue
        roi = np.s_[y:y + h, x:x + w]
        support = components[roi] == component
        values = probabilities[roi][support]
        # A well-supported short response can outrank a diffuse large one.
        score = float(np.mean(np.sort(values)[-min(8, len(values)):]))
        results.append((score, (x, y, x + w, y + h), component))
    results.sort(key=lambda entry: entry[0], reverse=True)
    return results, components
