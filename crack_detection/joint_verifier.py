"""Use a learned RGB verifier to constrain crack detection and measurement."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

from .component_verifier import (accepted_support, component_head, component_scores,
                                 components_from_map, describe_components)
from .dense_robot import LineHead, candidate_components, dense_features, score_map
from .ground import resize_ground


def verified_region(values, threshold, min_length):
    components, labels = candidate_components(values, threshold, min_length)
    keep = np.zeros(labels.max() + 1, dtype=bool)
    for _, _, index in components:
        keep[index] = True
    region = keep[labels]
    support = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return support, len(components)


class JointVerifier:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.metadata = checkpoint["metadata"]
        if self.metadata.get("format") not in {"robot_joint_verifier_v1", "robot_joint_verifier_v2"}:
            raise ValueError("Expected a robot joint verifier checkpoint")
        self.device = device
        self.normalization = checkpoint["rgb_normalization"]
        self.backbone = resnet18(weights=None)
        expected = set(self.backbone.state_dict()) - {"fc.weight", "fc.bias"}
        backbone = checkpoint.get("backbone")
        if backbone is None:
            base_path = Path(checkpoint_path).with_name("classifier_original.pth")
            if not base_path.is_file():
                raise FileNotFoundError(f"The verifier requires the accompanying checkpoint {base_path}")
            with base_path.open("rb") as stream:
                checksum = sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
                if checksum.hexdigest() != self.metadata.get("backbone_sha256"):
                    raise ValueError(f"Unexpected checksum for the verifier backbone {base_path}")
                stream.seek(0)
                original = torch.load(stream, map_location="cpu", weights_only=True)["state_dict"]
            backbone = {key: value for key, value in original.items() if not key.startswith("fc.")}
        if set(backbone) != expected:
            raise ValueError("The verifier is missing required feature weights")
        self.backbone.load_state_dict(backbone, strict=False)
        self.backbone.to(device=device, memory_format=torch.channels_last).eval()
        self.mean = checkpoint["feature_mean"].to(device)
        self.std = checkpoint["feature_std"].to(device)
        self.head = LineHead(len(self.mean)).to(device).eval()
        self.head.load_state_dict(checkpoint["head"])
        self.component_head = None
        if self.metadata["format"] == "robot_joint_verifier_v2":
            self.descriptor_indices = self.metadata.get("descriptor_indices")
            self.component_mean = checkpoint["component_mean"].to(device)
            self.component_std = checkpoint["component_std"].to(device)
            self.component_head = component_head(len(self.component_mean)).to(device).eval()
            self.component_head.load_state_dict(checkpoint["component_head"])

    def maps(self, image: np.ndarray, ground: np.ndarray | None):
        features = dense_features(self.backbone, image, self.device, **self.normalization,
                                  long_side=self.metadata["long_side"],
                                  wide_context=self.metadata["wide_context"])
        values = score_map(self.head, features, self.mean, self.std, self.device)
        if ground is not None:
            values = np.where(resize_ground(ground, values.shape), values, 0)
        return features, values

    def predict(self, image: np.ndarray, ground: np.ndarray | None):
        features, values = self.maps(image, ground)
        if self.component_head is None:
            support, count = verified_region(values, self.metadata["threshold"], self.metadata["min_length"])
        else:
            components = components_from_map(values, self.metadata["threshold"], self.metadata["min_length"])
            gray = grid_gray(image, values.shape)
            descriptors = describe_components(features, values, gray, components)
            if self.descriptor_indices is not None:
                descriptors = descriptors[:, self.descriptor_indices]
            scores = component_scores(self.component_head, self.component_mean, self.component_std, descriptors)
            support, count = accepted_support(components, scores, self.metadata["component_threshold"], values.shape)
        return support, {"predicted_crack": count > 0, "component_count": count,
                         "peak": round(float(values.max()), 5), "method": "robot_joint_verifier"}


def grid_gray(image, shape):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255
