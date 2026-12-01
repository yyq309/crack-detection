"""Adapt a frozen crack classifier backbone using scene-grouped RGB photos."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crack_detection.core import create_model, scan_patches, scan_photo  # noqa: E402
from run_experiment import build_records, classification_metrics, evaluate_all  # noqa: E402


def load_manifest(path: Path, data: Path) -> tuple[list[dict], list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    groups, ids = {}, set()
    train, test = [], []
    for row in manifest["photos"]:
        capture = row["id"]
        if capture in ids:
            raise ValueError(f"Duplicate image ID: {capture}")
        ids.add(capture)
        if row["split"] == "excluded":
            continue
        if row["split"] not in {"train", "test"} or row["label"] not in {0, 1}:
            raise ValueError(f"Invalid split or label for {capture}")
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError(f"Scene appears in both splits: {row['group']}")
        image_path = data / row["path"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"RGB content differs from manifest: {image_path}")
        (train if row["split"] == "train" else test).append({**row, "file": image_path})
    if any({row["label"] for row in split} != {0, 1} for split in (train, test)):
        raise ValueError("Both splits require positive and negative examples")
    return train, test


@torch.inference_mode()
def extract(backbone, patches, device):
    vectors = []
    for offset in range(0, len(patches), 64):
        batch = torch.stack(patches[offset:offset + 64]).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            vectors.append(backbone(batch).float())
    # Clone outside inference mode before the training head saves these inputs.
    return torch.cat(vectors)


def embed(backbone, patches, device):
    return extract(backbone, patches, device).clone()


def image_transform(config):
    return transforms.Compose([
        transforms.Resize((config["patch_size"],) * 2),
        transforms.ToTensor(),
        transforms.Normalize(config["mean"], config["std"]),
    ])


def training_features(backbone, train, replay, config, device):
    transform = image_transform(config)
    bags, anchor_features = [], []
    for row in train:
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        bags.append(([embed(backbone, patches, device) for _, patches in scan_patches(image, **config)],
                     row["label"]))
        for x, y in row.get("crack_points", []):
            for size in (420, 560):
                left = max(0, min(image.width - size, x - size // 2))
                top = max(0, min(image.height - size, y - size // 2))
                crop = image.crop((left, top, left + size, top + size))
                anchor_features.extend(embed(backbone, [transform(crop), transform(ImageOps.mirror(crop))], device))
    replay_features, replay_labels = [], []
    for start in range(0, len(replay), 64):
        patches = []
        for record in replay[start:start + 64]:
            with Image.open(record.path) as source:
                patches.append(transform(source.convert("RGB")))
            replay_labels.append(record.label)
        replay_features.append(embed(backbone, patches, device))
    if not anchor_features:
        raise ValueError("At least one visually localized training crack is required")
    return bags, torch.stack(anchor_features), torch.cat(replay_features), torch.tensor(
        replay_labels, dtype=torch.float32, device=device)


def margin(head, features):
    logits = head(features)
    return logits[:, 0] - logits[:, 1]


def train_head(head, bags, anchors, replay, replay_y, steps, seed):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    train_pos = [features for features, label in bags if label == 1]
    train_neg = [features for features, label in bags if label == 0]
    # Max across scales of each scale's second-ranked window matches the fixed scan rule.
    threshold_logit = math.log(0.6 / 0.4)
    for step in range(1, steps + 1):
        pos = rng.sample(train_pos, min(6, len(train_pos)))
        neg = rng.sample(train_neg, min(6, len(train_neg)))
        batch = pos + neg
        bag_scores = torch.stack([
            torch.stack([margin(head, scale).topk(2).values[1] for scale in features]).max()
            for features in batch
        ])
        labels = bag_scores.new_tensor([1.0] * len(pos) + [0.0] * len(neg))
        bag_loss = F.binary_cross_entropy_with_logits(bag_scores - threshold_logit, labels)
        replay_ix = torch.randint(len(replay), (128,), device=replay.device)
        replay_loss = F.binary_cross_entropy_with_logits(margin(head, replay[replay_ix]), replay_y[replay_ix])
        anchor_logits = margin(head, anchors)
        anchor_loss = F.softplus(-anchor_logits).mean()
        loss = 0.5 * bag_loss + 0.35 * replay_loss + 0.15 * anchor_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in {1, steps}:
            print(f"step {step}/{steps} bag={bag_loss.item():.3f} replay={replay_loss.item():.3f}", flush=True)


def evaluate_target(model, rows, config, device):
    predictions = []
    for row in rows:
        with Image.open(row["file"]) as source:
            decision = scan_photo(model, source.convert("RGB"), device, **config)
        predictions.append({key: row[key] for key in ("id", "group", "label", "label_status")} | decision)
    metrics = classification_metrics([p["label"] for p in predictions],
                                     [float(p["predicted_crack"]) for p in predictions])
    return {"metrics": metrics, "photos": predictions}



def train_localized(model, rows, replay, config, device, steps, seed):
    """Train the last residual block on localized cracks and hard joint negatives."""
    rng = random.Random(seed)
    transform = image_transform(config)
    positive, negative = [], []
    with torch.no_grad():
        for row in rows:
            with Image.open(row["file"]) as source:
                image = source.convert("RGB")
            if row["label"] == 0:
                for _, patches in scan_patches(image, **config):
                    batch = torch.stack(patches)
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        scores = margin(model, batch.to(device))
                    count = min(6, len(patches))
                    selected = scores.topk(count).indices.tolist()
                    selected += rng.sample(range(len(patches)), count)
                    negative.extend(batch[sorted(set(selected))].unbind())
            for x, y in row.get("crack_points", []):
                for size in (300, 420, 560):
                    for offset in (-size // 6, 0, size // 6):
                        left = max(0, min(image.width - size, x - size // 2 + offset))
                        top = max(0, min(image.height - size, y - size // 2 - offset))
                        positive.append(transform(image.crop((left, top, left + size, top + size))))
    if not positive or not negative:
        raise ValueError("Localized positives and joint negatives are both required")
    replay_x, replay_y = [], []
    for record in replay:
        with Image.open(record.path) as source:
            replay_x.append(transform(source.convert("RGB")))
        replay_y.append(record.label)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 0.0001},
        {"params": model.fc.parameters(), "lr": 0.0003},
    ], weight_decay=0.01)
    # Keep running batch-normalization statistics from the source checkpoint.
    model.eval()
    pos = torch.stack(positive).to(device)
    neg = torch.stack(negative).to(device)
    old = torch.stack(replay_x).to(device)
    old_y = torch.tensor(replay_y, dtype=torch.float32, device=device)
    print(f"Training with {len(pos)} localized crack crops and {len(neg)} negative crops", flush=True)
    for step in range(1, steps + 1):
        old_indices = torch.randint(len(old), (32,), device=device)
        batch = torch.cat((pos[torch.randint(len(pos), (16,), device=device)],
                           neg[torch.randint(len(neg), (24,), device=device)], old[old_indices]))
        labels = torch.cat((old_y.new_ones(16), old_y.new_zeros(24), old_y[old_indices]))
        if rng.random() < 0.5:
            batch[:40] = batch[:40].flip(-1)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits = margin(model, batch).float()
            target_loss = F.binary_cross_entropy_with_logits(logits[:40], labels[:40])
            replay_loss = F.binary_cross_entropy_with_logits(logits[40:], labels[40:])
            loss = 0.6 * target_loss + 0.4 * replay_loss
        loss.backward()
        optimizer.step()
        if step in {1, steps}:
            print(f"step {step}/{steps} target={target_loss.item():.3f} replay={replay_loss.item():.3f}",
                  flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Existing training and regression data")
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--method", choices=("photo", "localized"), default="photo")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    seed = 335
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, test = load_manifest(args.manifest, args.photos)
    records, _, _, regression_tests = build_records(args.data)
    rng = random.Random(seed)
    replay = []
    for source, limit in {"base_crack": 320, "base_nocrack": 320, "stone_crack": 20,
                          "stone_nocrack": 14, "chambord": 120, "dam_crack": 80}.items():
        matching = [record for record in records if record.source == source]
        replay.extend(rng.sample(matching, min(len(matching), limit)))
    if {record.label for record in replay} != {0, 1}:
        raise ValueError("Missing prior training data for replay")
    checkpoint = torch.load(args.start, map_location="cpu", weights_only=False)
    original = create_model(checkpoint).to(device).eval().requires_grad_(False)
    model = copy.deepcopy(original)
    config = dict(mean=checkpoint["mean"], std=checkpoint["std"], patch_size=checkpoint["img_size"])
    if args.method == "photo":
        dropout, head = model.fc
        model.fc = nn.Identity()
        print(f"Extracting features for {len(train)} training photos and {len(replay)} replay patches on {device}",
              flush=True)
        features = training_features(model, train, replay, config, device)
        train_head(head.requires_grad_(True), *features, steps=args.steps, seed=seed)
        model.fc = nn.Sequential(dropout, head)
    else:
        train_localized(model, train, replay, config, device, args.steps, seed)
    args.output.mkdir(parents=True, exist_ok=True)
    candidate = {**checkpoint, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                 "gemini_training": {"seed": seed, "steps": args.steps, "method": args.method,
                                     "train_photos": len(train),
                                     "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}}
    # Save the fixed-step candidate before accessing the test set.
    torch.save(candidate, args.output / "classifier_gemini335_experimental.pth")
    results = {"train_photos": len(train), "replay_patches": len(replay), "device": str(device)}
    for name, classifier in (("start", original), ("adapted", model)):
        results[name] = evaluate_target(classifier, test, config, device)
        print(name, results[name]["metrics"], flush=True)
    results["adapted_regression"] = evaluate_all(model, args.data, device, 64, regression_tests)
    (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
