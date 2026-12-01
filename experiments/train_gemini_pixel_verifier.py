"""Train an experimental Gemini RGB pixel verifier from reviewed centerlines."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from train_reviewed_gemini import image_masks, load_review, origin_grid
from run_experiment import PHOTO_POSITIVE, classification_metrics


SCALE_LEVELS = (1024, 1536)
TILE = 192
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
THRESHOLD = 0.5
MIN_SPAN = 30


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU(True),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU(True))


class UNet(nn.Module):
    """Match the handoff segmenter weights."""

    def __init__(self):
        super().__init__()
        b = 32
        self.e1, self.e2, self.e3, self.e4 = (block(3, b), block(b, b * 2),
                                               block(b * 2, b * 4), block(b * 4, b * 8))
        self.pool = nn.MaxPool2d(2)
        self.bott = block(b * 8, b * 16)
        self.u4, self.d4 = nn.ConvTranspose2d(b * 16, b * 8, 2, 2), block(b * 16, b * 8)
        self.u3, self.d3 = nn.ConvTranspose2d(b * 8, b * 4, 2, 2), block(b * 8, b * 4)
        self.u2, self.d2 = nn.ConvTranspose2d(b * 4, b * 2, 2, 2), block(b * 4, b * 2)
        self.u1, self.d1 = nn.ConvTranspose2d(b * 2, b, 2, 2), block(b * 2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        z = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(z), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)


def dilate(mask, size):
    return cv2.dilate(mask, np.ones((size, size), np.uint8)) > 0


def tensor_image(image):
    array = np.asarray(image, np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1)))


def scaled(image, width):
    ratio = width / max(image.size)
    return image.resize(tuple(max(TILE, round(n * ratio)) for n in image.size), Image.Resampling.BILINEAR)


def select_cases(rows, rng):
    pools = defaultdict(list)
    for row in rows:
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        photo_banks = defaultdict(list)
        for scale in SCALE_LEVELS:
            view = scaled(image, scale)
            masks = {k: np.asarray(v) for k, v in image_masks(row["strokes"], view.size, image.size).items()}
            red = masks["crack"] > 0
            joint = masks["joint"] > 0
            valid = ~dilate(masks["uncertain"], 9)
            target = dilate(masks["crack"], 3)
            halo = dilate(masks["crack"], 9)
            joint_band = dilate(masks["joint"], 7)
            candidates = defaultdict(list)
            for y in origin_grid(view.height, TILE, 96):
                for x in origin_grid(view.width, TILE, 96):
                    roi = np.s_[y:y + TILE, x:x + TILE]
                    if np.count_nonzero(red[roi]) >= 8:
                        candidates["crack"].append((y, x))
                    elif not halo[roi].any() and np.count_nonzero(joint[roi]) >= 12:
                        candidates["joint"].append((y, x))
                    elif row["label"] == 0 and not joint[roi].any():
                        candidates["clean"].append((y, x))
            for kind, positions in candidates.items():
                for y, x in rng.sample(positions, min(10, len(positions))):
                    roi = np.s_[y:y + TILE, x:x + TILE]
                    # Ignore the uncertain band around red centerlines and weight confirmed joints.
                    weight = np.full((TILE, TILE), 0.4 if row["label"] else 0.75, np.float32)
                    weight[joint_band[roi]] = 3.0
                    weight[halo[roi]] = 0
                    weight[target[roi]] = 7.0
                    weight[~valid[roi]] = 0
                    crop = view.crop((x, y, x + TILE, y + TILE))
                    photo_banks[kind].append((tensor_image(crop),
                        torch.from_numpy(target[roi].astype(np.float32)), torch.from_numpy(weight)))
        for kind, bank in photo_banks.items():
            pools[kind].append(bank)
    if any(not pools[key] for key in ("crack", "joint", "clean")):
        raise ValueError("Need red centerline, confirmed joint, and clean crop examples")
    return pools


def load_replay(root, rng):
    image_paths = sorted(p for p in (root / "img").iterdir() if p.is_file())
    masks = {p.stem: p for p in (root / "mask").iterdir() if p.is_file()}
    pairs = [(image, masks[image.stem]) for image in image_paths if image.stem in masks]
    if not pairs:
        raise ValueError(f"No paired replay images and masks in {root}")
    cases = []
    for image_path, mask_path in rng.sample(pairs, min(len(pairs), 720)):
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize((TILE, TILE), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as source:
            mask = np.asarray(source.convert("L").resize((TILE, TILE), Image.Resampling.NEAREST))
        target = (mask > 0).astype(np.float32)
        cases.append((tensor_image(image), torch.from_numpy(target),
                      torch.from_numpy(np.where(target, 5., 1.).astype(np.float32))))
    return cases


def fit(model, pools, replay, steps, rng, device):
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.000065, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(1, steps + 1):
        cases = []
        for kind, n in (("crack", 4), ("joint", 3), ("clean", 1)):
            cases.extend(rng.choice(bank) for bank in rng.choices(pools[kind], k=n))
        cases.extend(rng.choices(replay, k=4))
        flips = [rng.random() < 0.5 for _ in cases]
        x, y, w = (torch.stack([case[i].flip(-1) if flip else case[i]
                                 for case, flip in zip(cases, flips)]).to(device)
                   for i in range(3))
        x = x * (0.90 + 0.20 * rng.random()) + rng.uniform(-0.12, 0.12)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits = model(x)[:, 0].float()
        weighted = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w
        target = weighted[:8].sum() / w[:8].sum()
        replay_loss = weighted[8:].sum() / w[8:].sum()
        prob = logits[:4].sigmoid()
        support = w[:4] > 0
        intersection = (prob * y[:4] * support).sum()
        dice = 1 - (2 * intersection + 1) / ((prob * support).sum() + y[:4].sum() + 1)
        loss = 0.42 * target + 0.38 * replay_loss + 0.2 * dice
        loss.backward()
        optimizer.step()
        schedule.step()
        if step in (1, steps) or step % 50 == 0:
            print(f"Step {step}/{steps}, Gemini BCE={target.item():.3f}, replay BCE={replay_loss.item():.3f}, "
                  f"centerline Dice loss={dice.item():.3f}", flush=True)


@torch.inference_mode()
def predict_probability(model, image, device):
    width, height = image.size
    positions = [(x, y) for y in origin_grid(height, TILE, 112)
                 for x in origin_grid(width, TILE, 112)]
    total = np.zeros((height, width), np.float32)
    count = np.zeros_like(total)
    ramp = np.maximum(0.12, np.hanning(TILE).astype(np.float32))
    weight = np.outer(ramp, ramp)
    for start in range(0, len(positions), 16):
        batch = positions[start:start + 16]
        x = torch.stack([tensor_image(image.crop((i, j, i + TILE, j + TILE))) for i, j in batch])
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            probabilities = model(x.to(device))[:, 0].float().sigmoid().cpu().numpy()
        for (i, j), prob in zip(batch, probabilities):
            roi = np.s_[j:j + TILE, i:i + TILE]
            total[roi] += prob * weight
            count[roi] += weight
    return total / count


def longest_components(prob, image, strokes, original_size, threshold, min_span):
    _, objects, stats, _ = cv2.connectedComponentsWithStats(
        (prob >= threshold).astype(np.uint8), connectivity=8)
    found = []
    masks = image_masks(strokes, image.size, original_size) if strokes else None
    red = dilate(np.asarray(masks["crack"]), 11) if masks else None
    joint = dilate(np.asarray(masks["joint"]), 11) if masks else None
    for component_id, (x, y, width, height, area) in enumerate(stats[1:], 1):
        span = max(width, height)
        if span < min_span or area < 24 or area > 18 * span:
            continue
        roi = np.s_[y:y + height, x:x + width]
        support = objects[roi] == component_id
        finding = {"span": int(span), "area": int(area),
                   "peak": round(float(prob[roi][support].max()), 4)}
        if masks is not None:
            finding["red_overlap"] = round(float(red[roi][support].mean()), 4)
            finding["joint_overlap"] = round(float(joint[roi][support].mean()), 4)
        found.append(finding)
    return sorted(found, key=lambda component: component["span"], reverse=True)


def evidence_banks(model, rows, device, thresholds):
    results = []
    for row in rows:
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        evidence = {threshold: {} for threshold in thresholds}
        for scale in SCALE_LEVELS:
            view = scaled(image, scale)
            prob = predict_probability(model, view, device)
            for threshold in thresholds:
                evidence[threshold][str(scale)] = longest_components(
                    prob, view, row.get("strokes", []), image.size, threshold, MIN_SPAN)
        results.append({"id": row["id"], "label": row["label"], "bank": evidence})
    return results


def score_evidence(banks, threshold, min_span):
    results = []
    for row in banks:
        evidence = {scale: [hit for hit in hits if hit["span"] >= min_span]
                    for scale, hits in row["bank"][threshold].items()}
        results.append({"id": row["id"], "label": row["label"],
                        "predicted_crack": any(evidence.values()), "components": evidence})
    return {"metrics": classification_metrics([row["label"] for row in results],
                                              [float(row["predicted_crack"]) for row in results]),
            "photos": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "manifest", "photos", "replay", "start", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--old-field", type=Path)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--calibrate", action="store_true", help="Use two reserved development groups to select evidence criteria")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")

    seed = 2335
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_review(args.annotations, args.manifest, args.photos)
    calibration = []
    if args.calibrate:
        calibration = [row for row in rows["train"] if row["group"] in {"09-12", "21-25"}]
        rows["train"] = [row for row in rows["train"] if row["group"] not in {"09-12", "21-25"}]
    pools = select_cases(rows["train"], rng)
    replay = load_replay(args.replay, rng)
    counts = {kind: sum(len(bank) for bank in banks) for kind, banks in pools.items()}
    print(f"Training {len(rows['train'])} photos, {counts} crops and {len(replay)} replay pairs", flush=True)

    original = torch.load(args.start, map_location="cpu", weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(original["state_dict"])
    fit(model, pools, replay, args.steps, rng, device)
    threshold, min_span = THRESHOLD, MIN_SPAN
    calibration_report = None
    if calibration:
        banks = evidence_banks(model, calibration, device, (0.5, 0.65, 0.8))
        choices = [(p, span, score_evidence(banks, p, span))
                   for p in (0.5, 0.65, 0.8) for span in (30, 60, 90)]
        threshold, min_span, calibration_report = min(
            choices, key=lambda choice: (choice[2]["metrics"]["fn"], choice[2]["metrics"]["fp"],
                                         choice[1], choice[0]))
        print("Calibrated criteria", threshold, min_span, calibration_report["metrics"], flush=True)
    metadata = {"seed": seed, "steps": args.steps, "crops": counts, "replay": len(replay),
                "training_photos": len(rows["train"]), "evaluation_photos": len(rows["test"]),
                "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "detection": {"scales": SCALE_LEVELS, "threshold": threshold, "min_span": min_span}}
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({**original, "state_dict": model.cpu().state_dict(), "gemini_pixel_training": metadata},
               args.output / "segmenter_gemini_pixel_experimental.pth")
    model.to(device)
    holdout = score_evidence(evidence_banks(model, rows["test"], device, (threshold,)), threshold, min_span)
    print("Pixel verifier Gemini:", holdout["metrics"], flush=True)
    report = {"training": metadata, "gemini": holdout, "calibration": calibration_report}
    if args.old_field:
        legacy = [{"id": path.name, "file": path, "label": int(path.name in PHOTO_POSITIVE)}
                  for path in sorted(args.old_field.iterdir()) if path.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        if not legacy:
            raise ValueError(f"No photos found in {args.old_field}")
        report["old_field"] = score_evidence(evidence_banks(model, legacy, device, (threshold,)), threshold, min_span)
        print("Pixel verifier legacy:", report["old_field"]["metrics"], flush=True)
    (args.output / "pixel_verifier_evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
