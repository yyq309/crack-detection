"""Fine-tune RGB crack classification with reviewed Gemini 335 centerlines."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crack_detection.core import DETAIL_SCAN_GRID, create_model, scan_patches, scan_photo  # noqa: E402
from run_experiment import build_records, classification_metrics, evaluate_all  # noqa: E402


DEFAULT_GRIDS = ((512, 64), (768, 64), (1024, 64))
DETAIL_GRID = DETAIL_SCAN_GRID


def load_review(path, manifest_path, rgb_root):
    review = json.loads(path.read_text(encoding="utf-8"))["records"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["photos"]
    if set(review) != {str(row["id"]) for row in manifest}:
        raise ValueError("Review image IDs differ from the capture manifest")
    held_out = {"13-20", "26-33"}
    splits = {"train": [], "test": []}
    for entry in manifest:
        record = review[str(entry["id"])]
        if record["done"] is not True or record["label"] not in {"crack", "no_crack"}:
            raise ValueError(f"Expected final binary label for capture {entry['id']}")
        file = rgb_root / entry["path"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"RGB image does not match the original capture: {file}")
        label = int(record["label"] == "crack")
        if label != int(any(s["kind"] == "crack" for s in record["strokes"])):
            raise ValueError(f"Crack strokes disagree with capture label: {entry['id']}")
        row = {**entry, "file": file, "label": label, "strokes": record["strokes"]}
        splits["test" if row["group"] in held_out else "train"].append(row)
    return splits


def image_masks(strokes, size, original_size):
    masks = {key: Image.new("L", size) for key in ("crack", "joint", "uncertain")}
    draw = {key: ImageDraw.Draw(image) for key, image in masks.items()}
    sx, sy = size[0] / original_size[0], size[1] / original_size[1]
    for stroke in strokes:
        points = [(round(x * sx), round(y * sy)) for x, y in stroke["points"]]
        if len(points) >= 2:
            draw[stroke["kind"]].line(points, fill=255, width=1)
    return masks


def origin_grid(length, patch, stride):
    return sorted(set(range(0, length - patch + 1, stride)) | {length - patch})


def window_lists(photo, strokes, label, transform, patch, grids):
    """Make positive, annotated joint, and other clean window pools."""
    for scale, stride in grids:
        ratio = min(1.0, scale / max(photo.size))
        size = tuple(round(value * ratio) for value in photo.size)
        resized = photo.resize(size)
        masks = image_masks(strokes, size, photo.size)
        values = {k: np.asarray(v) for k, v in masks.items()}
        lists = ([], [], [])
        for x in origin_grid(size[0], patch, stride):
            for y in origin_grid(size[1], patch, stride):
                roi = np.s_[y:y + patch, x:x + patch]
                guard = np.s_[max(0, y - 11):y + patch + 11, max(0, x - 11):x + patch + 11]
                crack = np.count_nonzero(values["crack"][roi])
                joint = np.count_nonzero(values["joint"][roi])
                if np.any(values["uncertain"][guard]):
                    continue
                if crack >= (8 if scale == DETAIL_GRID[0] else 14):
                    bucket = 0
                elif np.any(values["crack"][guard]):
                    continue
                elif joint >= 15:
                    bucket = 1
                elif label == 0:
                    bucket = 2
                else:
                    continue
                lists[bucket].append(transform(resized.crop((x, y, x + patch, y + patch))))
        yield scale, lists


def crack_margin(model, x):
    logits = model(x).float()
    return logits[:, 0] - logits[:, 1]


def make_crops(model, train, transform, patch, device, rng, grids):
    pools = ([], [], [])
    with torch.no_grad():
        for row in train:
            selected = ([], [], [])
            with Image.open(row["file"]) as source:
                photo = source.convert("RGB")
            for scale, lists in window_lists(photo, row["strokes"], row["label"], transform, patch, grids):
                positives, joints, clean = lists
                detail = scale == DETAIL_GRID[0]
                selected[0].extend(rng.sample(positives, min(12 if detail else 5, len(positives))))
                for candidates, output, cap in ((joints, selected[1], 16 if detail else 7),
                                                 (clean, selected[2], 8 if detail else 4)):
                    if not candidates:
                        continue
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        scores = torch.cat([crack_margin(model, torch.stack(candidates[start:start + 64]).to(device))
                                            for start in range(0, len(candidates), 64)])
                    hard = scores.topk(min(len(candidates), (cap + 1) // 2)).indices.tolist()
                    other = [i for i in range(len(candidates)) if i not in hard]
                    keep = hard + rng.sample(other, min(cap - len(hard), len(other)))
                    output.extend(candidates[i] for i in keep)
            for pool, crops in zip(pools, selected):
                if crops:
                    pool.append(torch.stack(crops).to(device))
    if any(not pool for pool in pools):
        raise ValueError("Missing annotated crack, joint, or clean crop pool")
    return pools


def balanced_sample(pools, size, rng):
    return torch.stack([bank[rng.randrange(len(bank))] for bank in rng.choices(pools, k=size)])


def augment(batch):
    n = len(batch)
    device = batch.device
    flip = torch.rand(n, 1, 1, 1, device=device) < 0.5
    batch = torch.where(flip, batch.flip(-1), batch)
    gain = torch.rand(n, 1, 1, 1, device=device) * 0.22 + 0.89
    bias = torch.rand(n, 1, 1, 1, device=device) * 0.30 - 0.15
    return batch * gain + bias


def train_model(model, pools, replay, transform, device, rng, steps):
    replay_x, replay_y = [], []
    for record in replay:
        with Image.open(record.path) as source:
            replay_x.append(transform(source.convert("RGB")))
        replay_y.append(record.label)
    replay_x = torch.stack(replay_x).to(device)
    replay_y = torch.tensor(replay_y, device=device, dtype=torch.float32)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    model.fc[0].train()
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 0.000065},
        {"params": model.fc.parameters(), "lr": 0.0002},
    ], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(1, steps + 1):
        sample = torch.cat([balanced_sample(pool, size, rng) for pool, size in zip(pools, (18, 18, 8))])
        replay_indices = torch.randint(len(replay_x), (44,), device=device)
        x = augment(torch.cat((sample, replay_x[replay_indices])))
        y = torch.cat((replay_y.new_ones(18), replay_y.new_zeros(26), replay_y[replay_indices]))
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits = crack_margin(model, x)
            target_loss = F.binary_cross_entropy_with_logits(logits[:44], y[:44])
            replay_loss = F.binary_cross_entropy_with_logits(logits[44:], y[44:])
            loss = 0.55 * target_loss + 0.45 * replay_loss
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"step {step}/{steps} target={target_loss.item():.3f} replay={replay_loss.item():.3f}", flush=True)
    model.eval()


@torch.no_grad()
def detail_result(model, image, strokes, config, device):
    scale, stride = DETAIL_GRID
    patch = config["patch_size"]
    _, patches = next(scan_patches(image, scales=(scale,), stride=stride, **config))
    probabilities = []
    for start in range(0, len(patches), 64):
        batch = torch.stack(patches[start:start + 64]).to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(batch)
        probabilities.extend(torch.softmax(logits.float(), dim=1)[:, 0].cpu().tolist())
    ratio = min(1.0, scale / max(image.size))
    width, height = size = tuple(round(value * ratio) for value in image.size)
    masks = image_masks(strokes, size, image.size)
    crack, joint = np.asarray(masks["crack"]), np.asarray(masks["joint"])
    boxes = [(x, y) for y in origin_grid(height, patch, stride) for x in origin_grid(width, patch, stride)]
    hit_boxes = [(x, y) for (x, y), probability in zip(boxes, probabilities, strict=True) if probability >= 0.6]
    return {"windows": len(patches), "hits": len(hit_boxes), "peak": round(max(probabilities), 5),
            "crack_overlap_hits": sum(bool(crack[y:y + patch, x:x + patch].any()) for x, y in hit_boxes),
            "joint_overlap_hits": sum(bool(joint[y:y + patch, x:x + patch].any()) for x, y in hit_boxes)}


def evaluate_target(model, rows, config, device, extra_detail=False):
    results = []
    for row in rows:
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        output = scan_photo(model, image, device, **config)
        if extra_detail:
            output["standard_predicted_crack"] = output["predicted_crack"]
            output["detail"] = detail_result(model, image, row["strokes"], config, device)
            output["predicted_crack"] |= output["detail"]["hits"] >= 2
        results.append({"id": row["id"], "label": row["label"], "group": row["group"], **output})
    score = classification_metrics([r["label"] for r in results],
                                   [float(r["predicted_crack"]) for r in results])
    return {"metrics": score, "photos": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "manifest", "photos", "data", "start", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--detail", action="store_true", help="Train and evaluate the 1536-pixel scan grid")
    parser.add_argument("--compare-reviewed", type=Path, help="Evaluate previous reviewed checkpoint on both grids")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    seed = 1335
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = load_review(args.annotations, args.manifest, args.photos)
    records, _, _, regression = build_records(args.data)
    replay = []
    for source, n in {"base_crack": 500, "base_nocrack": 500, "brick_crack": 80, "brick_nocrack": 80,
                      "stone_crack": 20, "stone_nocrack": 14, "chambord": 120, "dam_crack": 80}.items():
        matching = [r for r in records if r.source == source]
        replay.extend(rng.sample(matching, min(len(matching), n)))

    checkpoint = torch.load(args.start, map_location="cpu", weights_only=True)
    model = create_model(checkpoint).to(device).eval().requires_grad_(False)
    config = dict(mean=checkpoint["mean"], std=checkpoint["std"], patch_size=checkpoint["img_size"])
    transform = transforms.Compose([
        transforms.Resize((checkpoint["img_size"],) * 2),
        transforms.ToTensor(), transforms.Normalize(config["mean"], config["std"]),
    ])
    counts = {name: dict(Counter(r["label"] for r in rows)) for name, rows in sets.items()}
    print("Split counts", counts, flush=True)
    grids = (*DEFAULT_GRIDS, DETAIL_GRID) if args.detail else DEFAULT_GRIDS
    pools = make_crops(model, sets["train"], transform, checkpoint["img_size"], device, rng, grids)
    crop_counts = dict(zip(("crack", "joint", "clean"), (sum(len(bank) for bank in pool) for pool in pools)))
    print("Crop counts", crop_counts, "replay", len(replay), "device", device, flush=True)
    train_model(model, pools, replay, transform, device, rng, args.steps)

    args.output.mkdir(parents=True, exist_ok=True)
    history = {"seed": seed, "steps": args.steps, "split_counts": counts, "crop_counts": crop_counts,
               "training_grids": grids,
               "replay_patches": len(replay),
               "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    torch.save({**checkpoint, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "gemini_reviewed_training": history}, args.output / "classifier_gemini335_reviewed_experimental.pth")
    target = evaluate_target(model, sets["test"], config, device)
    print("Gemini holdout", target["metrics"], flush=True)
    baseline = evaluate_target(create_model(checkpoint).to(device).eval(), sets["test"], config, device)
    result = {"training": history, "gemini": target, "gemini_baseline": baseline,
              "regression": evaluate_all(model, args.data, device, 64, regression)}
    if args.detail:
        result["gemini_detail"] = evaluate_target(model, sets["test"], config, device, extra_detail=True)
        print("Gemini with detail scan", result["gemini_detail"]["metrics"], flush=True)
    if args.compare_reviewed:
        previous = torch.load(args.compare_reviewed, map_location="cpu", weights_only=True)
        result["previous_reviewed_detail"] = evaluate_target(
            create_model(previous).to(device).eval(), sets["test"], config, device, extra_detail=True)
    (args.output / "reviewed_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
