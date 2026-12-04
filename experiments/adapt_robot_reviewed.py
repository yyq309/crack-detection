"""Test annotation-guided classifier-head adaptation on the Dec 3 robot capture."""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crack_detection.core import DETAIL_SCAN_GRID, create_model, scan_patches  # noqa: E402
from run_experiment import PHOTO_POSITIVE, classification_metrics  # noqa: E402
from train_reviewed_gemini import image_masks, origin_grid  # noqa: E402


PROBABILITY = 0.6
MARGIN = math.log(PROBABILITY / (1 - PROBABILITY))


def group_of(number):
    # Keep the early paving run and revisits to its access cover together.
    if number <= 98 or number in {119, 120}:
        return "outdoor_early_revisited"
    if number < 151:
        return "outdoor_late"
    return "entrance_and_indoor"


def load_labels(path, image_root):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    catalog = {str(photo["id"]): photo for photo in data["photos"]}
    if len(catalog) != len(data["photos"]) or data["coordinate_space"] != "original_rgb_pixels":
        raise ValueError("Invalid photo list or coordinate convention")
    rows = []
    for key, record in sorted(data["records"].items(), key=lambda item: int(item[0])):
        if not record["done"] or record["label"] == "uncertain":
            continue
        if record["label"] not in {"crack", "no_crack"}:
            raise ValueError(f"Invalid label on {key}")
        photo = catalog[key]
        file = (image_root / photo["file"]).resolve()
        if not file.is_relative_to(image_root.resolve()) or not file.is_file():
            raise ValueError(f"Invalid photo path for {key}")
        is_crack = int(record["label"] == "crack")
        if is_crack != any(stroke["kind"] == "crack" for stroke in record["strokes"]):
            raise ValueError(f"Crack label and strokes disagree on {key}")
        rows.append({**photo, "file": file, "group": group_of(photo["id"]),
                     "label": is_crack, "strokes": record["strokes"]})
    return rows


@torch.no_grad()
def features_for_patches(backbone, patches, device):
    return torch.cat([
        backbone(torch.stack(patches[start:start + 96]).to(device=device, memory_format=torch.channels_last)).float()
        for start in range(0, len(patches), 96)
    ])


def features_for_image(backbone, image, config, device, strokes=(), label=None, detail=False):
    patch = config["patch_size"]
    scales = []
    grids = [scan_patches(image, **config)]
    if detail and max(image.size) > 1024:
        detail_scale, detail_stride = DETAIL_SCAN_GRID
        grids.append(scan_patches(image, scales=(detail_scale,), stride=detail_stride, **config))
    for scale, patches in (grid for scans in grids for grid in scans):
        features = features_for_patches(backbone, patches, device)
        evidence = {"features": features, "scale": scale}
        if label is not None:
            ratio = min(1.0, scale / max(image.size))
            width, height = size = tuple(round(n * ratio) for n in image.size)
            masks = image_masks(strokes, size, image.size)
            crack, joint = (np.asarray(masks[k]) for k in ("crack", "joint"))
            stride = DETAIL_SCAN_GRID[1] if scale == DETAIL_SCAN_GRID[0] else 64
            regions = [(x, y) for y in origin_grid(height, patch, stride)
                       for x in origin_grid(width, patch, stride)]
            crack_support, joint_support = [], []
            for x, y in regions:
                region = np.s_[y:y + patch, x:x + patch]
                guard = np.s_[max(0, y - 12):y + patch + 12, max(0, x - 12):x + patch + 12]
                crack_support.append(np.count_nonzero(crack[region]) >= 6)
                joint_support.append(np.count_nonzero(joint[region]) >= 15 and not crack[guard].any())
            if len(regions) != len(features):
                raise ValueError("Features and annotation regions differ")
            evidence["crack"] = torch.tensor(crack_support, device=device)
            evidence["joint"] = torch.tensor(joint_support, device=device)
        scales.append(evidence)
    return scales


def reviewed_replay(backbone, annotations, photos, config, device, rng):
    """Extract annotated RGB windows from the earlier Gemini capture."""
    data = json.loads(annotations.read_text(encoding="utf-8-sig"))["records"]
    crops, labels = [], []
    # Keep the November scene groups previously used for comparison out of this replay.
    for folder in ("有裂缝", "无裂缝"):
        for file in sorted((photos / folder).glob("*_Color.png")):
            number = int(file.stem.split("_")[0])
            if 13 <= number <= 20 or 26 <= number <= 33:
                continue
            row = data[str(number)]
            if not row["done"] or row["label"] not in {"crack", "no_crack"}:
                continue
            with Image.open(file) as src:
                image = src.convert("RGB")
            patch = config["patch_size"]
            for scale, stride in ((1024, 64), DETAIL_SCAN_GRID):
                size = tuple(round(n * min(1, scale / max(image.size))) for n in image.size)
                masks = image_masks(row["strokes"], size, image.size)
                red, joint = (np.asarray(masks[key]) for key in ("crack", "joint"))
                chosen = {0: [], 1: []}
                for index, (x, y) in enumerate((x, y) for y in origin_grid(size[1], patch, stride)
                                              for x in origin_grid(size[0], patch, stride)):
                    region = np.s_[y:y + patch, x:x + patch]
                    guard = np.s_[max(0, y - 12):y + patch + 12, max(0, x - 12):x + patch + 12]
                    if np.count_nonzero(red[region]) >= 8:
                        chosen[1].append(index)
                    elif not red[guard].any() and np.count_nonzero(joint[region]) >= 15:
                        chosen[0].append(index)
                _, patches = next(scan_patches(image, scales=(scale,), stride=stride, **config))
                for label, indices in chosen.items():
                    selected = rng.sample(indices, min(5, len(indices)))
                    crops.extend(patches[index] for index in selected)
                    labels.extend([label] * len(selected))
    if set(labels) != {0, 1}:
        raise ValueError("Reviewed replay needs crack and joint crops")
    return features_for_patches(backbone, crops, device), torch.tensor(labels, device=device, dtype=torch.float32)


def margin(head, features):
    logits = head(features)
    return logits[:, 0] - logits[:, 1]


def photo_margin(head, scales, positives=False):
    logits = []
    for scale in scales:
        features = scale["features"][scale["crack"]] if positives else scale["features"]
        if len(features):
            scores = margin(head, features)
            k = min(2, len(scores))
            logits.append(scores.topk(k).values[-1])
    if not logits:
        raise ValueError("No windows overlap the confirmed crack")
    return torch.stack(logits).max()


def sample_group(rows, per_group, rng):
    groups = sorted({row["group"] for row in rows})
    result = []
    for group in groups:
        options = [row for row in rows if row["group"] == group]
        result.extend(rng.sample(options, min(per_group, len(options))))
    return result


def fit(start_head, rows, replay_x, replay_y, steps, seed, reviewed=None):
    rng = random.Random(seed)
    generator = torch.Generator(device=replay_x.device).manual_seed(seed)
    head = copy.deepcopy(start_head).requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0015, weight_decay=0.01)
    positives = [r for r in rows if r["label"]]
    negatives = [r for r in rows if not r["label"]]
    if not positives or not negatives:
        raise ValueError("Training fold needs both classes")
    with torch.no_grad():
        replay_start = margin(start_head, replay_x)
    for _ in range(steps):
        pos = sample_group(positives, 2, rng)
        neg = sample_group(negatives, 4, rng)
        pos_logits = torch.stack([photo_margin(head, r["scales"], positives=True) for r in pos])
        neg_logits = torch.stack([photo_margin(head, r["scales"]) for r in neg])
        pos_loss = F.softplus(MARGIN + 0.6 - pos_logits).mean()
        neg_loss = F.softplus(neg_logits - MARGIN + 0.35).mean()
        joints = [scale["features"][scale["joint"]]
                  for row in pos + neg for scale in row["scales"] if scale["joint"].any()]
        joint_loss = (F.softplus(margin(head, torch.cat(joints)).topk(min(32, sum(map(len, joints)))).values).mean()
                      if joints else pos_loss.new_zeros(()))
        indices = torch.randint(len(replay_x), (96,), generator=generator, device=replay_x.device)
        base = margin(head, replay_x[indices])
        replay_loss = F.binary_cross_entropy_with_logits(base, replay_y[indices])
        stability = F.smooth_l1_loss(base, replay_start[indices])
        loss = 0.27 * pos_loss + 0.29 * neg_loss + 0.12 * joint_loss + 0.24 * replay_loss + 0.08 * stability
        if reviewed is not None:
            review_x, review_y = reviewed
            review_indices = torch.randint(len(review_x), (64,), generator=generator, device=replay_x.device)
            review_loss = F.binary_cross_entropy_with_logits(margin(head, review_x[review_indices]),
                                                             review_y[review_indices])
            loss = 0.75 * loss + 0.25 * review_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return head.eval()


def blend_head(original, adapted, fraction):
    with torch.no_grad():
        head = copy.deepcopy(original)
        head.weight.lerp_(adapted.weight, fraction)
        head.bias.lerp_(adapted.bias, fraction)
    return head


@torch.no_grad()
def photo_decision(head, scales):
    best = None
    for scale in scales:
        scores = margin(head, scale["features"]).sigmoid()
        hits = scores >= PROBABILITY
        info = {"hits": int(hits.sum()), "peak": round(float(scores.max()), 5),
                "scale": scale["scale"], "predicted_crack": int(hits.sum()) >= 2}
        if "crack" in scale:
            info["crack_overlap_hits"] = int((hits & scale["crack"]).sum())
            info["joint_only_hits"] = int((hits & scale["joint"]).sum())
        if best is None or (info["hits"], info["peak"]) > (best["hits"], best["peak"]):
            best = info
    return best


def score(rows):
    return classification_metrics([r["label"] for r in rows],
                                  [float(r["predicted_crack"]) for r in rows])


def utf8_json(path, report):
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("annotations", "photos", "start", "replay", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--check-legacy", action="store_true")
    parser.add_argument("--review-replay", nargs=2, type=Path, metavar=("ANNOTATIONS", "PHOTOS"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--blend", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.blend <= 1 or args.steps < 1:
        parser.error("Expected --blend in (0, 1] and positive --steps")
    seed = 1203
    torch.set_num_threads(args.threads)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_file = torch.load(args.start, map_location="cpu", weights_only=True)
    model = create_model(model_file).to(device=device, memory_format=torch.channels_last).eval()
    original_head = model.fc[-1].requires_grad_(False)
    model.fc = nn.Identity()
    config = dict(mean=model_file["mean"], std=model_file["std"], patch_size=model_file["img_size"])
    labels = load_labels(args.annotations, args.photos)
    args.output.mkdir(parents=True, exist_ok=True)
    original_results = []
    for index, row in enumerate(labels, 1):
        with Image.open(row["file"]) as src:
            if src.size != (row["width"], row["height"]):
                raise ValueError(f"Image dimensions mismatch: {row['id']}")
            row["scales"] = features_for_image(model, src.convert("RGB"), config, device,
                                               row["strokes"], row["label"], detail=args.detail)
        original_results.append({k: row[k] for k in ("id", "label", "group")} |
                                photo_decision(original_head, row["scales"][:3]))
        if index == 1 or index % 10 == 0 or index == len(labels):
            print(f"Extracted {index}/{len(labels)} annotated frames.", flush=True)
    report = {"scope": "same-session, scene-held-out exploratory evaluation", "device": str(device),
              "baseline": {"metrics": score(original_results), "frames": original_results}}
    if args.detail:
        baseline_detail = [{k: row[k] for k in ("id", "label", "group")} |
                           photo_decision(original_head, row["scales"]) for row in labels]
        report["baseline_detail"] = {"metrics": score(baseline_detail), "frames": baseline_detail}
    utf8_json(args.output / "reviewed_robot_evaluation.json", report)
    print("Reviewed baseline", report["baseline"]["metrics"], flush=True)
    transform = transforms.Compose([transforms.Resize((config["patch_size"],) * 2), transforms.ToTensor(),
                                    transforms.Normalize(config["mean"], config["std"])])
    with zipfile.ZipFile(args.replay) as bundle:
        samples, sample_labels = [], []
        for prefix, label, count in (("base/train/crack/", 1, 250), ("base/train/nocrack/", 0, 250),
                                     ("chambord/train/", 0, 100)):
            files = [name for name in sorted(bundle.namelist()) if name.startswith(prefix)
                     and name.lower().endswith((".jpg", ".png"))]
            if prefix == "chambord/train/":
                files = [name for name in files if int(Path(name).stem) % 10 != 0]
            for name in rng.sample(files, min(count, len(files))):
                with Image.open(io.BytesIO(bundle.read(name))) as src:
                    samples.append(transform(src.convert("RGB")))
                sample_labels.append(label)
        replay_x = features_for_patches(model, samples, device)
        replay_y = torch.tensor(sample_labels, device=device, dtype=torch.float32)
        reviewed = (reviewed_replay(model, *args.review_replay, config, device, rng)
                    if args.review_replay else None)
        if reviewed is not None:
            print("Reviewed replay crops:", len(reviewed[1]), flush=True)
        groups = sorted({row["group"] for row in labels})
        all_predictions, standard_predictions, folds = [], [], []
        for group in groups:
            train = [row for row in labels if row["group"] != group]
            test = [row for row in labels if row["group"] == group]
            head = blend_head(original_head, fit(original_head, train, replay_x, replay_y, args.steps,
                                                 seed, reviewed), args.blend)
            predictions = [{k: row[k] for k in ("id", "label", "group")} | photo_decision(head, row["scales"])
                           for row in test]
            folds.append({"group": group, "train": len(train), "metrics": score(predictions)})
            all_predictions.extend(predictions)
            standard_predictions.extend({k: row[k] for k in ("id", "label", "group")} |
                                        photo_decision(head, row["scales"][:3]) for row in test)
            print("Held out", group, folds[-1]["metrics"], flush=True)
        results = sorted(all_predictions, key=lambda row: row["id"])
        report["cross_validation"] = {"metrics": score(results), "folds": folds, "frames": results}
        if args.detail:
            standard_predictions.sort(key=lambda row: row["id"])
            report["cross_validation_standard"] = {"metrics": score(standard_predictions),
                                                   "frames": standard_predictions}
        final = blend_head(original_head, fit(original_head, labels, replay_x, replay_y, args.steps,
                                              seed, reviewed), args.blend)
        model.fc = nn.Sequential(nn.Dropout(0.3), final)
        history = {"train_photos": len(labels), "positive_photos": sum(r["label"] for r in labels),
                   "replay_patches": len(samples), "reviewed_replay_patches": len(reviewed[1]) if reviewed else 0,
                   "seed": seed, "steps": args.steps, "blend": args.blend, "detail_scan": args.detail}
        report["final_training"] = history
        torch.save({**model_file, "state_dict": {k: value.cpu() for k, value in model.state_dict().items()},
                    "robot_reviewed_experiment": history}, args.output / "classifier_robot1203_experimental.pth")
        utf8_json(args.output / "reviewed_robot_evaluation.json", report)
        print("Cross-validation", report["cross_validation"]["metrics"], flush=True)
        if args.check_legacy:
            model.fc = nn.Identity()
            baseline, adapted = [], []
            for name in sorted(bundle.namelist()):
                if not name.startswith("real_holdout/") or not name.endswith(".jpg"):
                    continue
                with Image.open(io.BytesIO(bundle.read(name))) as src:
                    scales = features_for_image(model, src.convert("RGB"), config, device)
                row = {"photo": Path(name).name, "label": int(Path(name).name in PHOTO_POSITIVE)}
                baseline.append(row | photo_decision(original_head, scales))
                adapted.append(row | photo_decision(final, scales))
            if len(baseline) != 23:
                raise ValueError("Expected 23 legacy photos")
            report["legacy_baseline"] = {"metrics": score(baseline), "frames": baseline}
            report["legacy_final"] = {"metrics": score(adapted), "frames": adapted}
            utf8_json(args.output / "reviewed_robot_evaluation.json", report)
            print("Legacy before/after", score(baseline), score(adapted), flush=True)


if __name__ == "__main__":
    main()
