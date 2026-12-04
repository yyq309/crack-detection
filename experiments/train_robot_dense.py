"""Train a dense, lightweight line scorer for the reviewed robot RGB frames."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from adapt_robot_reviewed import create_model, load_labels, score, utf8_json
from crack_detection.dense_robot import (LONG_SIDE, MIN_LENGTH_CELLS, PROBABILITY, LineHead,
                                         candidate_components, dense_features, score_map)
from train_reviewed_gemini import image_masks

SEED = 1204
STRICT = (0.8, 8)
FIXED_RULES = {"standard": (PROBABILITY, MIN_LENGTH_CELLS), "strict": STRICT}


def replay_rows(annotations, root):
    records = json.loads(annotations.read_text(encoding="utf-8-sig"))["records"]
    rows = []
    for path in sorted(root.glob("*/*_Color.png")):
        prefix = path.stem.split("_")[0]
        if not prefix.isdigit() or prefix not in records:
            continue
        number = int(prefix)
        if 13 <= number <= 20 or 26 <= number <= 33:
            continue
        reviewed = records[prefix]
        if reviewed["done"] and reviewed["label"] in {"crack", "no_crack"}:
            rows.append({"id": number, "file": path, "label": int(reviewed["label"] == "crack"),
                         "strokes": reviewed["strokes"]})
    if {r["label"] for r in rows} != {0, 1}:
        raise ValueError("The earlier reviewed replay capture needs both classes")
    return rows


def pool_samples(features, masks, label, rng):
    x = features.reshape(-1, features.shape[-1])
    crack = masks["crack"]
    joint = masks["joint"]
    uncertain = cv2.dilate(masks["uncertain"], np.ones((3, 3), np.uint8)) > 0
    buffer = cv2.dilate(crack, np.ones((5, 5), np.uint8)) > 0
    red = (cv2.dilate(crack, np.ones((3, 3), np.uint8)) > 0) & ~uncertain
    joint = (cv2.dilate(joint, np.ones((3, 3), np.uint8)) > 0) & ~buffer & ~uncertain
    clean = ~buffer & ~uncertain & ~joint if not label else np.zeros(red.shape, dtype=bool)
    pools = []
    for region, limit, sample_hard in ((red, 180, False), (joint, 220, True), (clean, 300, True)):
        ids = np.flatnonzero(region)
        if not len(ids):
            pools.append(torch.empty((0, x.shape[-1])))
            continue
        uniform = rng.choice(ids, size=min(len(ids), limit), replace=False)
        if sample_hard:
            count = min(len(ids), limit // 2)
            contrast = x[ids, -18].astype(np.float32)
            strong = ids[np.argpartition(contrast, -count)[-count:]]
            uniform = np.unique(np.concatenate((uniform, strong)))
        pools.append(torch.from_numpy(x[uniform].astype(np.float32)))
    return pools


def extract(backbone, row, config, device, rng, keep_dense=True):
    with Image.open(row["file"]) as source:
        rgb = np.asarray(source.convert("RGB")).copy()
    if "width" in row and (rgb.shape[1], rgb.shape[0]) != (row["width"], row["height"]):
        raise ValueError(f"Wrong image dimensions for {row['id']}")
    features = dense_features(backbone, rgb, device, **config)
    size = rgb.shape[1], rgb.shape[0]
    grid = features.shape[1], features.shape[0]
    masks = {key: np.asarray(value) for key, value in image_masks(row["strokes"], grid, size).items()}
    pools = pool_samples(features, masks, row["label"], rng)
    if not keep_dense:
        return pools
    return pools, features, masks["crack"], masks["joint"], masks["uncertain"], size


def fit(target, replay, steps, device, warm_start=None, hard_negatives=(), *, positive_weight=1.8):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    generator = torch.Generator().manual_seed(SEED)
    source = [[p[i] for p in replay if len(p[i])] for i in range(3)]
    dog = [[r["pools"][i] for r in target if len(r["pools"][i])] for i in range(3)]
    if not all(dog) or not all(source):
        raise ValueError("A training split needs crack, joint, and clean-background pixels")
    n_features = dog[0][0].shape[-1]
    if warm_start is None:
        training_pixels = torch.cat([array for pools in (dog, source) for category in pools for array in category])
        mean = training_pixels.mean(dim=0).to(device)
        std = training_pixels.std(dim=0, correction=0).clamp_min(0.005).to(device)
    else:
        _, mean, std = warm_start
    head = LineHead(n_features).to(device)
    if warm_start is not None:
        head.load_state_dict(warm_start[0].state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.00045 if warm_start else 0.001,
                                  weight_decay=0.02)
    sampling = [(dog, (7, 8, 6)), (source, (5, 5, 5))]
    for _ in range(steps):
        x, y = [], []
        for bank, counts in sampling:
            for category, count in enumerate(counts):
                for group in rng.choices(bank[category], k=count):
                    x.append(group[torch.randint(len(group), (16,), generator=generator)])
                    y.extend([float(category == 0)] * 16)
        if hard_negatives:
            for group in rng.choices(hard_negatives, k=8):
                x.append(group[torch.randint(len(group), (12,), generator=generator)])
                y.extend([0.0] * 12)
        samples = torch.cat(x).to(device)
        labels = torch.tensor(y, device=device)
        logits = head((samples - mean) / std).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=labels.new_tensor(positive_weight))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return head.eval(), mean, std


def mine_false_lines(rows, fitted, device):
    """Collect high-scoring cells from false lines in the training fold only."""
    head, mean, std = fitted
    examples = []
    for row in rows:
        values = score_map(head, row["features"], mean, std, device)
        if row["label"]:
            safe = cv2.dilate(row["joint"], np.ones((3, 3), np.uint8)) > 0
            safe &= cv2.dilate(row["red"], np.ones((9, 9), np.uint8)) == 0
        else:
            safe = np.ones(values.shape, dtype=bool)
        safe &= cv2.dilate(row["uncertain"], np.ones((3, 3), np.uint8)) == 0
        components, indices = candidate_components(values, threshold=0.65, min_length=5)
        if not components:
            continue
        keeps = np.asarray([index for _, _, index in components[:24]], dtype=np.int32)
        ys, xs = np.where(safe & np.isin(indices, keeps))
        if not len(xs):
            continue
        count = min(256, len(xs))
        order = np.argpartition(values[ys, xs], -count)[-count:]
        examples.append(torch.from_numpy(row["features"][ys[order], xs[order]].astype(np.float32)))
    return examples


def result_for_map(probabilities, row, config):
    threshold, length = config
    candidates, labels = candidate_components(probabilities, threshold, length)
    red = cv2.dilate(row["red"], np.ones((5, 5), np.uint8)) > 0
    joint = cv2.dilate(row["joint"], np.ones((5, 5), np.uint8)) > 0
    height, width = probabilities.shape
    w, h = row["size"]
    ranking = []
    for probability, (x0, y0, x1, y1), index in candidates:
        roi = np.s_[y0:y1, x0:x1]
        region = labels[roi] == index
        overlaps_red = bool((region & red[roi]).any())
        overlaps_joint = bool((region & joint[roi]).any())
        ranking.append({"xyxy": [round(x0*w/width), round(y0*h/height),
                                  round(x1*w/width), round(y1*h/height)],
                        "confidence": round(probability, 5), "overlaps_crack": overlaps_red,
                        "overlaps_joint": overlaps_joint})
    return {key: row[key] for key in ("id", "group", "label")} | {
        "predicted_crack": bool(ranking),
        "localized_crack": any(r["overlaps_crack"] for r in ranking),
        "top3_region_covers_crack": any(r["overlaps_crack"] for r in ranking[:3]),
        "top_region_covers_crack": bool(ranking and ranking[0]["overlaps_crack"]),
        "count": len(ranking), "top_regions": ranking[:5],
    }


def summarize(results):
    return {"metrics": score(results),
            **{key: sum(row["label"] and row[key] for row in results)
               for key in ("localized_crack", "top3_region_covers_crack", "top_region_covers_crack")},
            "frames": sorted(results, key=lambda row: row["id"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "annotations", "start", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--review-replay", nargs=2, type=Path, required=True, metavar=("ANNOTATIONS", "PHOTOS"))
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hard-steps", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1 or args.hard_steps < 0:
        parser.error("steps and threads must be positive; hard-steps must be nonnegative")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(min(4, args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.start, map_location="cpu", weights_only=True)
    backbone = create_model(checkpoint).eval().to(device=device, memory_format=torch.channels_last)
    config = dict(mean=checkpoint["mean"], std=checkpoint["std"])
    rng = np.random.default_rng(SEED)
    rows = load_labels(args.annotations, args.photos)
    target = []
    for i, row in enumerate(rows, 1):
        pools, features, red, joint, uncertain, size = extract(backbone, row, config, device, rng)
        target.append({"id": row["id"], "group": row["group"], "label": row["label"],
                       "pools": pools, "features": features, "red": red, "joint": joint,
                       "uncertain": uncertain, "size": size})
        if i == 1 or i % 10 == 0 or i == len(rows):
            print(f"Dense features {i}/{len(rows)}", flush=True)
    source = replay_rows(*args.review_replay)
    replay = [extract(backbone, row, config, device, rng, keep_dense=False) for row in source]
    print(f"Replay from {len(replay)} reviewed November photos", flush=True)
    results = {key: [] for key in FIXED_RULES}
    if args.hard_steps:
        results.update({"hard_" + key: [] for key in FIXED_RULES})
    for group in sorted({r["group"] for r in target}):
        train = [r for r in target if r["group"] != group]
        test = [r for r in target if r["group"] == group]
        initial = fit(train, replay, args.steps, device)
        variants = {"": initial}
        if args.hard_steps:
            mined = mine_false_lines(train, initial, device)
            variants["hard_"] = fit(train, replay, args.hard_steps, device, initial, mined)
        for prefix, (head, mean, std) in variants.items():
            for row in test:
                values = score_map(head, row["features"], mean, std, device)
                for key, rule in FIXED_RULES.items():
                    results[prefix + key].append(result_for_map(values, row, rule))
        print(f"Evaluated {group} ({len(test)} frames)", flush=True)
    report = {key: summarize(run) for key, run in results.items()}
    print({key: {k:v for k,v in run.items() if k != "frames"} for key,run in report.items()}, flush=True)
    metadata = {"seed": SEED, "steps": args.steps, "long_side": LONG_SIDE, "n_training_photos": len(target),
                "n_replay_photos": len(replay), "standard_rule": [PROBABILITY, MIN_LENGTH_CELLS],
                "strict_rule": STRICT, "annotations_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                "start_sha256": hashlib.sha256(args.start.read_bytes()).hexdigest()}
    fitted = fit(target, replay, args.steps, device)
    if args.hard_steps:
        fitted = fit(target, replay, args.hard_steps, device, fitted, mine_false_lines(target, fitted, device))
    head, mean, std = fitted
    metadata["hard_steps"] = args.hard_steps
    args.output.mkdir(parents=True, exist_ok=True)
    # Include the exact frozen feature weights so inference needs one file.
    frozen = {key: value for key, value in checkpoint["state_dict"].items()
              if key.startswith(("conv1.", "bn1.", "layer1.", "layer2."))}
    torch.save({"backbone": frozen, "head": head.cpu().state_dict(), "feature_mean": mean.cpu(),
                "feature_std": std.cpu(), "rgb_normalization": config, "metadata": metadata},
               args.output / "robot_dense_line_experimental.pth")
    utf8_json(args.output / "dense_evaluation.json", {"training": metadata,
              "scope": "three scene groups in one previously inspected capture", **report})


if __name__ == "__main__":
    main()
