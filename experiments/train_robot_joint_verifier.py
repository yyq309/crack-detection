"""Train and evaluate RGB crack verification with held-out robot capture scenes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from adapt_robot_reviewed import create_model, load_labels, utf8_json
from crack_detection.dense_robot import dense_features, score_map
from crack_detection.ground import load_ground_profile, resize_ground, valid_ground
from crack_detection.joint_verifier import verified_region
from train_reviewed_gemini import image_masks
from train_robot_dense import fit, pool_samples


LONG_SIDE = 1152
SEED = 1204


def november_rows(annotation_file, root):
    records = json.loads(annotation_file.read_text(encoding="utf-8-sig"))["records"]
    for path in sorted(root.glob("*/*_Color.png")):
        number = int(path.stem.split("_")[0])
        record = records.get(str(number), {})
        if not record.get("done") or record["label"] not in {"crack", "no_crack"}:
            continue
        if 13 <= number <= 20:
            split = "validation"
        elif 26 <= number <= 33:
            split = "test"
        else:
            split = "train"
        yield {"id": number, "file": path, "capture": "1130", "split": split,
               "label": int(record["label"] == "crack"), "strokes": record["strokes"]}


def negative_rows(root, split_file):
    groups = json.loads(split_file.read_text(encoding="utf-8-sig"))
    for path in sorted(root.rglob("*_Color.png")):
        number = int(path.stem.split("_")[-2])
        matches = [group for group in groups if any(start <= number <= end for start, end in group["ranges"])]
        if len(matches) != 1:
            raise ValueError(f"Photo {number} has {len(matches)} scene assignments")
        group = matches[0]
        if group["split"] == "excluded":
            continue
        yield {"id": number, "file": path, "capture": "1204", "split": group["split"],
               "group": group["name"], "label": 0, "strokes": []}


def extract(row, backbone, device, normalization, profile, rng, long_side):
    with Image.open(row["file"]) as source:
        rgb = np.asarray(source.convert("RGB"))
    size = rgb.shape[1], rgb.shape[0]
    features = dense_features(backbone, rgb, device, **normalization, long_side=long_side, wide_context=True)
    shape = features.shape[:2]
    masks = {k: np.asarray(v) for k, v in image_masks(row["strokes"], shape[::-1], size).items()}
    ground = (resize_ground(valid_ground(profile, size), shape) if row["capture"] != "1130"
              else np.ones(shape, dtype=bool))
    masks["uncertain"] = np.where(ground, masks["uncertain"], 255).astype(np.uint8)
    red = masks["crack"] > 0
    joint = masks["joint"] > 0
    safe_negative = ground & (masks["uncertain"] == 0)
    if row["label"]:
        safe_negative &= cv2.dilate(joint.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        safe_negative &= cv2.dilate(red.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    pools = pool_samples(features, masks, row["label"], rng)
    return row | {"features": features, "pools": pools, "red": red, "joint": joint,
                  "ground": ground, "safe_negative": safe_negative}


def score_frames(rows, fitted, device):
    head, mean, std = fitted
    return [np.where(row["ground"], score_map(head, row["features"], mean, std, device), 0)
            for row in rows]


def hard_cells(rows, maps, rng):
    pools = []
    for row, values in zip(rows, maps):
        valid = np.flatnonzero(row["safe_negative"])
        if not len(valid):
            continue
        scores = values.ravel()[valid]
        count = min(500, len(valid))
        top = valid[np.argpartition(scores, -count)[-count:]]
        selected = rng.choice(top, min(280, count), replace=False)
        features = row["features"].reshape(-1, row["features"].shape[-1])
        pools.append(torch.from_numpy(features[selected].astype(np.float32)))
    return pools


def decisions(rows, maps, threshold, length):
    output = []
    for row, values in zip(rows, maps):
        nearby, count_components = verified_region(values, threshold, length)
        count = int(np.count_nonzero(nearby & row["red"]))
        centerline = int(row["red"].sum())
        output.append({k: row[k] for k in ("id", "capture", "split", "label", "group") if k in row} | {
            "predicted_crack": count_components > 0, "crack_localized": count >= 3,
            "matched_centerline_cells": count, "reference_centerline_cells": centerline,
            "component_count": count_components, "peak": round(float(values.max()), 5),
        })
    return output


def metric(rows):
    positives = [r for r in rows if r["label"]]
    negatives = [r for r in rows if not r["label"]]
    return {"positive_count": len(positives), "positive_alerts": sum(r["predicted_crack"] for r in positives),
            "localized": sum(r["crack_localized"] for r in positives),
            "negative_count": len(negatives), "negative_alerts": sum(r["predicted_crack"] for r in negatives)}


def metrics(rows):
    return {capture: metric([r for r in rows if r["capture"] == capture])
            for capture in sorted({r["capture"] for r in rows})}


def rank(rows):
    positive = metric(rows)
    target = metric([r for r in rows if r["capture"] == "1204"])
    sensitivity = positive["localized"] / positive["positive_count"]
    specificity = 1 - target["negative_alerts"] / target["negative_count"]
    robot = metric([r for r in rows if r["capture"] == "1203"])
    robot_recall = robot["localized"] / robot["positive_count"] if robot["positive_count"] else sensitivity
    return (robot_recall, sensitivity >= 0.75, 0.6 * sensitivity + 0.4 * specificity, sensitivity, specificity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("nov-annotations", "nov-photos", "dec3-annotations", "dec3-photos", "dec4-photos",
                "dec4-splits", "ground-profile", "start", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=420)
    parser.add_argument("--hard-steps", type=int, default=260)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--long-side", type=int, default=LONG_SIDE)
    parser.add_argument("--positive-weight", type=float, default=1.8)
    parser.add_argument("--robot-validation-range", nargs=2, type=int, metavar=("FIRST", "LAST"))
    parser.add_argument("--full-fit-proposals", action="store_true",
                        help="Fit all eligible labeled frames for the upstream component proposal model")
    args = parser.parse_args()
    if min(args.steps, args.hard_steps, args.threads) < 1 or args.long_side < 480 or args.positive_weight <= 0:
        parser.error("Expected positive training settings and a long side of at least 480")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(min(args.threads, 4))
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.start, map_location="cpu", weights_only=True)
    backbone = create_model(checkpoint).eval().to(device=device, memory_format=torch.channels_last)
    normalization = {key: checkpoint[key] for key in ("mean", "std")}
    profile = load_ground_profile(args.ground_profile)
    specs = list(november_rows(args.nov_annotations, args.nov_photos))
    for row in load_labels(args.dec3_annotations, args.dec3_photos):
        split = "test" if row["group"] == "outdoor_late" else "train"
        if args.robot_validation_range and split == "train":
            first, last = args.robot_validation_range
            if first <= row["id"] <= last:
                split = "validation"
        specs.append(row | {"capture": "1203", "split": split})
    specs.extend(negative_rows(args.dec4_photos, args.dec4_splits))
    if args.full_fit_proposals:
        specs = [row | {"split": "train"} for row in specs]
    print(f"Device {device}; photos by capture/split: {dict(Counter((r['capture'], r['split']) for r in specs))}", flush=True)
    frames = []
    for item, spec in enumerate(specs, 1):
        frames.append(extract(spec, backbone, device, normalization, profile, rng, args.long_side))
        if item == 1 or item % 20 == 0 or item == len(specs):
            print(f"Extracted {item}/{len(specs)} frames", flush=True)

    replay = [r["pools"] for r in frames if r["capture"] == "1130" and r["split"] == "train"]
    target = [r for r in frames if r["capture"] != "1130" and r["split"] == "train"]
    validation = [r for r in frames if r["split"] == "validation"]
    test = [r for r in frames if r["split"] == "test"]
    base = fit(target, replay, args.steps, device, positive_weight=args.positive_weight)
    print("Initial fit complete. Mining negative cells from training scenes.", flush=True)
    training_maps = score_frames(target, base, device)
    mined = hard_cells(target, training_maps, rng)
    hard = fit(target, replay, args.hard_steps, device, base, mined, positive_weight=args.positive_weight)
    variants = {"initial": base, "mined": hard}
    ranking = []
    calibration = frames if args.full_fit_proposals else validation
    thresholds = (0.38, 0.47, 0.55, 0.65) if args.full_fit_proposals else (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.89, 0.92)
    lengths = (3, 5, 7) if args.full_fit_proposals else (5, 7, 10, 14, 18, 24, 28)
    for name, model in variants.items():
        maps = score_frames(calibration, model, device)
        for threshold in thresholds:
            for length in lengths:
                result = decisions(calibration, maps, threshold, length)
                summary = metrics(result)
                if args.full_fit_proposals:
                    score = (summary["1203"]["localized"], metric(result)["localized"],
                             -metric(result)["negative_alerts"], threshold, length)
                else:
                    score = rank(result)
                ranking.append((score, name, threshold, length, summary))
    best, name, threshold, length, validation_metrics = max(ranking, key=lambda row: row[0])
    evaluation = "full_fit_replay_in_sample" if args.full_fit_proposals else "validation"
    print(f"Selected {name}, probability={threshold}, span={length}; {evaluation}: {validation_metrics}", flush=True)
    fitted = variants[name]
    test_results = decisions(test, score_frames(test, fitted, device), threshold, length)
    test_metrics = metrics(test_results)
    if test:
        print(f"Held-out test: {test_metrics}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {"format": "robot_joint_verifier_v1", "long_side": args.long_side, "wide_context": True,
            "threshold": threshold, "min_length": length, "selected_training": name,
            "ground_profile": profile["name"], "dec4_labels": "provisional_no_crack",
            "training_scope": "all_eligible" if args.full_fit_proposals else "grouped_train_only",
            "positive_weight": args.positive_weight, "steps": args.steps, "hard_steps": args.hard_steps}
    head, mean, std = fitted
    frozen = {key: value for key, value in checkpoint["state_dict"].items() if not key.startswith("fc.")}
    torch.save({"backbone": frozen, "head": head.cpu().state_dict(), "feature_mean": mean.cpu(),
                "feature_std": std.cpu(), "rgb_normalization": normalization, "metadata": meta},
               args.output / "robot_joint_verifier_experimental.pth")
    utf8_json(args.output / "joint_verifier_evaluation.json", {"model": meta, "criterion": best,
              evaluation: validation_metrics, "test": test_metrics, "test_frames": test_results,
              "training_photos": [{k: r[k] for k in ("capture", "id", "split", "label", "group") if k in r}
                                  for r in specs]})


if __name__ == "__main__":
    main()
