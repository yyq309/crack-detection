"""Learn to distinguish annotated joints and cracks in proposed regions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from adapt_robot_reviewed import load_labels, utf8_json
from crack_detection.component_verifier import (accepted_support, component_head, component_scores,
                                                components_from_map, describe_components)
from crack_detection.ground import load_ground_profile, resize_ground, valid_ground
from crack_detection.joint_verifier import JointVerifier, grid_gray
from train_reviewed_gemini import image_masks
from train_robot_joint_verifier import metrics, negative_rows, november_rows


SEED = 12045
KERNEL = np.ones((5, 5), np.uint8)


def reviewed_targets(components, red, joint, uncertain, label):
    near_crack = cv2.dilate(red.astype(np.uint8), KERNEL).astype(bool)
    near_joint = cv2.dilate(joint.astype(np.uint8), KERNEL).astype(bool)
    classes = []
    for (x0, y0, x1, y1), region in components:
        area = np.s_[y0:y1, x0:x1]
        roi_crack = np.count_nonzero(near_crack[area] & region)
        roi_joint = np.count_nonzero(near_joint[area] & region)
        roi_uncertain = np.any(uncertain[area] & region)
        if roi_crack >= 3 and roi_crack >= 0.14 * region.sum():
            classes.append(1)
        elif not roi_crack and not roi_uncertain and (not label or roi_joint >= 3):
            classes.append(0)
        else:
            classes.append(-1)
    return np.asarray(classes, dtype=np.int8)


def extract(spec, generator, profile):
    with Image.open(spec["file"]) as source:
        rgb = np.asarray(source.convert("RGB"))
    size = rgb.shape[1], rgb.shape[0]
    ground = valid_ground(profile, size) if spec["capture"] != "1130" else None
    features, values = generator.maps(rgb, ground)
    shape = values.shape
    gray = grid_gray(rgb, shape)
    refs = {k: np.asarray(v) > 0 for k, v in image_masks(spec["strokes"], shape[::-1], size).items()}
    if ground is not None:
        visible = resize_ground(ground, shape)
        refs["crack"] &= visible
        refs["joint"] &= visible
    proposals = components_from_map(values, generator.metadata["threshold"], generator.metadata["min_length"])
    desc = describe_components(features, values, gray, proposals)
    classes = reviewed_targets(proposals, refs["crack"], refs["joint"], refs["uncertain"], spec["label"])
    by_hand = []
    for ref in ("joint", "crack"):
        reference = (refs[ref] & ~refs["uncertain"]).astype(np.float32)
        lines = components_from_map(reference, 0.5, 3)
        by_hand.append(describe_components(features, values, gray, lines))
    manual_counts = [len(bank) for bank in by_hand]
    # When the proposal generator is quiet, an otherwise valid negative frame
    # still provides a labeled example near its strongest local response.
    if not spec["label"] and not np.any(classes == 0) and not len(by_hand[0]):
        y, x = np.unravel_index(values.argmax(), values.shape)
        x0, y0 = max(0, x - 2), max(0, y - 2)
        x1, y1 = min(shape[1], x + 3), min(shape[0], y + 3)
        support = (values[y0:y1, x0:x1] > 0) & ~refs["uncertain"][y0:y1, x0:x1]
        if support.any():
            by_hand[0] = describe_components(features, values, gray, [((x0, y0, x1, y1), support)])
    return {k: spec[k] for k in ("id", "capture", "split", "label", "group") if k in spec} | {
        "red": refs["crack"], "proposals": proposals, "descriptors": desc, "targets": classes,
        "annotations": by_hand, "manual_counts": manual_counts,
    }


def fit(rows, steps, hard_weight, device, jitter):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    pools = [[r["descriptors"][r["targets"] == label] for r in rows] for label in (0, 1)]
    manual = [[row["annotations"][label] for row in rows] for label in (0, 1)]
    banks = [[list(filter(len, pool)) for pool in pair] for pair in (pools, manual)]
    if not all(banks[0]) or not all(banks[1]):
        raise ValueError("Training needs proposal and hand-drawn examples of both classes")
    examples = np.concatenate([block for bank in banks for label_bank in bank for block in label_bank])
    mean = torch.as_tensor(examples.mean(axis=0), device=device)
    std = torch.as_tensor(examples.std(axis=0).clip(min=0.015), device=device)
    head = component_head(len(mean)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.03)
    negatives = [[torch.as_tensor(r["descriptors"][r["targets"] == 0], device=device)
                  for r in rows if not r["label"] and r["capture"] == capture and np.any(r["targets"] == 0)]
                 for capture in ("1130", "1203", "1204")]
    negatives = [bank for bank in negatives if bank]
    for _ in range(steps):
        x, y = [], []
        for bank_index, bank in enumerate(banks):
            for label, bank_for_label in enumerate(bank):
                draws = (36 if label == 0 else 30) if bank_index == 0 else (12 if label == 0 else 10)
                for index in rng.integers(len(bank_for_label), size=draws):
                    pool = bank_for_label[index]
                    x.append(pool[rng.integers(len(pool))])
                    y.append(label)
        batch = torch.as_tensor(np.stack(x), device=device)
        targets = batch.new_tensor(y)
        normalized = (batch - mean) / std
        if jitter:
            normalized = F.dropout(normalized + torch.randn_like(normalized) * jitter, p=0.15)
        logits = head(normalized).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=targets.new_tensor(1.5))
        hard_groups = [bank[index] for bank in negatives for index in rng.integers(len(bank), size=3)]
        if hard_groups:
            hard_logits = head((torch.cat(hard_groups) - mean) / std).flatten().split(list(map(len, hard_groups)))
            hard_loss = torch.stack([F.softplus(values.topk(min(3, len(values))).values).mean()
                                     for values in hard_logits]).mean()
            loss = loss + hard_weight * hard_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return head.eval(), mean, std


def predictions(rows, scores, threshold):
    records = []
    for row, values in zip(rows, scores):
        confirmed, count = accepted_support(row["proposals"], values, threshold, row["red"].shape)
        overlap = int(np.count_nonzero(confirmed & row["red"]))
        records.append({k: row[k] for k in ("capture", "split", "id", "label", "group") if k in row} | {
            "predicted_crack": count > 0, "crack_localized": overlap >= 3,
            "matched_centerline_cells": overlap, "component_count": count,
            "component_peak": round(float(values.max()), 5) if len(values) else None,
        })
    return records


def calibration_rank(result):
    summary = metrics(result)
    robot = summary["1203"]
    localized = (robot["localized"] + summary["1130"]["localized"]) / (
        robot["positive_count"] + summary["1130"]["positive_count"])
    negative_rates = [row["negative_alerts"] / row["negative_count"] for row in summary.values() if row["negative_count"]]
    mean_false_alarm = float(np.mean(negative_rates))
    return (localized >= 0.75 and robot["localized"] >= 1, 0.67 * localized - 0.33 * mean_false_alarm,
            localized, -mean_false_alarm)


def export(proposal_path, path, fit_result, threshold, train_count, descriptor_indices):
    proposal = torch.load(proposal_path, map_location="cpu", weights_only=True)
    head, mean, std = fit_result
    proposal["metadata"].update(format="robot_joint_verifier_v2", component_threshold=threshold,
                                training_photo_count=train_count, descriptor_indices=descriptor_indices)
    proposal.update(component_head=head.cpu().state_dict(), component_mean=mean.cpu(), component_std=std.cpu())
    torch.save(proposal, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("nov-annotations", "nov-photos", "dec3-annotations", "dec3-photos", "dec4-photos",
                "dec4-splits", "ground-profile", "proposal", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=340)
    parser.add_argument("--local-features", action="store_true",
                        help="Prefer component shape, local texture and ridge contrast over wider context")
    parser.add_argument("--geometry-only", action="store_true",
                        help="Use shape and ridge measurements without learned appearance features")
    parser.add_argument("--full-fit-only", action="store_true",
                        help="Fit all eligible photos and report a replay without held-out claims")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Training steps must be positive")
    torch.set_num_threads(5)
    cv2.setNumThreads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = JointVerifier(args.proposal, device)
    if not args.full_fit_only and generator.metadata.get("training_scope") == "all_eligible":
        parser.error("An upstream model fitted on all photos requires --full-fit-only")
    profile = load_ground_profile(args.ground_profile)
    specs = list(november_rows(args.nov_annotations, args.nov_photos))
    for row in load_labels(args.dec3_annotations, args.dec3_photos):
        if row["group"] == "outdoor_late":
            split = "test"
        else:
            split = "validation" if 24 <= row["id"] <= 32 else "train"
        specs.append(row | {"capture": "1203", "split": split})
    specs.extend(negative_rows(args.dec4_photos, args.dec4_splits))
    print(f"Photo split: {dict(Counter((r['capture'], r['split']) for r in specs))}", flush=True)
    rows = []
    for index, spec in enumerate(specs, 1):
        rows.append(extract(spec, generator, profile))
        if index == 1 or index % 20 == 0 or index == len(specs):
            print(f"Candidate and annotation features {index}/{len(specs)}", flush=True)
    counts = Counter()
    for row in rows:
        counts.update({"positive_proposals": int(np.count_nonzero(row["targets"] == 1)),
                       "negative_proposals": int(np.count_nonzero(row["targets"] == 0)),
                       "manual_crack_regions": row["manual_counts"][1],
                       "manual_joint_regions": row["manual_counts"][0]})
    print(f"Supervised components: {dict(counts)}", flush=True)
    descriptor_indices = None
    if args.local_features or args.geometry_only:
        dimensions = rows[0]["descriptors"].shape[1]
        first = 20
        channels = (dimensions - first) // 2
        appearance_channels = 0 if args.geometry_only else 32
        descriptor_indices = (list(range(first + appearance_channels))
                              + list(range(first + channels - 18, first + channels))
                              + list(range(first + channels, first + channels + appearance_channels))
                              + list(range(dimensions - 18, dimensions)))
        for row in rows:
            row["descriptors"] = row["descriptors"][:, descriptor_indices]
            row["annotations"] = [values[:, descriptor_indices] for values in row["annotations"]]

    training, validation, test = ([r for r in rows if r["split"] == split] for split in ("train", "validation", "test"))
    if args.full_fit_only:
        training, validation, test = rows, rows, []
    models = {}
    ranked = []
    jitter = 0.12 if descriptor_indices is not None else 0
    for hard_weight in (0.10, 0.28, 0.52):
        models[hard_weight] = fit(training, args.steps, hard_weight, device, jitter)
        scores = [component_scores(*models[hard_weight], r["descriptors"]) for r in validation]
        for threshold in np.linspace(0.05, 0.95, 31):
            result = predictions(validation, scores, float(threshold))
            summary = metrics(result)
            if args.full_fit_only:
                robot = summary["1203"]
                score = (robot["localized"], summary["1130"]["localized"], -summary["1204"]["negative_alerts"],
                         -robot["negative_alerts"], -summary["1130"]["negative_alerts"], float(threshold))
            else:
                score = calibration_rank(result)
            ranked.append((score, hard_weight, float(threshold), summary))
    _, hard_weight, threshold, validation_metrics = max(ranked, key=lambda row: row[0])
    fitted = models[hard_weight]
    test_scores = [component_scores(*fitted, r["descriptors"]) for r in test]
    results = predictions(test, test_scores, threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.full_fit_only:
        full = fitted
    else:
        print(f"Validation selected weight={hard_weight}, threshold={threshold:.3f}: {validation_metrics}", flush=True)
        print(f"Held-out metrics: {metrics(results)}", flush=True)
        export(args.proposal, args.output / "robot_component_verifier_holdout.pth", fitted, threshold, len(training),
               descriptor_indices)
        full = fit(rows, args.steps, hard_weight, device, jitter)
    export(args.proposal, args.output / "robot_component_verifier_full.pth", full, threshold, len(rows),
           descriptor_indices)
    replay_results = predictions(rows, [component_scores(*full, r["descriptors"]) for r in rows], threshold)
    print(f"Full-fit replay (in-sample): {metrics(replay_results)}", flush=True)
    utf8_json(args.output / "evaluation.json", {"photo_count": len(rows), "training_photo_count": len(training),
              "rules": {"hard_weight": hard_weight, "component_threshold": threshold, "steps": args.steps,
                        "local_features": args.local_features, "geometry_only": args.geometry_only},
              "supervision_regions": dict(counts), "validation": None if args.full_fit_only else validation_metrics,
              "test": None if args.full_fit_only else metrics(results),
              "test_frames": results, "full_fit_replay_in_sample": metrics(replay_results),
              "full_fit_replay_frames": replay_results,
              "provisional_negative_capture": "1204", "proposal_checkpoint": str(args.proposal.resolve())})


if __name__ == "__main__":
    main()
