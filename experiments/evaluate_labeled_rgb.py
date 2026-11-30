"""Evaluate frozen binary checkpoints on labeled RGB photos without training.

Example:
  python experiments/evaluate_labeled_rgb.py --positive /data/positive \
    --negative /data/negative --model original=models/classifier_original.pth \
    --output /tmp/gemini335_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crack_detection.core import create_model, scan_photo  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(rows: list[dict]) -> dict:
    tp = sum(r["label"] == 1 and r["predicted_crack"] for r in rows)
    fn = sum(r["label"] == 1 and not r["predicted_crack"] for r in rows)
    tn = sum(r["label"] == 0 and not r["predicted_crack"] for r in rows)
    fp = sum(r["label"] == 0 and r["predicted_crack"] for r in rows)
    return {"n": len(rows), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", type=Path, required=True)
    parser.add_argument("--negative", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--min-hits", type=int, default=2)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.min_hits < 1:
        parser.error("threshold must be in (0,1) and min-hits must be positive")
    photos = [(p, 1) for p in sorted(args.positive.glob("*_Color.png"))]
    photos += [(p, 0) for p in sorted(args.negative.glob("*_Color.png"))]
    if not photos or not any(label for _, label in photos) or all(label for _, label in photos):
        parser.error("both labeled directories must contain *_Color.png photos")
    image_hashes = {str(p): sha256(p) for p, _ in photos}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    evaluations = {}
    for item in args.model:
        if "=" not in item:
            parser.error(f"model must be NAME=PATH: {item}")
        name, filename = item.split("=", 1)
        if not name or name in evaluations:
            parser.error(f"duplicate or empty model name: {name}")
        path = Path(filename)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("classes") != ["crack", "nocrack"]:
            parser.error(f"{path} is not a two-class crack checkpoint")
        model = create_model(checkpoint).to(device).eval()
        rows = []
        for photo, label in photos:
            with Image.open(photo) as source:
                image = source.convert("RGB")
            decision = scan_photo(model, image, device, mean=checkpoint["mean"],
                                  std=checkpoint["std"], patch_size=checkpoint["img_size"],
                                  threshold=args.threshold, min_hits=args.min_hits)
            row = {"photo": str(photo), "label": label, "sha256": image_hashes[str(photo)],
                   **decision}
            rows.append(row)
        evaluations[name] = {"checkpoint": str(path), "checkpoint_sha256": sha256(path),
                             "metrics": metrics(rows), "photos": rows}
        print(name, evaluations[name]["metrics"], flush=True)
    output = {"label_source": "parent directory only; requires manual verification",
              "purpose": "frozen RGB binary evaluation; no training or threshold tuning",
              "threshold": args.threshold, "min_hits": args.min_hits,
              "device": str(device), "models": evaluations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
