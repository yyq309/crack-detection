# Model checkpoints

These checkpoints come from the user's original crack-detection handoff and the subsequent stone-joint negative-scene experiment. They are PyTorch files and should be loaded only from this trusted repository.

| File | Purpose | SHA-256 |
|---|---|---|
| `classifier_original.pth` | Original ResNet18 binary crack/no-crack classifier (224 px) | `f4f1d77b935aa45b2a245ee6dae1b6ac5ed3f1f4c23a8ca619003a605babb6ae` |
| `segmenter_original.pth` | Original U-Net crack segmenter (192 px training patches) | `43690d8c3a8248ef194cbb00d444541e33e24a800c566f98eca31caf38e16979` |
| `classifier_stone_joints_experimental.pth` | Binary candidate fine-tuned with public masonry/joint negatives; research only | `19a984eb3f9c03f232b17b872bdc6d78a6ff54329432da19ca765d19b7c9c721` |
| `classifier_damcrack_conservative_experimental.pth` | Latest binary research candidate: public-joint checkpoint further fine-tuned with DamCrack crack crops; not the default | `fde27b63ca94e8558b13824996038080333e95c986dfeec5e0ad39eb68be74c9` |
| `robot_component_verifier_full.pth` | B2-W RGB crack proposal generator and learned joint rejection, enabled with `--joint-verifier` | `7106a857aca2e727aed3bad091d541fb0f6f701e821c2af65d5ee8be680f0968` |

The B2-W checkpoint stores the two trained heads and reuses the frozen backbone from the adjacent `classifier_original.pth`. The loader verifies the original checkpoint checksum before reading its backbone. The segmentation and grading pipeline also uses `segmenter_original.pth`.

The experimental classifier reduced false positives on the public Chambord mortar-joint set from 34/92 to 0/92 but did **not** reduce false positives on the 9 negative field photos (3/9 for both classifiers). It is not the default model. See `experiments/README.md` for the full tradeoff.

The DamCrack conservative candidate detected 13/14 cracks and correctly rejected 6/9 negatives in the previously viewed 23-photo field set. Those results match the public-joint candidate; there is no demonstrated field gain. It was trained with 7,064 crack-positive crops from DamCrack, at a 10% sampling share, starting from the public-joint checkpoint for 3 epochs at a 5e-6 learning rate without mined local negatives. The corresponding evaluation is in `experiments/metrics/damcrack_conservative_metrics.json`. It uses the same two-class ResNet18 architecture and can be passed to `--classifier`, but it remains an experiment. The original segmenter has not changed.

The original ONNX export was omitted because it duplicates the original classifier checkpoint and is not used by the current pipeline. `legacy/scripts/export_onnx.py` preserves the export code.
