# Stage 5 follow-up — ResNet18 Type lighting augmentation

**Date:** 2026-12-16  
**Run:** `vanilla_type_20261216-204240_lighting_aug`  
**Status:** completed locally; experimental only, not selected for final integration.

## Configuration

ResNet18 separate type head, full person crops, `aug=full`, `class_weights=sqrt_inv`, label smoothing 0.1, seed 0, 10 epochs, learning rate 0.0003, batch 32. CPU training: 640.48 s. Best epoch: 10. Checkpoint size: 42.73 MiB. Temperature: 1.631814. The reported run was trained on MEVA; no KBTU training is reported. Train/validation use VLM-agreed pseudo-labels, test uses a three-annotator majority reference according to the run record. The record lists 27 clips; it does not individually identify train vs validation membership, so it is not independent proof of split integrity.

## Results

| Metric | Improved (2026-12-08) | Lighting Aug (2026-12-16) |
|---|---:|---:|
| val n | 241 | 241 |
| val accuracy | 0.3568 | 0.2988 |
| val macro-F1 | 0.1901 | 0.1850 |
| val ECE | 0.0560 | 0.0717 |
| val mean confidence | 0.3597 | 0.3257 |
| test n | 280 | 295 |
| test accuracy | 0.5071 | 0.4983 |
| test macro-F1 | 0.1904 | 0.2032 |
| test ECE | 0.1203 | 0.1824 |
| test mean confidence | 0.3869 | 0.3485 |

Train type examples: 886. Validation type examples: 241. New test reference: 295 crops (old reference: 280). Test values are not a controlled paired comparison. The old and new validation denominators and label distributions match in the supplied summaries; per-example equality has not been independently checked.

## New test confusion matrix

Rows are gold, columns are predictions. Counts from `confusion_type.csv`.

| gold\pred | coat | hoodie | jacket | shirt | sweater | t-shirt | unknown | vest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| coat | 7 | 8 | 10 | 2 | 0 | 0 | 0 | 1 |
| hoodie | 0 | 4 | 6 | 2 | 0 | 2 | 0 | 0 |
| jacket | 4 | 7 | 126 | 9 | 14 | 6 | 0 | 4 |
| shirt | 0 | 0 | 16 | 0 | 3 | 1 | 0 | 0 |
| sweater | 4 | 1 | 32 | 4 | 8 | 1 | 0 | 0 |
| t-shirt | 0 | 0 | 8 | 0 | 1 | 2 | 0 | 0 |
| unknown | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| vest | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Interpretation and decision

The new recipe did not improve validation accuracy or macro-F1. Calibration ECE is also higher on validation. The new run predicts jacket for 199/295 test crops; none of 20 gold shirt crops is correctly classified. Class imbalance remains a plausible contributor. Since the test reference changed, the small increase in test macro-F1 cannot be interpreted as a demonstrated gain. This is a negative experiment, not a replacement checkpoint. Following the team lead's decision, use SigLIP and VLM for final integration; retain ResNet18 as a baseline. Do not run another training experiment solely for the demo.

Sources: supplied config.json, metrics.json, record.json and confusion_type.csv, and the prior Improved metrics in the provided main archive. No checkpoint execution, independent split audit, KBTU evaluation or database import was performed for this report.
