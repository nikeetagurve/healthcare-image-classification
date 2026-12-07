# Dataset Integrity Audit

- Images scanned: 3064
- Unique patients: 233
- Exact duplicate groups: 0
- Images belonging to duplicate groups: 0
- Duplicate groups spanning multiple splits: 0

## Patient-level split verification

| Split pair | Overlapping patients | Status |
|---|---:|---|
| train / validation | 0 | PASS |
| train / test | 0 | PASS |
| validation / test | 0 | PASS |

## Split distribution

| Split | Images | Patients | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|---:|---:|
| train | 2124 | 163 | 496 | 982 | 646 |
| validation | 499 | 35 | 100 | 236 | 163 |
| test | 441 | 35 | 112 | 208 | 121 |

## Training class weights

| Class | Training images | Weight |
|---|---:|---:|
| Meningioma | 496 | 1.427419 |
| Glioma | 982 | 0.720978 |
| Pituitary | 646 | 1.095975 |

## Duplicate interpretation

Duplicate detection uses SHA-256 on the float32 pixel array and its dimensions. It identifies exact pixel-content matches; it does not identify visually similar or near-duplicate images.

Review duplicate groups before removing any samples. The audit does not delete or modify raw files.

## Class imbalance mitigation

Use the training-only inverse-frequency class weights with weighted cross-entropy. Do not calculate weights from validation or test labels.

## Generated files

- `duplicate_images.csv`
- `split_integrity.csv`
- `train_class_weights.json`
