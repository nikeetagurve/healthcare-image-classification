"""Audit exact duplicates, patient leakage, and class imbalance."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_mat_file, CLASS_NAMES
from src.features import create_patient_splits

DATA_DIR = ROOT / "data/raw/brain_tumor_dataset"
REPORT_DIR = ROOT / "reports"
NUM_CLASSES = 3


def image_hash(image):
    """Create an exact pixel-content hash, including image dimensions."""
    image = np.ascontiguousarray(image, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def main():
    files = sorted(
        path for path in DATA_DIR.rglob("*.mat")
        if path.name.lower() != "cvind.mat"
    )

    if not files:
        raise SystemExit(f"No MAT files found in {DATA_DIR}")

    records = []
    hash_groups = defaultdict(list)

    print(f"Scanning {len(files)} MRI files...")

    for index, path in enumerate(files):
        sample = load_mat_file(path)

        record = {
            "index": index,
            "path": str(path.relative_to(ROOT)),
            "patient_id": sample["patient_id"],
            "label": int(sample["label"]),
            "class_name": sample["class_name"],
        }
        records.append(record)

        hash_groups[image_hash(sample["image"])].append(record)

        if (index + 1) % 500 == 0:
            print(f"Scanned {index + 1}/{len(files)}")

    patient_ids = np.array([r["patient_id"] for r in records])
    labels = np.array([r["label"] for r in records])

    splits = create_patient_splits(patient_ids, labels)

    split_by_index = {}
    split_patients = {}

    for split_name, indices in splits.items():
        split_patients[split_name] = set(patient_ids[indices])
        for index in indices:
            split_by_index[int(index)] = split_name

    # Check patient overlap between all split pairs.
    overlap_results = []
    split_names = list(splits)

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            overlap = split_patients[first] & split_patients[second]
            overlap_results.append({
                "split_1": first,
                "split_2": second,
                "overlap_count": len(overlap),
                "overlapping_patient_ids": ";".join(sorted(overlap)),
            })

    # Record exact duplicate groups and whether they cross splits.
    duplicate_rows = []
    duplicate_groups = [
        group for group in hash_groups.values() if len(group) > 1
    ]

    for group_number, group in enumerate(duplicate_groups, start=1):
        group_splits = sorted({
            split_by_index[item["index"]] for item in group
        })
        cross_split = len(group_splits) > 1

        for item in group:
            duplicate_rows.append({
                "duplicate_group": group_number,
                "image_path": item["path"],
                "patient_id": item["patient_id"],
                "class_name": item["class_name"],
                "split": split_by_index[item["index"]],
                "cross_split_duplicate": cross_split,
            })

    # Calculate class distribution and weights using TRAINING data only.
    train_labels = labels[splits["train"]]
    train_counts = Counter(train_labels.tolist())
    total_train = len(train_labels)

    class_weights = {}
    for class_id, class_name in CLASS_NAMES.items():
        count = train_counts.get(class_id, 0)
        class_weights[class_name] = (
            round(total_train / (NUM_CLASSES * count), 6)
            if count else None
        )

    # Save duplicate details.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    duplicate_file = REPORT_DIR / "duplicate_images.csv"

    with duplicate_file.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "duplicate_group", "image_path", "patient_id",
                "class_name", "split", "cross_split_duplicate"
            ],
        )
        writer.writeheader()
        writer.writerows(duplicate_rows)

    # Save split integrity and class distribution.
    split_file = REPORT_DIR / "split_integrity.csv"

    with split_file.open("w", newline="") as file:
        fields = [
            "split", "image_count", "patient_count",
            "meningioma", "glioma", "pituitary"
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for split_name, indices in splits.items():
            split_counts = Counter(labels[indices].tolist())
            writer.writerow({
                "split": split_name,
                "image_count": len(indices),
                "patient_count": len(split_patients[split_name]),
                "meningioma": split_counts.get(0, 0),
                "glioma": split_counts.get(1, 0),
                "pituitary": split_counts.get(2, 0),
            })

    # Save class weights.
    weights_file = REPORT_DIR / "train_class_weights.json"
    weights_file.write_text(json.dumps({
        "method": "inverse_frequency",
        "formula": "N / (number_of_classes * class_count)",
        "calculated_from": "training split only",
        "weights": class_weights,
    }, indent=2))

    cross_split_duplicates = sum(
        1 for group in duplicate_groups
        if len({split_by_index[x["index"]] for x in group}) > 1
    )

    report = [
        "# Dataset Integrity Audit",
        "",
        f"- Images scanned: {len(records)}",
        f"- Unique patients: {len(set(patient_ids))}",
        f"- Exact duplicate groups: {len(duplicate_groups)}",
        f"- Images belonging to duplicate groups: {len(duplicate_rows)}",
        f"- Duplicate groups spanning multiple splits: {cross_split_duplicates}",
        "",
        "## Patient-level split verification",
        "",
        "| Split pair | Overlapping patients | Status |",
        "|---|---:|---|",
    ]

    for result in overlap_results:
        status = "PASS" if result["overlap_count"] == 0 else "FAIL"
        report.append(
            f"| {result['split_1']} / {result['split_2']} "
            f"| {result['overlap_count']} | {status} |"
        )

    report += [
        "",
        "## Split distribution",
        "",
        "| Split | Images | Patients | Meningioma | Glioma | Pituitary |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for split_name, indices in splits.items():
        counts = Counter(labels[indices].tolist())
        report.append(
            f"| {split_name} | {len(indices)} "
            f"| {len(split_patients[split_name])} "
            f"| {counts.get(0, 0)} | {counts.get(1, 0)} "
            f"| {counts.get(2, 0)} |"
        )

    report += [
        "",
        "## Training class weights",
        "",
        "| Class | Training images | Weight |",
        "|---|---:|---:|",
    ]

    for class_id, class_name in CLASS_NAMES.items():
        report.append(
            f"| {class_name} | {train_counts.get(class_id, 0)} "
            f"| {class_weights[class_name]} |"
        )

    report += [
        "",
        "## Duplicate interpretation",
        "",
        "Duplicate detection uses SHA-256 on the float32 pixel array "
        "and its dimensions. It identifies exact pixel-content matches; "
        "it does not identify visually similar or near-duplicate images.",
        "",
        "Review duplicate groups before removing any samples. "
        "The audit does not delete or modify raw files.",
        "",
        "## Class imbalance mitigation",
        "",
        "Use the training-only inverse-frequency class weights with "
        "weighted cross-entropy. Do not calculate weights from validation "
        "or test labels.",
        "",
        "## Generated files",
        "",
        "- `duplicate_images.csv`",
        "- `split_integrity.csv`",
        "- `train_class_weights.json`",
    ]

    report_file = REPORT_DIR / "dataset_integrity_report.md"
    report_file.write_text("\n".join(report) + "\n")

    print("\nINTEGRITY AUDIT COMPLETE")
    print("Images scanned:", len(records))
    print("Unique patients:", len(set(patient_ids)))
    print("Exact duplicate groups:", len(duplicate_groups))
    print("Cross-split duplicate groups:", cross_split_duplicates)

    for result in overlap_results:
        print(
            f"Patient overlap {result['split_1']} / "
            f"{result['split_2']}: {result['overlap_count']}"
        )

    print("\nTraining class weights:", class_weights)
    print("\nReports saved:")
    print(report_file)
    print(duplicate_file)
    print(split_file)
    print(weights_file)


if __name__ == "__main__":
    main()
