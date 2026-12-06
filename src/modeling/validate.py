
"""
ResNet50 Test Evaluation and Error Analysis
Brain Tumor MRI Classification
"""

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.dataset import load_dataset
from src.features import create_patient_splits
from src.modeling.train import BrainTumorDataset
from src.modeling.resnet50 import (
    create_resnet50,
    NUM_CLASSES,
    CLASS_NAMES,
)


BATCH_SIZE = 4


def prepare_test_dataset(project_root):
    """Load test images and preserve their original file mapping."""

    data = load_dataset(
        project_root / "data" / "raw" / "brain_tumor_dataset"
    )

    splits = create_patient_splits(
        data["patient_ids"],
        data["labels"],
    )

    test_indices = splits["test"]

    processed_dir = project_root / "data" / "processed" / "test"

    image_paths = [
        processed_dir / "images" / f"image_{index:04d}.npy"
        for index in test_indices
    ]

    missing = [path for path in image_paths if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} test images are missing."
        )

    test_labels = data["labels"][test_indices]

    dataset = BrainTumorDataset(image_paths, test_labels)

    metadata = []

    for index, image_path in zip(test_indices, image_paths):
        metadata.append({
            "dataset_index": int(index),
            "source_file": Path(data["files"][index]).name,
            "processed_image": str(image_path.relative_to(project_root)),
        })

    return dataset, metadata


def main():

    project_root = Path(__file__).resolve().parents[2]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    checkpoint_path = project_root / "models" / "resnet50_best.pth"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model = create_resnet50(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    test_dataset, metadata = prepare_test_dataset(project_root)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    all_predictions = []
    all_labels = []
    all_probabilities = []

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probabilities.extend(probabilities.cpu().tolist())

    # Standard evaluation metrics.
    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    # Per-class false positives and false negatives.
    error_summary = {}

    for class_id, class_name in enumerate(CLASS_NAMES):

        false_negatives = int(
            matrix[class_id, :].sum() - matrix[class_id, class_id]
        )

        false_positives = int(
            matrix[:, class_id].sum() - matrix[class_id, class_id]
        )

        true_positives = int(matrix[class_id, class_id])

        error_summary[class_name] = {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }

    # Individual prediction records.
    prediction_records = []
    misclassified_examples = []

    for i, (actual, predicted, probabilities) in enumerate(
        zip(all_labels, all_predictions, all_probabilities)
    ):

        predicted_confidence = float(probabilities[predicted])

        record = {
            **metadata[i],
            "actual_label": int(actual),
            "actual_class": CLASS_NAMES[actual],
            "predicted_label": int(predicted),
            "predicted_class": CLASS_NAMES[predicted],
            "prediction_confidence": round(predicted_confidence, 6),
            "class_probabilities": {
                CLASS_NAMES[class_id]: round(float(probabilities[class_id]), 6)
                for class_id in range(NUM_CLASSES)
            },
            "correct": actual == predicted,
        }

        prediction_records.append(record)

        if actual != predicted:
            misclassified_examples.append(record)

    # Print results.
    print("\n========== TEST RESULTS ==========")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Test samples:", len(all_labels))
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(matrix)

    print("\n========== FALSE POSITIVE / NEGATIVE ANALYSIS ==========")

    for class_name, counts in error_summary.items():
        print(
            f"{class_name}: "
            f"FP={counts['false_positives']}, "
            f"FN={counts['false_negatives']}"
        )

    print("\nTotal misclassified images:", len(misclassified_examples))

    # Save regular evaluation results.
    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)

    results = {
        "model": "ResNet50 Transfer Learning",
        "checkpoint_epoch": checkpoint["epoch"],
        "test_samples": len(all_labels),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1_score": f1,
        "class_names": CLASS_NAMES,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "error_summary": error_summary,
    }

    evaluation_path = reports_dir / "resnet50_test_evaluation.json"

    with open(evaluation_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Save all individual predictions and errors.
    error_analysis = {
        "model": "ResNet50 Transfer Learning",
        "checkpoint_epoch": checkpoint["epoch"],
        "total_test_images": len(all_labels),
        "total_misclassified": len(misclassified_examples),
        "class_wise_errors": error_summary,
        "misclassified_examples": misclassified_examples,
        "all_predictions": prediction_records,
    }

    error_path = reports_dir / "resnet50_error_analysis.json"

    with open(error_path, "w", encoding="utf-8") as file:
        json.dump(error_analysis, file, indent=4)

    # Save a CSV for convenient inspection.
    csv_path = reports_dir / "resnet50_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        fieldnames = [
            "dataset_index",
            "source_file",
            "processed_image",
            "actual_class",
            "predicted_class",
            "prediction_confidence",
            "correct",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for record in prediction_records:
            writer.writerow({
                key: record[key]
                for key in fieldnames
            })

    print("\nSaved evaluation:", evaluation_path)
    print("Saved error analysis:", error_path)
    print("Saved prediction CSV:", csv_path)


if __name__ == "__main__":
    main()
