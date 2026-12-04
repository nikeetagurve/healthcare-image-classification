
"""
ResNet50 Test Evaluation
Brain Tumor MRI Classification
"""

import json
from pathlib import Path

import numpy as np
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
    """Load the untouched test split."""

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

    return BrainTumorDataset(image_paths, test_labels)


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

    # Load best trained checkpoint.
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

    test_dataset = prepare_test_dataset(project_root)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    all_predictions = []
    all_labels = []

    # Evaluate without calculating gradients.
    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    # Calculate evaluation metrics.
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

    # Save evaluation results.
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
    }

    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)

    output_path = reports_dir / "resnet50_test_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation results saved:", output_path)


if __name__ == "__main__":
    main()
