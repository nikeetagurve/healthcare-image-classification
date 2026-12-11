"""Generate Grad-CAM visualizations for representative test MRI predictions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.augmentation import get_eval_transform
from src.dataset import load_dataset
from src.features import create_patient_splits
from src.modeling.gradcam import generate_gradcam
from src.modeling.resnet50 import (
    CLASS_NAMES,
    INPUT_SIZE,
    NUM_CLASSES,
    create_resnet50,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = ROOT / "models" / "resnet50_best.pth"
    processed_dir = ROOT / "data" / "processed" / "test" / "images"
    output_dir = ROOT / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print("Loading best ResNet50 checkpoint...")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = create_resnet50(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Loading test split metadata...")
    dataset = load_dataset(ROOT / "data" / "raw" / "brain_tumor_dataset")
    splits = create_patient_splits(
        dataset["patient_ids"],
        dataset["labels"],
    )
    test_indices = splits["test"]

    transform = get_eval_transform()
    target_layer = model.layer4[-1]

    selected = []

    for class_index, class_name in enumerate(CLASS_NAMES):
        candidates = [
            int(index)
            for index in test_indices
            if int(dataset["labels"][index]) == class_index
        ]

        if not candidates:
            print(f"WARNING: No test sample found for {class_name}.")
            continue

        # Select the first test sample belonging to this true class.
        sample_index = candidates[0]
        image_path = processed_dir / f"image_{sample_index:04d}.npy"

        if not image_path.exists():
            raise FileNotFoundError(f"Test image not found: {image_path}")

        original_image = np.load(image_path).astype(np.float32)

        if original_image.shape != (INPUT_SIZE, INPUT_SIZE):
            raise ValueError(
                f"Unexpected image shape {original_image.shape}: {image_path}"
            )

        image_tensor = torch.from_numpy(
            np.stack([original_image] * 3, axis=0)
        ).float()

        image_tensor = transform(image_tensor).unsqueeze(0).to(device)

        heatmap, predicted_class, probabilities = generate_gradcam(
            model=model,
            input_tensor=image_tensor,
            target_layer=target_layer,
        )

        confidence = float(probabilities[predicted_class])
        prediction_name = CLASS_NAMES[predicted_class]

        print(
            f"{class_name}: predicted={prediction_name}, "
            f"confidence={confidence:.4f}"
        )

        # Save individual visualization.
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))

        axes[0].imshow(original_image, cmap="gray")
        axes[0].set_title(f"Original MRI\nTrue: {class_name}")
        axes[0].axis("off")

        axes[1].imshow(original_image, cmap="gray")
        axes[1].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1].set_title(
            f"Grad-CAM\nPredicted: {prediction_name} ({confidence:.1%})"
        )
        axes[1].axis("off")

        fig.tight_layout()
        individual_path = output_dir / f"gradcam_{class_name.lower().replace(' ', '_')}.png"
        fig.savefig(individual_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        selected.append(
            (class_name, original_image, heatmap, prediction_name, confidence)
        )

    if not selected:
        raise RuntimeError("No Grad-CAM examples were generated.")

    # Save combined comparison figure.
    fig, axes = plt.subplots(len(selected), 2, figsize=(10, 4 * len(selected)))

    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (true_name, original, heatmap, predicted, confidence) in enumerate(selected):
        axes[row, 0].imshow(original, cmap="gray")
        axes[row, 0].set_title(f"Original MRI — True: {true_name}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(original, cmap="gray")
        axes[row, 1].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[row, 1].set_title(
            f"Grad-CAM — Predicted: {predicted} ({confidence:.1%})"
        )
        axes[row, 1].axis("off")

    fig.suptitle("ResNet50 Grad-CAM — Representative Test Predictions", fontsize=14)
    fig.tight_layout()

    combined_path = output_dir / "gradcam_examples.png"
    fig.savefig(combined_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\nGrad-CAM generation completed.")
    print("Combined figure:", combined_path)
    print("Individual figures:", output_dir / "gradcam_*.png")


if __name__ == "__main__":
    main()
