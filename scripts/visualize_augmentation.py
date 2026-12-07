"""Visualize dynamic training augmentation on MRI samples."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_mat_file
from src.features import preprocess_image
from src.augmentation import get_augmentation_transform


def main():
    data_dir = ROOT / "data/raw/brain_tumor_dataset"

    files = sorted(
        p for p in data_dir.rglob("*.mat")
        if p.name.lower() != "cvind.mat"
    )[:3]

    if len(files) < 3:
        raise RuntimeError("At least three MRI files are required.")

    augmentation = get_augmentation_transform()

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))

    for row, file_path in enumerate(files):
        sample = load_mat_file(file_path)
        image = preprocess_image(sample["image"])

        tensor = torch.from_numpy(image).unsqueeze(0)

        axes[row, 0].imshow(image, cmap="gray")
        axes[row, 0].set_title("Original")

        for col in range(1, 4):
            augmented = augmentation(tensor.clone())
            axes[row, col].imshow(
                augmented.squeeze(0).numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[row, col].set_title(f"Augmented {col}")

        for axis in axes[row]:
            axis.axis("off")

    fig.suptitle("Dynamic MRI Training Augmentation")
    plt.tight_layout()

    output = ROOT / "reports/figures/augmentation_samples.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()

    print("Augmentation visualization saved:", output)


if __name__ == "__main__":
    main()
