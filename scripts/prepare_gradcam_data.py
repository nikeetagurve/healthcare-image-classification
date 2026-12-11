"""Prepare patient-level MRI splits for model training and Grad-CAM."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_dataset
from src.features import create_patient_splits, save_processed_dataset


def main():
    raw_dir = ROOT / "data" / "raw" / "brain_tumor_dataset"
    output_dir = ROOT / "data" / "processed"

    print("Loading raw MRI dataset...")
    dataset = load_dataset(raw_dir)

    print("Valid samples:", len(dataset["images"]))
    print("Invalid samples:", len(dataset["errors"]))

    if dataset["errors"]:
        for path, error in dataset["errors"][:10]:
            print("Invalid:", path, error)

    print("Creating patient-level splits...")
    splits = create_patient_splits(
        dataset["patient_ids"],
        dataset["labels"],
    )

    for name, indices in splits.items():
        print(f"{name}: {len(indices)} images")

    print("Preprocessing MRI images and masks...")
    save_processed_dataset(dataset, splits, output_dir=output_dir)

    print("Processed dataset saved to:", output_dir)


if __name__ == "__main__":
    main()
