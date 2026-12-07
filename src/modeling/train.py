
"""
ResNet50 Transfer Learning Training
Brain Tumor MRI Classification
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import mlflow
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.dataset import load_dataset
from src.augmentation import get_train_transform, get_eval_transform
from src.imbalance import load_class_weights
from src.tracking import configure_tracking
from src.features import create_patient_splits
from src.modeling.resnet50 import (
    create_resnet50,
    NUM_CLASSES,
    CLASS_NAMES,
    INPUT_SIZE,
)


# Configuration
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001
RANDOM_SEED = 42


class BrainTumorDataset(Dataset):
    """Load preprocessed MRI images and their labels."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = np.load(self.image_paths[index]).astype(np.float32)

        # Convert grayscale image to 3-channel RGB format.
        image = torch.from_numpy(image).unsqueeze(0).repeat(3, 1, 1)

        # Apply split-specific transforms.
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.labels[index], dtype=torch.long)

        return image, label


def prepare_datasets(project_root):
    """Reconstruct the existing patient-level splits."""

    data = load_dataset(project_root / "data" / "raw" / "brain_tumor_dataset")

    splits = create_patient_splits(
        data["patient_ids"],
        data["labels"],
    )

    processed_dir = project_root / "data" / "processed"

    datasets = {}

    for split_name in ("train", "validation"):
        indices = splits[split_name]

        image_paths = [
            processed_dir
            / split_name
            / "images"
            / f"image_{index:04d}.npy"
            for index in indices
        ]

        missing = [path for path in image_paths if not path.is_file()]

        if missing:
            raise FileNotFoundError(
                f"{len(missing)} processed images missing in {split_name}."
            )

        transform = (
            get_train_transform()
            if split_name == "train"
            else get_eval_transform()
        )

        datasets[split_name] = BrainTumorDataset(
            image_paths,
            data["labels"][indices],
            transform=transform,
        )

    return datasets


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training or validation epoch."""

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def main():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    project_root = Path(__file__).resolve().parents[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Device:", device)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    datasets = prepare_datasets(project_root)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = create_resnet50(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True,
    ).to(device)

    class_weights = load_class_weights(
        project_root / "reports" / "train_class_weights.json",
        CLASS_NAMES,
        device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("Class weights:", class_weights.detach().cpu().tolist())

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )

    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)

    best_val_loss = float("inf")
    history = []

    configure_tracking(project_root)

    with mlflow.start_run(run_name="resnet50-brain-tumor"):

        mlflow.log_params({
            "architecture": "ResNet50",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
            "optimizer": "Adam",
            "loss_function": "Weighted CrossEntropyLoss",
            "pretrained": True,
            "freeze_backbone": True,
            "class_weights": str(class_weights.detach().cpu().tolist()),
            "device": str(device),
        })

        for epoch in range(EPOCHS):
            train_loss, train_accuracy = run_epoch(
                model, train_loader, criterion, device, optimizer
            )

            val_loss, val_accuracy = run_epoch(
                model, validation_loader, criterion, device
            )

            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }

            history.append(record)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                },
                step=epoch + 1,
            )

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Acc: {train_accuracy:.4f} "
                f"Val Loss: {val_loss:.4f} "
                f"Val Acc: {val_accuracy:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                checkpoint = {
                    "architecture": "ResNet50",
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "input_size": INPUT_SIZE,
                    "pretrained": "ImageNet",
                    "freeze_backbone": True,
                    "class_weights": class_weights.detach().cpu().tolist(),
                    "epoch": epoch + 1,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                "learning_rate": optimizer.param_groups[0]["lr"],
                }

                torch.save(checkpoint, model_dir / "resnet50_best.pth")
                print("Best checkpoint saved.")

        reports_dir = project_root / "reports"
        reports_dir.mkdir(exist_ok=True)

        with open(
            reports_dir / "resnet50_training_history.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(history, file, indent=4)


        mlflow.log_artifact(
            str(reports_dir / "resnet50_training_history.json")
        )

        best_checkpoint = model_dir / "resnet50_best.pth"
        if best_checkpoint.exists():
            mlflow.log_artifact(str(best_checkpoint))

        print("MLflow run ID:", mlflow.active_run().info.run_id)
        print("MLflow tracking URI:", mlflow.get_tracking_uri())

    print("\nTraining completed.")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Training history saved in reports/resnet50_training_history.json")


if __name__ == "__main__":
    main()
