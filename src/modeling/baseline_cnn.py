
"""Baseline CNN for brain tumor MRI classification."""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.modeling.train import (
    prepare_datasets,
    run_epoch,
    BATCH_SIZE,
    RANDOM_SEED,
)
from src.modeling.resnet50 import NUM_CLASSES, CLASS_NAMES
from src.imbalance import load_class_weights


EPOCHS = 5
LEARNING_RATE = 0.001


class BaselineCNN(nn.Module):
    """Simple CNN for three-class MRI classification."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def main():
    torch.manual_seed(RANDOM_SEED)

    project_root = Path(__file__).resolve().parents[2]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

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

    model = BaselineCNN().to(device)

    class_weights = load_class_weights(
        project_root / "reports" / "train_class_weights.json",
        CLASS_NAMES,
        device,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)

    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)

    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion,
            device, optimizer
        )

        val_loss, val_accuracy = run_epoch(
            model, validation_loader, criterion, device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "architecture": "BaselineCNN",
                "model_state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "epoch": epoch + 1,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }, model_dir / "baseline_cnn_best.pth")

            print("Best baseline checkpoint saved.")

    with open(
        reports_dir / "baseline_cnn_training_history.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(history, file, indent=4)

    print("Baseline CNN training completed.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()
  
