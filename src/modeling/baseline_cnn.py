
"""Baseline CNN with early stopping and learning-rate scheduling."""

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


# Training configuration
EPOCHS = 20
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
SCHEDULER_PATIENCE = 2
SCHEDULER_FACTOR = 0.5
MIN_LR = 0.000001
MIN_DELTA = 0.0001


class BaselineCNN(nn.Module):
    """Simple CNN for brain tumor classification."""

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
        return self.classifier(self.features(x))


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience=5, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience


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

    # Reduce learning rate when validation loss plateaus.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=MIN_LR,
    )

    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=MIN_DELTA,
    )

    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)

    reports_dir = project_root / "reports"
    reports_dir.mkdir(exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = None
    history = []
    stopped_early = False

    for epoch in range(EPOCHS):

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_accuracy = run_epoch(
            model, train_loader, criterion,
            device, optimizer
        )

        val_loss, val_accuracy = run_epoch(
            model, validation_loader, criterion, device
        )

        if not torch.isfinite(torch.tensor(val_loss)):
            raise RuntimeError("Non-finite validation loss detected.")

        scheduler.step(val_loss)

        updated_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": current_lr,
            "next_learning_rate": updated_lr,
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {current_lr:.8f}"
        )

        if updated_lr < current_lr:
            print(
                f"Learning rate reduced from "
                f"{current_lr:.8f} to {updated_lr:.8f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save({
                "architecture": "BaselineCNN",
                "model_state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "epoch": best_epoch,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
                "learning_rate": current_lr,
            }, model_dir / "baseline_cnn_best.pth")

            print("Best baseline checkpoint saved.")

        if early_stopping.step(val_loss):
            stopped_early = True
            print(f"Early stopping triggered at epoch {epoch + 1}.")
            break

    with open(
        reports_dir / "baseline_cnn_training_history.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(history, file, indent=4)

    summary = {
        "architecture": "BaselineCNN",
        "maximum_epochs": EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "initial_learning_rate": LEARNING_RATE,
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "scheduler_patience": SCHEDULER_PATIENCE,
        "scheduler_factor": SCHEDULER_FACTOR,
        "minimum_learning_rate": MIN_LR,
        "minimum_improvement": MIN_DELTA,
        "stopped_early": stopped_early,
    }

    with open(
        reports_dir / "baseline_cnn_optimization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nTraining completed.")
    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)
    print("Epochs completed:", len(history))
    print("Early stopping triggered:", stopped_early)


if __name__ == "__main__":
    main()
