"""
ResNet50 Transfer Learning Model
Brain Tumor MRI Classification

Classes:
0 - Meningioma
1 - Glioma
2 - Pituitary
"""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


# Project configuration
NUM_CLASSES = 3

CLASS_NAMES = [
    "Meningioma",
    "Glioma",
    "Pituitary"
]

INPUT_SIZE = 224


def create_resnet50(
    num_classes=NUM_CLASSES,
    pretrained=True,
    freeze_backbone=True
):
    """
    Create a ResNet50 model for brain tumor classification.

    Args:
        num_classes: Number of output classes.
        pretrained: Use ImageNet pretrained weights.
        freeze_backbone: Freeze pretrained layers initially.

    Returns:
        Modified ResNet50 model.
    """

    if num_classes < 1:
        raise ValueError("Number of classes must be positive.")

    # Load pretrained ResNet50
    weights = (
        ResNet50_Weights.DEFAULT
        if pretrained
        else None
    )

    model = resnet50(weights=weights)

    # Replace the original classification layer
    in_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    # Freeze pretrained backbone
    if freeze_backbone:

        for parameter in model.parameters():
            parameter.requires_grad = False

        # Train only the new classification head
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    return model


def main():

    # Select GPU when available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Create ResNet50
    model = create_resnet50(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True
    )

    model = model.to(device)

    # Count trainable parameters
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Architecture: ResNet50")
    print("Pretrained: ImageNet")
    print("Number of classes:", NUM_CLASSES)
    print("Trainable parameters:", trainable_parameters)
    print("Total parameters:", total_parameters)

    # Test model output
    dummy_input = torch.randn(
        1, 3, INPUT_SIZE, INPUT_SIZE
    ).to(device)

    model.eval()

    with torch.no_grad():
        output = model(dummy_input)

    print("Test output shape:", output.shape)

    # Save initial checkpoint
    project_root = Path(__file__).resolve().parents[2]

    model_dir = project_root / "models"
    model_dir.mkdir(exist_ok=True)

    checkpoint_path = model_dir / "resnet50_initial.pth"

    checkpoint = {
        "architecture": "ResNet50",
        "model_state_dict": {
            key: value.cpu()
            for key, value in model.state_dict().items()
        },
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "input_size": INPUT_SIZE,
        "pretrained": "ImageNet",
        "freeze_backbone": True
    }

    torch.save(checkpoint, checkpoint_path)

    print("\nInitial checkpoint saved:", checkpoint_path)


if __name__ == "__main__":
    main()