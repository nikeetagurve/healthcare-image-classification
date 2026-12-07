"""Training and evaluation transforms for brain tumor MRI images."""

from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_augmentation_transform():
    """Return dynamic augmentations for training images only."""
    return transforms.Compose([
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10
        ),
    ])


def get_train_transform():
    """Apply random augmentation followed by normalization."""
    return transforms.Compose([
        get_augmentation_transform(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])


def get_eval_transform():
    """Deterministic transform for validation and test images."""
    return transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
