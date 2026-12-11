"""Tests for Grad-CAM generation."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.modeling.gradcam import generate_gradcam


class TinyCNN(nn.Module):
    """Small CNN used to test Grad-CAM without loading ResNet50."""

    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(8, 3)

    def forward(self, x):
        x = torch.relu(self.features(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def test_generate_gradcam_returns_valid_heatmap():
    model = TinyCNN()
    image = torch.randn(1, 3, 32, 32)

    heatmap, predicted_class, probabilities = generate_gradcam(
        model=model,
        input_tensor=image,
        target_layer=model.features,
    )

    assert heatmap.shape == (32, 32)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0

    assert predicted_class in range(3)
    assert probabilities.shape == (3,)
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1.0)


def test_generate_gradcam_supports_explicit_target_class():
    model = TinyCNN()
    image = torch.randn(1, 3, 32, 32)

    heatmap, predicted_class, probabilities = generate_gradcam(
        model=model,
        input_tensor=image,
        target_layer=model.features,
        target_class=1,
    )

    assert heatmap.shape == (32, 32)
    assert predicted_class in range(3)
    assert probabilities.shape == (3,)


def test_generate_gradcam_rejects_batch_size_greater_than_one():
    model = TinyCNN()
    images = torch.randn(2, 3, 32, 32)

    with pytest.raises(ValueError, match="shape"):
        generate_gradcam(
            model=model,
            input_tensor=images,
            target_layer=model.features,
        )
