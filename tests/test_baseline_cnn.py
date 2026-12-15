"""Tests for baseline CNN and training optimization."""

import torch
import torch.nn as nn

from src.modeling.baseline_cnn import (
    BaselineCNN,
    EarlyStopping,
)
from src.modeling.resnet50 import NUM_CLASSES


def test_model_output_shape():
    model = BaselineCNN()
    model.eval()

    images = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        outputs = model(images)

    assert outputs.shape == (2, NUM_CLASSES)


def test_model_output_is_finite():
    model = BaselineCNN()
    model.eval()

    with torch.no_grad():
        outputs = model(torch.randn(1, 3, 224, 224))

    assert torch.isfinite(outputs).all()


def test_backward_pass():
    model = BaselineCNN()

    images = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([0, 1])

    criterion = nn.CrossEntropyLoss()
    loss = criterion(model(images), labels)

    loss.backward()

    assert torch.isfinite(loss)
    assert model.features[0].weight.grad is not None


def test_early_stopping_improvement():
    stopper = EarlyStopping(patience=3)

    assert not stopper.step(1.0)
    assert not stopper.step(0.8)
    assert stopper.counter == 0


def test_early_stopping_trigger():
    stopper = EarlyStopping(patience=3)

    assert not stopper.step(1.0)
    assert not stopper.step(1.1)
    assert not stopper.step(1.2)
    assert stopper.step(1.3)


def test_early_stopping_reset():
    stopper = EarlyStopping(patience=3)

    stopper.step(1.0)
    stopper.step(1.1)
    stopper.step(0.8)

    assert stopper.counter == 0


def test_learning_rate_reduction():
    model = BaselineCNN()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    for loss in [1.0, 1.1, 1.2, 1.3]:
        scheduler.step(loss)

    assert abs(
        optimizer.param_groups[0]["lr"] - 0.0005
    ) < 1e-10
  
