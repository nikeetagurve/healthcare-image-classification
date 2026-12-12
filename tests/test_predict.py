
"""Tests for the Brain Tumor prediction pipeline."""

import base64
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

import src.modeling.predict as predict_module
from src.augmentation import get_eval_transform
from src.modeling.predict import BrainTumorPredictor


def create_test_image():
    """Create a valid grayscale PNG image."""
    image = Image.new("L", (100, 80))
    pixels = np.arange(8000, dtype=np.uint8).reshape(80, 100)
    image.putdata(pixels.flatten().tolist())

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_preprocess_valid_image():
    image_bytes = create_test_image()

    result = BrainTumorPredictor.preprocess_image(image_bytes)

    assert result.shape == (224, 224)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert result.min() >= 0.0
    assert result.max() <= 1.0


def test_preprocess_constant_image():
    image = Image.new("L", (100, 100), color=128)

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    result = BrainTumorPredictor.preprocess_image(buffer.getvalue())

    assert result.shape == (224, 224)
    assert np.all(result == 0.0)


def test_model_loading(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    checkpoint_path.write_bytes(b"mock checkpoint")

    dummy_model = torch.nn.Module()
    dummy_model.layer4 = torch.nn.Sequential(torch.nn.Identity())

    def fake_torch_load(*args, **kwargs):
        return {"model_state_dict": {}}

    monkeypatch.setattr(
        predict_module.torch,
        "load",
        fake_torch_load,
    )

    monkeypatch.setattr(
        predict_module,
        "create_resnet50",
        lambda **kwargs: dummy_model,
    )

    predictor = BrainTumorPredictor(checkpoint_path)

    assert predictor.model is dummy_model
    assert predictor.model.training is False
    assert predictor.target_layer is dummy_model.layer4[-1]
    assert predictor.device.type in {"cpu", "cuda"}


def test_model_loading_missing_checkpoint(tmp_path):
    missing_path = tmp_path / "missing.pth"

    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        BrainTumorPredictor(missing_path)


def test_prediction_input_and_response(monkeypatch):
    predictor = BrainTumorPredictor.__new__(BrainTumorPredictor)

    predictor.device = torch.device("cpu")
    predictor.transform = get_eval_transform()
    predictor.model = object()
    predictor.target_layer = object()

    def fake_generate_gradcam(model, input_tensor, target_layer):
        assert input_tensor.shape == (1, 3, 224, 224)
        assert input_tensor.dtype == torch.float32
        assert input_tensor.device.type == "cpu"

        return (
            np.zeros((224, 224), dtype=np.float32),
            1,
            np.array([0.1, 0.8, 0.1], dtype=np.float32),
        )

    monkeypatch.setattr(
        predict_module,
        "generate_gradcam",
        fake_generate_gradcam,
    )

    result = predictor.predict(create_test_image())

    assert result["prediction"] == "Glioma"
    assert result["predicted_class_index"] == 1
    assert result["confidence"] == pytest.approx(0.8)

    assert result["probabilities"] == {
        "Meningioma": pytest.approx(0.1),
        "Glioma": pytest.approx(0.8),
        "Pituitary": pytest.approx(0.1),
    }

    assert base64.b64decode(result["heatmap"]).startswith(b"\x89PNG")
    assert base64.b64decode(result["overlay"]).startswith(b"\x89PNG")
    assert result["device"] == "cpu"
