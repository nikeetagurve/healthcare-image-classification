
"""Integration test using the real ResNet50 checkpoint and MRI data."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.modeling.predict import BrainTumorPredictor
from src.modeling.resnet50 import CLASS_NAMES


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = ROOT / "models" / "resnet50_best.pth"

TEST_IMAGE_PATH = (
    ROOT / "data" / "processed" / "test" / "images" / "image_0001.npy"
)


@pytest.mark.skipif(
    not CHECKPOINT_PATH.is_file() or not TEST_IMAGE_PATH.is_file(),
    reason="Real model checkpoint or test image is unavailable.",
)
def test_real_model_end_to_end_prediction():
    """Test real checkpoint loading, MRI preprocessing and Grad-CAM."""

    # Load the actual trained ResNet50 checkpoint.
    predictor = BrainTumorPredictor(CHECKPOINT_PATH)

    assert predictor.model.training is False

    # Load an actual processed MRI test image.
    original_image = np.load(TEST_IMAGE_PATH)

    assert original_image.shape == (224, 224)
    assert original_image.dtype == np.float32
    assert np.isfinite(original_image).all()

    # Convert the MRI array into PNG bytes accepted by predict().
    image_uint8 = np.clip(
        original_image * 255,
        0,
        255,
    ).astype(np.uint8)

    buffer = BytesIO()
    Image.fromarray(image_uint8).save(buffer, format="PNG")

    # Run the complete real inference pipeline.
    result = predictor.predict(buffer.getvalue())

    # Validate prediction.
    assert result["prediction"] in CLASS_NAMES
    assert result["predicted_class_index"] in range(len(CLASS_NAMES))

    # Validate confidence and class probabilities.
    assert 0.0 <= result["confidence"] <= 1.0

    probabilities = result["probabilities"]

    assert set(probabilities.keys()) == set(CLASS_NAMES)
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    # Validate actual generated Grad-CAM PNG images.
    for key in ("heatmap", "overlay"):
        image_bytes = base64.b64decode(result[key])

        assert image_bytes.startswith(b"\x89PNG")

        with Image.open(BytesIO(image_bytes)) as visualization:
            visualization.verify()

    assert result["device"] in {"cpu", "cuda"}
