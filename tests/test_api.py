
"""Tests for the Brain Tumor Classification API."""

import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import src.api as api
from src.modeling.predict import BrainTumorPredictor


class FakePredictor:
    """Mock predictor to avoid loading the real model during API tests."""

    def predict(self, image_bytes):
        return {
            "prediction": "Glioma",
            "predicted_class_index": 1,
            "confidence": 0.98,
            "probabilities": {
                "Meningioma": 0.01,
                "Glioma": 0.98,
                "Pituitary": 0.01,
            },
            "heatmap": base64.b64encode(b"fake-heatmap").decode("utf-8"),
            "overlay": base64.b64encode(b"fake-overlay").decode("utf-8"),
            "device": "cpu",
        }


@pytest.fixture
def client(monkeypatch):
    """Create a test client with a mocked prediction model."""

    monkeypatch.setattr(api, "BrainTumorPredictor", FakePredictor)

    with TestClient(api.app) as test_client:
        yield test_client


def create_test_image():
    """Create a small valid PNG image for upload tests."""

    image = Image.new("L", (100, 100), color=128)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer.getvalue()


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["model"] == "ResNet50"
    assert response.json()["classes"] == [
        "Meningioma",
        "Glioma",
        "Pituitary",
    ]


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_valid_image(client):
    image_bytes = create_test_image()

    response = client.post(
        "/predict",
        files={
            "file": (
                "test_mri.png",
                image_bytes,
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "Glioma"
    assert result["predicted_class_index"] == 1
    assert result["confidence"] == 0.98

    assert set(result["probabilities"].keys()) == {
        "Meningioma",
        "Glioma",
        "Pituitary",
    }

    assert base64.b64decode(result["heatmap"]) == b"fake-heatmap"
    assert base64.b64decode(result["overlay"]) == b"fake-overlay"


def test_predict_unsupported_file_type(client):
    response = client.post(
        "/predict",
        files={
            "file": (
                "document.txt",
                b"sample text",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415


def test_predict_empty_image(client):
    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_preprocess_invalid_image():
    with pytest.raises(ValueError, match="valid image"):
        BrainTumorPredictor.preprocess_image(b"not-an-image")
