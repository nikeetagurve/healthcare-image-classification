"""Tests for dataset integrity and class imbalance utilities."""

import numpy as np
import pytest
import torch

from src.features import create_patient_splits
from src.imbalance import load_class_weights
from scripts.check_dataset_integrity import image_hash


def test_exact_duplicate_images_have_same_hash():
    image = np.arange(100, dtype=np.float32).reshape(10, 10)

    assert image_hash(image) == image_hash(image.copy())


def test_different_images_have_different_hashes():
    image_a = np.zeros((10, 10), dtype=np.float32)
    image_b = np.ones((10, 10), dtype=np.float32)

    assert image_hash(image_a) != image_hash(image_b)


def test_patient_splits_have_no_overlap():
    patient_ids = []
    labels = []

    for patient in range(30):
        label = patient % 3

        # Two images from each patient.
        patient_ids.extend([f"P{patient:03d}"] * 2)
        labels.extend([label] * 2)

    patient_ids = np.array(patient_ids)
    labels = np.array(labels)

    splits = create_patient_splits(patient_ids, labels)

    patient_sets = {
        name: set(patient_ids[indices])
        for name, indices in splits.items()
    }

    assert patient_sets["train"].isdisjoint(patient_sets["validation"])
    assert patient_sets["train"].isdisjoint(patient_sets["test"])
    assert patient_sets["validation"].isdisjoint(patient_sets["test"])

    combined = set().union(*patient_sets.values())
    assert combined == set(patient_ids)


def test_class_weights_follow_model_class_order(tmp_path):
    weights_file = tmp_path / "weights.json"
    weights_file.write_text(
        '{"weights": {"Glioma": 0.72, '
        '"Meningioma": 1.42, "Pituitary": 1.09}}'
    )

    result = load_class_weights(
        weights_file,
        ["Meningioma", "Glioma", "Pituitary"],
        torch.device("cpu"),
    )

    assert torch.allclose(
        result,
        torch.tensor([1.42, 0.72, 1.09]),
    )


def test_invalid_class_weights_are_rejected(tmp_path):
    weights_file = tmp_path / "weights.json"
    weights_file.write_text(
        '{"weights": {"Meningioma": 0, '
        '"Glioma": 1, "Pituitary": 1}}'
    )

    with pytest.raises(ValueError):
        load_class_weights(
            weights_file,
            ["Meningioma", "Glioma", "Pituitary"],
            torch.device("cpu"),
        )
