"""Utilities for handling class imbalance."""

import json
from pathlib import Path

import numpy as np
import torch


def load_class_weights(weights_path, class_names, device):
    """Load validated training-only class weights in model output order."""
    weights_path = Path(weights_path)

    with weights_path.open(encoding="utf-8") as file:
        data = json.load(file)

    saved_weights = data["weights"]

    if set(saved_weights) != set(class_names):
        raise ValueError("Saved class weights do not match model classes.")

    values = [saved_weights[name] for name in class_names]

    if not np.isfinite(values).all() or any(value <= 0 for value in values):
        raise ValueError("Class weights must be finite and positive.")

    return torch.tensor(values, dtype=torch.float32, device=device)
