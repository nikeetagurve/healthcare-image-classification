
"""Prediction and Grad-CAM inference pipeline."""

from pathlib import Path
from io import BytesIO
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize

from src.augmentation import get_eval_transform
from src.modeling.gradcam import generate_gradcam
from src.modeling.resnet50 import (
    CLASS_NAMES,
    INPUT_SIZE,
    NUM_CLASSES,
    create_resnet50,
)


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT / "models" / "resnet50_best.pth"


class BrainTumorPredictor:
    """Load ResNet50 once and generate predictions with Grad-CAM."""

    def __init__(self, checkpoint_path=CHECKPOINT_PATH, model=None):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        if model is None:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )

            self.model = create_resnet50(
                num_classes=NUM_CLASSES,
                pretrained=False,
                freeze_backbone=False,
            )

            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
        else:
            self.model = model
            self.model.to(self.device)
        self.model.eval()

        self.transform = get_eval_transform()
        self.target_layer = self.model.layer4[-1]

    @staticmethod
    def preprocess_image(image_bytes):
        """Decode and preprocess an uploaded MRI image."""

        try:
            image = Image.open(BytesIO(image_bytes)).convert("L")
        except Exception as error:
            raise ValueError("Uploaded file is not a valid image.") from error

        image_array = np.asarray(image, dtype=np.float32)

        if image_array.size == 0:
            raise ValueError("Uploaded MRI image is empty.")

        resized = resize(
            image_array,
            (INPUT_SIZE, INPUT_SIZE),
            order=1,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)

        min_value = resized.min()
        max_value = resized.max()

        if max_value > min_value:
            normalized = (
                resized - min_value
            ) / (max_value - min_value)
        else:
            normalized = np.zeros_like(resized)

        return normalized.astype(np.float32)

    @staticmethod
    def encode_image(image_array):
        """Encode a Matplotlib visualization as Base64 PNG."""

        buffer = BytesIO()
        image_array.savefig(
            buffer,
            format="png",
            bbox_inches="tight",
            dpi=150,
        )
        buffer.seek(0)

        encoded = base64.b64encode(buffer.read()).decode("utf-8")
        buffer.close()

        return encoded

    def predict(self, image_bytes):
        """Return prediction, probabilities, heatmap and overlay."""

        original_image = self.preprocess_image(image_bytes)

        image_tensor = torch.from_numpy(
            np.stack([original_image] * 3, axis=0)
        ).float()

        image_tensor = self.transform(image_tensor)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        heatmap, predicted_class, probabilities = generate_gradcam(
            model=self.model,
            input_tensor=image_tensor,
            target_layer=self.target_layer,
        )

        prediction_name = CLASS_NAMES[predicted_class]
        confidence = float(probabilities[predicted_class])

        probability_dict = {
            CLASS_NAMES[index]: float(probabilities[index])
            for index in range(NUM_CLASSES)
        }

        # Standalone heatmap.
        heatmap_fig, heatmap_ax = plt.subplots(figsize=(5, 5))
        heatmap_ax.imshow(heatmap, cmap="jet", vmin=0, vmax=1)
        heatmap_ax.axis("off")
        heatmap_base64 = self.encode_image(heatmap_fig)
        plt.close(heatmap_fig)

        # Original MRI with Grad-CAM overlay.
        overlay_fig, overlay_ax = plt.subplots(figsize=(5, 5))
        overlay_ax.imshow(original_image, cmap="gray")
        overlay_ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1,
        )
        overlay_ax.axis("off")
        overlay_base64 = self.encode_image(overlay_fig)
        plt.close(overlay_fig)

        return {
            "prediction": prediction_name,
            "predicted_class_index": int(predicted_class),
            "confidence": confidence,
            "probabilities": probability_dict,
            "heatmap": heatmap_base64,
            "overlay": overlay_base64,
            "device": str(self.device),
        }
