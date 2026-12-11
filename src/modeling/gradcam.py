"""Grad-CAM utilities for ResNet50 brain tumor classification."""

import torch
import torch.nn.functional as F


def generate_gradcam(model, input_tensor, target_layer, target_class=None):
    """Generate a normalized Grad-CAM heatmap for one input image.

    Args:
        model: A classification model.
        input_tensor: One image with shape (1, 3, H, W).
        target_layer: Convolutional layer used to calculate Grad-CAM.
        target_class: Class index to explain. Defaults to predicted class.

    Returns:
        heatmap: NumPy array normalized to [0, 1].
        predicted_class: Predicted class index.
        probabilities: Class probabilities as a NumPy array.
    """
    import numpy as np

    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("input_tensor must have shape (1, 3, H, W).")

    activations = []
    gradients = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        # Required because the pretrained backbone may be frozen.
        input_tensor = input_tensor.detach().clone().requires_grad_(True)

        with torch.enable_grad():
            logits = model(input_tensor)
            probabilities_tensor = torch.softmax(logits, dim=1)

            predicted_class = int(logits.argmax(dim=1).item())
            class_index = (
                predicted_class if target_class is None else int(target_class)
            )

            if not 0 <= class_index < logits.shape[1]:
                raise ValueError("target_class is outside the model output range.")

            logits[0, class_index].backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM could not capture activations or gradients.")

        activation = activations[0].detach()
        gradient = gradients[0].detach()

        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))

        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]
        cam_min = cam.min()
        cam_max = cam.max()

        if (cam_max - cam_min).item() > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        heatmap = cam.cpu().numpy().astype(np.float32)
        probabilities = probabilities_tensor[0].detach().cpu().numpy()

        return heatmap, predicted_class, probabilities

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
