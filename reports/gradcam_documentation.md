# Grad-CAM Visualization

## Overview

This project uses Gradient-weighted Class Activation Mapping (Grad-CAM)
to visualize image regions that contribute to ResNet50 classification
scores for brain tumor MRI images.

The implementation targets the final ResNet50 convolutional block:
`model.layer4[-1]`.

## Model and preprocessing

- Architecture: ResNet50
- Input dimensions: 224 x 224
- Input channels: 3 (grayscale MRI replicated across channels)
- Normalization: ImageNet mean and standard deviation
- Checkpoint: `models/resnet50_best.pth`
- Classes:
  - 0: Meningioma
  - 1: Glioma
  - 2: Pituitary

## Prepare the data

The raw dataset is not included in the repository. Place the dataset
under `data/raw/brain_tumor_dataset/`, then run:

```bash
python scripts/prepare_gradcam_data.py
```

This creates patient-level training, validation, and test splits under
`data/processed/`.

## Train the model

```bash
python -m src.modeling.train
```

The best validation checkpoint is saved to:

`models/resnet50_best.pth`

## Generate Grad-CAM visualizations

```bash
python scripts/generate_gradcam.py
```

The script selects one test image from each available ground-truth
class and generates:

- `reports/figures/gradcam_meningioma.png`
- `reports/figures/gradcam_glioma.png`
- `reports/figures/gradcam_pituitary.png`
- `reports/figures/gradcam_examples.png`

Each visualization displays the original MRI and its Grad-CAM overlay,
along with the true class, predicted class, and prediction confidence.

## Run tests

```bash
python -m pytest tests/test_gradcam.py -q
```

## Interpretation

Grad-CAM highlights image regions that influence the model's score for
the selected class. It is an exploratory model-interpretability
visualization, not a tumor segmentation mask, clinical explanation,
or diagnostic result. Highlighted regions should not be interpreted
as proof that the model has learned medically meaningful features.
