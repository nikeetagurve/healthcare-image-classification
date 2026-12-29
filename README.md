# Brain Tumor MRI Classification

A deep learning project for classifying brain tumor MRI images into three categories using ResNet50 transfer learning. The project includes dataset inspection, patient-level splitting, preprocessing, augmentation, class-imbalance handling, model training, evaluation, MLflow experiment tracking, and Grad-CAM visualizations.

> **Research and educational project only.** This model is not intended for clinical diagnosis or medical decision-making.

## 🚀 Live Dashboard — NeuroScan AI

🔗 **[Click Here to Open NeuroScan AI](https://neuroscan-ai10.streamlit.app)**

Explore the live AI-powered brain tumor classification dashboard.

### ✨ Features
- Upload Brain MRI images.
- AI-powered tumor classification using ResNet50.
- Classification into Glioma, Meningioma, and Pituitary tumors.
- Confidence score and class-wise probability visualization.
- Grad-CAM heatmaps for explainable AI predictions.
- Downloadable prediction reports.
- Interactive Streamlit interface.

**Tech Stack:** Python, PyTorch, ResNet50, Streamlit, OpenCV, Grad-CAM.

> **Disclaimer:** This application is developed for academic and research purposes only. It is not intended for clinical diagnosis or medical decision-making.

---

## Application Screenshots
<img width="1453" height="831" alt="Screenshot 2026-12-29 at 1 23 46 PM" src="https://github.com/user-attachments/assets/2ead0f9a-b5e4-471f-a58a-dbf13dc85a81" />


### Dashboard Overview
<img width="1450" height="822" alt="Screenshot 2026-12-29 at 1 23 55 PM" src="https://github.com/user-attachments/assets/692fc790-7d70-4655-bf5c-8320eb928c37" />


### MRI Upload & Analysis Interface
<img width="1439" height="813" alt="Screenshot 2026-12-29 at 1 24 09 PM" src="https://github.com/user-attachments/assets/efca99da-ded7-4c81-b095-5984bb656886" />
<img width="1391" height="723" alt="Screenshot 2026-12-29 at 1 50 15 PM" src="https://github.com/user-attachments/assets/4c3e3fa0-48f8-4d64-8312-4c68e7a82722" />
<img width="1397" height="721" alt="Screenshot 2026-12-29 at 1 50 06 PM" src="https://github.com/user-attachments/assets/7eb499e6-2005-4f6c-a1a9-b5e3392ee47d" />
<img width="1397" height="674" alt="Screenshot 2026-12-29 at 1 49 55 PM" src="https://github.com/user-attachments/assets/027ba3dc-3cb0-4e9f-9acb-d79648c29402" />


## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset](#dataset)
- [Class Distribution](#class-distribution)
- [Repository Structure](#repository-structure)
- [Environment and Installation](#environment-and-installation)
- [Reproducing the Workflow](#reproducing-the-workflow)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results and Metrics](#results-and-metrics)
- [Grad-CAM Explainability](#grad-cam-explainability)
- [Evaluation and Error Analysis](#evaluation-and-error-analysis)
- [Experiment Tracking with MLflow](#experiment-tracking-with-mlflow)
- [API and Inference Status](#api-and-inference-status)
- [Tests](#tests)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Dataset Attribution](#dataset-attribution)

## Live Demo — NeuroScan AI

**[Open the NeuroScan AI dashboard](https://neuroscan-ai10.streamlit.app)**

The Streamlit dashboard provides MRI image upload, tumor-class predictions for Meningioma, Glioma and Pituitary, and Grad-CAM visualizations. It is intended for research and educational use only, not clinical diagnosis. The dataset does not include a healthy class, so the model cannot determine whether an image is tumor-free.

## Problem Statement

Brain tumor classification from MRI images is an image-classification problem in which a model learns to distinguish between different tumor categories.

This project uses transfer learning with a pretrained ResNet50 convolutional neural network to classify MRI slices into:

1. Meningioma
2. Glioma
3. Pituitary tumor

The project also investigates dataset quality, class imbalance, patient-level data leakage, model performance, classification errors, and visual explanations using Grad-CAM.

## Project Objectives

- Inspect and validate the MRI dataset.
- Understand class distribution and image dimensions.
- Split data at the patient level to reduce data leakage.
- Preprocess MRI images into a consistent input format.
- Apply training-only data augmentation.
- Handle class imbalance using class weights.
- Train and evaluate a ResNet50 transfer-learning model.
- Track experiments and metrics using MLflow.
- Analyze predictions and classification errors.
- Generate Grad-CAM visualizations to inspect model attention.

## Dataset

**Dataset:** Brain Tumor Dataset by Jun Cheng

- Source: [Figshare — Brain Tumor Dataset](https://doi.org/10.6084/m9.figshare.1512427)
- Modality: MRI
- Sequence: T1-weighted contrast-enhanced (T1-CE)
- Format: MATLAB `.mat` files
- Total images: 3,064
- Total patients: 233
- Original image dimensions: Mixed, including 512 × 512 and 256 × 256
- Annotations: Tumor masks and labels
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The dataset contains three tumor classes. It does not contain a healthy or no-tumor class.

### Dataset access

The dataset is not stored in this GitHub repository.

Download it from the official Figshare source and extract the MATLAB files into:

```text
data/
└── raw/
    └── brain_tumor_dataset/
        ├── ...
        └── *.mat
```

Keep the original dataset files locally. They are excluded from version control.

### Class Distribution

| Class | Label | Images | Patients |
|---|---:|---:|---:|
| Meningioma | 0 | 708 | 82 |
| Glioma | 1 | 1,426 | 89 |
| Pituitary tumor | 2 | 930 | 62 |
| **Total** | | **3,064** | **233** |

Glioma represents approximately 46.5% of the dataset, making class imbalance an important consideration during training.

### Patient-Level Data Splitting

Multiple MRI slices can belong to the same patient. Random image-level splitting can therefore place images from one patient in both training and testing data.

To reduce this leakage risk, the project uses stratified patient-level splitting.

| Split | Images | Percentage (approx.) |
|---|---:|---:|
| Training | 2,124 | 69.4% |
| Validation | 499 | 16.3% |
| Testing | 441 | 14.4% |
| **Total** | **3,064** | **100%** |

The split is generated using random state 42. Patient IDs are kept within a single split.

## Repository Structure

```text
healthcare-image-classification/
│
├── data/
│   ├── raw/
│   │   └── brain_tumor_dataset/
│   └── processed/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   ├── 1.0-initial-exploration.ipynb
│   └── 2.0-brain-tumor-eda.ipynb
│
├── reports/
│   ├── figures/
│   │   ├── gradcam_examples.png
│   │   ├── gradcam_glioma.png
│   │   ├── gradcam_meningioma.png
│   │   └── gradcam_pituitary.png
│   ├── dataset_inspection_report.md
│   ├── dataset_integrity_report.md
│   ├── gradcam_documentation.md
│   ├── mlflow_tracking.md
│   ├── resnet50_training_history.json
│   ├── resnet50_test_evaluation.json
│   ├── resnet50_error_analysis.json
│   └── resnet50_predictions.csv
│
├── scripts/
│   ├── check_dataset_integrity.py
│   ├── generate_gradcam.py
│   ├── inspect_dataset.py
│   ├── prepare_gradcam_data.py
│   └── visualize_augmentation.py
│
├── src/
│   ├── modeling/
│   │   ├── gradcam.py
│   │   ├── predict.py
│   │   ├── resnet50.py
│   │   ├── train.py
│   │   └── validate.py
│   ├── augmentation.py
│   ├── dataset.py
│   ├── features.py
│   ├── imbalance.py
│   └── tracking.py
│
├── tests/
│   ├── test_dataset_integrity.py
│   └── test_gradcam.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

Generated datasets, model checkpoints, and MLflow database files are excluded from Git.

## Environment and Installation

### Requirements

- Python 3.12 recommended
- PyTorch
- Torchvision
- NumPy
- h5py
- scikit-image
- scikit-learn
- SciPy
- Matplotlib
- tqdm
- MLflow

### 1. Clone the repository

```bash
git clone https://github.com/nikeetagurve/healthcare-image-classification.git
cd healthcare-image-classification
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

The checked-in `requirements.txt` includes CUDA-specific PyTorch wheel pins. Those pins are not suitable for a typical Mac CPU installation.

For a CPU-based macOS setup, install the general dependencies and PyTorch separately:

```bash
python -m pip install --upgrade pip

python -m pip install \
  numpy==1.26.4 \
  h5py==3.16.0 \
  scikit-image==0.26.0 \
  scikit-learn==1.6.1 \
  tqdm==4.67.1 \
  scipy==1.15.3 \
  tifffile==2025.5.10 \
  mlflow==3.18.0 \
  matplotlib
```

Install the PyTorch and Torchvision builds appropriate for your operating system and hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

For NVIDIA CUDA systems, select a compatible CUDA build. For macOS, use the supported macOS build.

Verify the installation:

```bash
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

> For an exact environment reproduction, record the Python, PyTorch, Torchvision, and dependency versions used on your machine. CUDA and CPU environments require different PyTorch builds.

## Reproducing the Workflow

Run the following commands from the repository root, after downloading and extracting the dataset.

### Step 1: Inspect the dataset

```bash
python scripts/inspect_dataset.py
```

This generates dataset inspection reports and visualizations.

### Step 2: Check dataset integrity

```bash
python scripts/check_dataset_integrity.py
```

This checks duplicate images, patient-level split integrity, and class imbalance, and generates the class-weight report.

### Step 3: Prepare processed data

```bash
python scripts/prepare_gradcam_data.py
```

This script:

- Loads the original MATLAB files.
- Extracts images, labels, masks, and patient IDs.
- Creates patient-level training, validation, and test splits.
- Resizes and normalizes images.
- Saves processed images and masks as NumPy arrays.

Processed data is written under `data/processed/`.

### Step 4: Train the model

```bash
python -m src.modeling.train
```

The training pipeline:

- Loads the processed training and validation data.
- Applies training augmentations.
- Uses class weights in the classification loss.
- Trains the ResNet50 classification head.
- Evaluates validation loss and accuracy after each epoch.
- Saves the best validation checkpoint.

The best checkpoint is saved as:

```text
models/resnet50_best.pth
```

### Step 5: Evaluate on the test set

```bash
python -m src.modeling.validate
```

This evaluates the saved best checkpoint on the held-out test set.

It generates:

- `reports/resnet50_test_evaluation.json`
- `reports/resnet50_error_analysis.json`
- `reports/resnet50_predictions.csv`

### Step 6: Generate Grad-CAM visualizations

```bash
python scripts/generate_gradcam.py
```

The resulting visualizations are saved under `reports/figures/`.

## Data Preprocessing

The preprocessing pipeline uses the following operations:

1. Load image, label, patient ID, and tumor mask from MATLAB files.
2. Validate image dimensions and finite values.
3. Resize images to 224 × 224.
4. Normalize image intensities.
5. Convert grayscale images into three-channel inputs for ResNet50.
6. Apply random rotation and brightness/contrast augmentation to training images only.
7. Normalize model inputs using ImageNet channel statistics.

The evaluation pipeline uses deterministic normalization without random augmentation.

### Class Imbalance

Class weights are calculated from the training split and used in the weighted cross-entropy loss.

This helps reduce the influence of the majority class during optimization.

## Model Architecture

**Architecture:** ResNet50 Transfer Learning

The model uses ImageNet-pretrained ResNet50 weights and replaces the original classification layer with a three-class output layer.

| Setting | Value |
|---|---|
| Architecture | ResNet50 |
| Input dimensions | 224 × 224 |
| Input channels | 3 |
| Output classes | 3 |
| Pretrained weights | ImageNet |
| Backbone | Frozen |
| Trainable component | Final fully connected layer |
| Loss function | Weighted Cross Entropy |
| Optimizer | Adam |

The model predicts one of the following classes:

```text
0 → Meningioma
1 → Glioma
2 → Pituitary
```

## Training Configuration

The recorded training configuration is:

| Parameter | Value |
|---|---:|
| Batch size | 4 |
| Epochs | 5 |
| Learning rate | 0.001 |
| Random seed | 42 |
| Optimizer | Adam |
| Loss | Weighted Cross Entropy |
| Device used for recorded run | CPU |

The best checkpoint is selected using validation loss rather than simply taking the final epoch.

## Results and Metrics

### Training and Validation

The recorded training run produced the following results:

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.7289 | 70.62% | 0.5259 | 82.16% |
| 2 | 0.5696 | 77.97% | 0.4897 | 81.16% |
| 3 | 0.4991 | 81.21% | 0.4256 | 83.57% |
| 4 | 0.4584 | 82.53% | **0.3990** | **84.57%** |
| 5 | 0.4411 | 83.80% | 0.4650 | 81.16% |

The best validation checkpoint was obtained at epoch 4.

### Held-Out Test Results

The saved test evaluation contains results for 441 test images using the best checkpoint.

| Metric | Result |
|---|---:|
| Test accuracy | **92.74%** |
| Macro precision | 93.49% |
| Macro recall | 91.34% |
| Macro F1-score | 92.24% |

### Per-Class Test Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Meningioma | 94.90% | 83.04% | 88.57% | 112 |
| Glioma | 90.63% | 97.60% | 93.98% | 208 |
| Pituitary | 94.96% | 93.39% | 94.17% | 121 |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

Class order: Meningioma, Glioma, Pituitary.

```text
                 Predicted
                 Men.  Gli.  Pit.
Actual Meningioma  93    14     5
Actual Glioma       4   203     1
Actual Pituitary    1     7   113
```

The model's test accuracy is reported separately from its validation accuracy. Results are specific to this dataset and split and should not be interpreted as evidence of clinical performance.

## Grad-CAM Explainability

The project implements Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize image regions that influence the model's class score.

The implementation uses the final ResNet50 convolutional block:

```python
model.layer4[-1]
```

Grad-CAM produces a heatmap that is overlaid on the original MRI image.

### Generate visualizations

After training the model and preparing the dataset:

```bash
python scripts/generate_gradcam.py
```

Generated files:

- `reports/figures/gradcam_meningioma.png`
- `reports/figures/gradcam_glioma.png`
- `reports/figures/gradcam_pituitary.png`
- `reports/figures/gradcam_examples.png`

### Example Visualizations

The following figures are generated by the project.

#### Combined Grad-CAM examples

![Grad-CAM examples](reports/figures/gradcam_examples.png)

#### Meningioma

![Meningioma Grad-CAM](reports/figures/gradcam_meningioma.png)

#### Glioma

![Glioma Grad-CAM](reports/figures/gradcam_glioma.png)

#### Pituitary

![Pituitary Grad-CAM](reports/figures/gradcam_pituitary.png)

Grad-CAM visualizations are exploratory model-interpretability tools. They are not tumor segmentation masks and do not establish that the model has learned medically meaningful features.

More details are available in [reports/gradcam_documentation.md](reports/gradcam_documentation.md).

## Evaluation and Error Analysis

The test evaluation script calculates:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix
- Per-class precision, recall, and F1-score
- False-positive and false-negative counts
- Individual prediction confidence

Generated evaluation artifacts:

```text
reports/
├── resnet50_test_evaluation.json
├── resnet50_error_analysis.json
└── resnet50_predictions.csv
```

These reports can be used to inspect correctly classified and misclassified samples.

## Experiment Tracking with MLflow

The project uses MLflow to track training experiments with a local SQLite backend.

Experiment name:

```text
Brain-Tumor-MRI-Classification
```

The tracking setup records:

- Model architecture
- Batch size and number of epochs
- Learning rate
- Random seed
- Optimizer and loss function
- Pretrained model configuration
- Backbone freezing configuration
- Class weights
- Training device
- Training and validation metrics
- Training history and model checkpoint artifacts

### Launch the MLflow dashboard

After running training:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

Open:

[http://127.0.0.1:5000](http://127.0.0.1:5000)

MLflow files are stored locally and excluded from Git.

More information: [reports/mlflow_tracking.md](reports/mlflow_tracking.md).

## API and Inference Status

**A REST API is not currently implemented in this repository.**

There are no FastAPI or Flask application routes, HTTP prediction endpoints, or API server startup commands in the current implementation.

The current supported workflows are:

- Model training through `src/modeling/train.py`.
- Held-out test evaluation through `src/modeling/validate.py`.
- Grad-CAM visualization through `scripts/generate_gradcam.py`.

The file `src/modeling/predict.py` is currently a placeholder and is not a supported standalone prediction interface.

An HTTP API can be added as a separate future component, with image upload validation, model loading, prediction responses, and appropriate error handling.

## Tests

Run the complete test suite:

```bash
python -m pytest -q
```

Run only Grad-CAM tests:

```bash
python -m pytest tests/test_gradcam.py -q
```

Compile the project Python files:

```bash
python -m compileall -q src scripts tests
```

Check patch formatting:

```bash
git diff --check
```

The implemented tests cover dataset integrity and Grad-CAM behavior.

## Reproducibility

For reproducible experiments:

- Use the same dataset version.
- Keep the original patient IDs.
- Use the configured random seed of 42.
- Use patient-level stratified splits.
- Apply augmentation only to training data.
- Use the recorded preprocessing and normalization settings.
- Keep the training configuration consistent.
- Evaluate using the held-out test split.
- Record package versions and hardware details.

The generated dataset, checkpoints, and MLflow database are not committed to the repository. To reproduce the results, download the dataset, prepare the processed files, and train the model using the commands above.

## Limitations

1. **Three-class scope:** The model only distinguishes Meningioma, Glioma, and Pituitary tumors.
2. **No healthy class:** The dataset does not contain healthy MRI images. The model cannot determine whether an image is tumor-free.
3. **Limited patient population:** The dataset contains 233 patients.
4. **Class imbalance:** The number of Glioma samples is higher than the other classes.
5. **Domain generalization:** The dataset uses T1-CE MRI images from two hospitals. Performance on other scanners, MRI sequences, or populations is unknown.
6. **Transfer learning:** The pretrained ResNet50 backbone is frozen and only the classification head is trained in the recorded experiment.
7. **Explainability limitations:** Grad-CAM highlights influential image regions but does not prove the model's reasoning is clinically valid.
8. **No deployed API:** The repository currently provides training and evaluation scripts, not a hosted prediction service.

This project is intended for research and educational experimentation and must not be used as a substitute for professional medical assessment.

## Dataset Attribution

The dataset is attributed to:

Cheng, Jun. (2017). *Brain tumor dataset*. Figshare.

https://doi.org/10.6084/m9.figshare.1512427

The dataset is distributed under the Creative Commons Attribution 4.0 International licence.

When redistributing or adapting the dataset, provide attribution to the original author, link to the source and licence, and indicate modifications.

## Acknowledgements

- Jun Cheng for the Brain Tumor MRI dataset.
- PyTorch and Torchvision for deep learning tools.
- MLflow for experiment tracking.
- The open-source scientific Python ecosystem.

---

**Repository:** [nikeetagurve/healthcare-image-classification](https://github.com/nikeetagurve/healthcare-image-classification)
