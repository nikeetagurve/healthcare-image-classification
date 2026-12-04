# Week 2 – Transfer Learning Model Evaluation Checkpoint

## 1. Objective

Implement and evaluate a transfer-learning model for brain tumor MRI classification. Inspect training performance, validation performance and possible overfitting.

The intended task also included comparison with a baseline model. However, no baseline CNN implementation or baseline metrics were found in the repository during this checkpoint.

## 2. Model Architecture

**Model:** ResNet50 Transfer Learning

- Pretrained weights: ImageNet
- Number of output classes: 3
- Input size: 224 × 224
- Input channels: 3 (grayscale MRI images converted to three channels)
- Backbone: Frozen
- Trainable parameters: Final fully connected classification layer
- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001

### Classes

| Label | Class |
|---|---|
| 0 | Meningioma |
| 1 | Glioma |
| 2 | Pituitary |

## 3. Training Configuration

| Parameter | Value |
|---|---|
| Training device | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU memory | 4 GB |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| Batch size | 4 |
| Epochs | 5 |
| Random seed | 42 |

## 4. Training and Validation Results

| Epoch | Train Loss | Train Accuracy | Validation Loss | Validation Accuracy |
|---|---:|---:|---:|---:|
| 1 | 0.6788 | 72.13% | 0.4669 | 84.17% |
| 2 | 0.4998 | 80.41% | 0.4119 | 86.17% |
| 3 | 0.4340 | 83.66% | 0.4032 | 84.37% |
| 4 | 0.3763 | 86.02% | 0.3554 | 85.97% |
| 5 | 0.3608 | 86.86% | 0.3721 | 85.57% |

**Best checkpoint:** Epoch 4, selected using the lowest validation loss of 0.3554.

Note: Epoch 2 achieved the highest validation accuracy of 86.17%.

## 5. Test Evaluation Results

The best checkpoint was evaluated on the held-out test dataset containing 441 images.

| Metric | Score |
|---|---:|
| Accuracy | 92.74% |
| Macro Precision | 93.49% |
| Macro Recall | 91.34% |
| Macro F1-score | 92.24% |

### Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Meningioma | 0.95 | 0.83 | 0.89 | 112 |
| Glioma | 0.91 | 0.98 | 0.94 | 208 |
| Pituitary | 0.95 | 0.93 | 0.94 | 121 |

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|
| Meningioma | 93 | 14 | 5 |
| Glioma | 4 | 203 | 1 |
| Pituitary | 1 | 7 | 113 |

## 6. Overfitting Analysis

The training accuracy increased consistently from 72.13% to 86.86%.

Validation accuracy fluctuated between 84.17% and 86.17%.

In the fifth epoch, training loss decreased while validation loss increased from 0.3554 to 0.3721. This indicates possible early overfitting.

However, only five epochs were conducted, so further experiments would be needed to establish the extent of overfitting.

## 7. Observations

1. ResNet50 successfully learned to classify the three brain tumor categories.
2. The model achieved 92.74% accuracy on the held-out test dataset.
3. Glioma achieved the highest recall at 98%.
4. Meningioma achieved the lowest recall at 83%.
5. The confusion matrix shows that Meningioma and Glioma are the most commonly confused classes.
6. The best checkpoint was selected based on validation loss.

## 8. Baseline Comparison Status

A baseline CNN model and its evaluation metrics were not found in the inspected repository.

Therefore, a numerical baseline-versus-transfer-learning comparison could not be performed during this checkpoint.

No baseline results have been assumed or fabricated.

## 9. Deliverables

- ResNet50 transfer-learning architecture: `src/modeling/resnet50.py`
- Training pipeline: `src/modeling/train.py`
- Evaluation pipeline: `src/modeling/validate.py`
- Best trained checkpoint: `models/resnet50_best.pth`
- Training history: `reports/resnet50_training_history.json`
- Test evaluation: `reports/resnet50_test_evaluation.json`

## 10. Conclusion

The ResNet50 transfer-learning experiment was successfully implemented and evaluated using the existing patient-level dataset splits.

The model achieved 92.74% test accuracy and a macro F1-score of 92.24%.

Initial overfitting analysis indicates a slight validation deterioration in the final epoch. The baseline comparison remains pending because a baseline implementation and its results were unavailable in the repository.