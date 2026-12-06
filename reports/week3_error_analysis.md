# Week 3 – Model Error Analysis

## 1. Objective

The objective of Week 3 was to analyze the ResNet50 model's incorrect predictions on the test dataset. The analysis focuses on false positives, false negatives, class-wise performance, confusion patterns, and visual inspection of misclassified MRI images.

## 2. Evaluation Overview

The model was evaluated on 441 test images using the best checkpoint saved at epoch 4.

| Metric | Result |
|---|---:|
| Test Accuracy | 92.74% |
| Macro Precision | 93.49% |
| Macro Recall | 91.34% |
| Macro F1-score | 92.24% |
| Correct Predictions | 409 |
| Incorrect Predictions | 32 |

The model correctly classified 409 out of 441 test images.

## 3. Class-wise Performance

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Meningioma | 0.95 | 0.83 | 0.89 | 112 |
| Glioma | 0.91 | 0.98 | 0.94 | 208 |
| Pituitary | 0.95 | 0.93 | 0.94 | 121 |

### Observations

- Glioma achieved the highest recall of 0.98.
- Meningioma had the lowest recall of 0.83.
- Meningioma had the highest number of incorrect predictions.
- Pituitary achieved an F1-score of 0.94.

## 4. Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| Actual / Predicted | Meningioma | Glioma | Pituitary |
|---|---:|---:|---:|
| Meningioma | 93 | 14 | 5 |
| Glioma | 4 | 203 | 1 |
| Pituitary | 1 | 7 | 113 |

The confusion matrix shows that:

- 14 Meningioma images were incorrectly predicted as Glioma.
- 7 Pituitary images were incorrectly predicted as Glioma.
- 5 Meningioma images were incorrectly predicted as Pituitary.
- The remaining errors were distributed across other class pairs.

## 5. False Positive and False Negative Analysis

For each class, false positives and false negatives are calculated using a one-vs-rest approach.

| Class | False Positives | False Negatives | True Positives |
|---|---:|---:|---:|
| Meningioma | 5 | 19 | 93 |
| Glioma | 21 | 5 | 203 |
| Pituitary | 6 | 8 | 113 |

### Key Findings

- Meningioma had 19 false negatives, the highest among all classes.
- Glioma had 21 false positives, indicating that several images from other classes were predicted as Glioma.
- Pituitary had 8 false negatives and 6 false positives.

## 6. Misclassification Patterns

A total of 32 incorrect predictions were identified.

| Actual Class | Predicted Class | Number of Errors |
|---|---|---:|
| Meningioma | Glioma | 14 |
| Pituitary | Glioma | 7 |
| Meningioma | Pituitary | 5 |
| Glioma | Meningioma | 4 |
| Pituitary | Meningioma | 1 |
| Glioma | Pituitary | 1 |
| **Total** | | **32** |

### Main Observation

The most frequent error was Meningioma being classified as Glioma, with 14 cases.

Additionally, 7 Pituitary images were classified as Glioma. Overall, 21 out of 32 incorrect predictions involved Glioma as the predicted class.

This suggests that the model may be over-predicting Glioma for some difficult test samples. Further investigation would be required to establish the reason.

## 7. Selected Misclassified Examples

The following examples were obtained from the model's prediction output.

| Source File | Actual Class | Predicted Class | Confidence |
|---|---|---|---:|
| 100.mat | Meningioma | Pituitary | 0.7262 |
| 101.mat | Meningioma | Pituitary | 0.7853 |
| 102.mat | Meningioma | Pituitary | 0.6753 |
| 103.mat | Meningioma | Glioma | 0.4170 |
| 129.mat | Meningioma | Pituitary | 0.5712 |
| 130.mat | Meningioma | Glioma | 0.6752 |
| 1300.mat | Pituitary | Glioma | 0.5155 |
| 131.mat | Meningioma | Glioma | 0.6070 |
| 1483.mat | Pituitary | Glioma | 0.5692 |
| 1665.mat | Pituitary | Glioma | 0.6370 |

Prediction confidence represents the model's softmax probability for its predicted class. It should not be interpreted as calibrated certainty or a medical confidence score.

## 8. Visual Inspection

A contact sheet containing all 32 misclassified MRI images was generated at:

`reports/error_analysis_contact_sheet.png`

The visual inspection showed:

- The dataset contains MRI images with different viewing orientations.
- Image contrast and visual appearance vary across samples.
- Lesion size, position, and appearance vary between misclassified examples.
- No single obvious visual characteristic explains all incorrect predictions.

These are visual observations only. They do not establish the medical or technical cause of the classification errors.

## 9. Possible Areas for Further Investigation

The following are hypotheses that may be investigated in future experiments:

1. **Class imbalance:** The training dataset contains 982 Glioma, 646 Pituitary, and 496 Meningioma images. The difference in class distribution may influence model learning.
2. **Visual similarity:** Some samples may contain visual patterns that are difficult for the model to distinguish.
3. **Image variation:** Differences in orientation, contrast, and lesion appearance may affect predictions.
4. **Model confidence:** Some incorrect predictions have relatively high softmax confidence. Confidence alone does not guarantee correctness.

These possibilities require additional experiments before they can be treated as confirmed causes.

## 10. Recommendations

- Investigate Meningioma false negatives more closely.
- Review the 21 errors where Glioma was predicted incorrectly.
- Consider class-weighted loss or balanced sampling in future experiments.
- Evaluate data augmentation strategies.
- Compare model performance after controlled changes to the training configuration.
- Consider confidence calibration before using prediction probabilities in downstream applications.

## 11. Limitations

- The analysis is based on one test evaluation of the current ResNet50 checkpoint.
- No baseline CNN implementation was found in the repository, so a baseline comparison is not included.
- Visual inspection alone cannot establish the cause of a misclassification.
- Softmax probabilities are not calibrated confidence estimates.
- The model is an experimental classification system and is not intended for clinical diagnosis.

## 12. Conclusion

The ResNet50 transfer-learning model achieved 92.74% test accuracy on the three-class brain tumor MRI classification task.

Out of 441 test images, 32 were incorrectly classified. Meningioma was the most affected class, with 19 false negatives. The most frequent confusion was Meningioma being predicted as Glioma.

The error analysis provides a clearer understanding of class-wise weaknesses and identifies areas for future improvement. The training and evaluation results, prediction records, and visual examples are retained for reproducibility.

