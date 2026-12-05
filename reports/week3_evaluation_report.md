\# Week 3 – Model Evaluation Report



\*\*Project:\*\* Brain Tumor MRI Classification  

\*\*Model:\*\* ResNet50 Transfer Learning  

\*\*Contributor:\*\* Shankar Savalgi  

\*\*Task:\*\* Evaluation – Precision, Recall, F1-Score and Confusion Matrix



\## 1. Objective



The objective of this evaluation is to assess the performance of the ResNet50 transfer learning model using precision, recall, F1-score and a confusion matrix.



The target is to achieve greater than 90% recall.



\## 2. Evaluation Dataset



\- Total test samples: 441

\- Meningioma: 112

\- Glioma: 208

\- Pituitary: 121



\## 3. Overall Evaluation Metrics



| Metric | Score |

|---|---:|

| Accuracy | 92.74% |

| Macro Precision | 93.49% |

| Macro Recall | 91.34% |

| Macro F1-Score | 92.24% |



\## 4. Class-wise Evaluation



| Class | Precision | Recall | F1-Score |

|---|---:|---:|---:|

| Meningioma | 94.90% | 83.04% | 88.57% |

| Glioma | 90.63% | 97.60% | 93.98% |

| Pituitary | 94.96% | 93.39% | 94.17% |



\## 5. Confusion Matrix



Rows represent actual classes, and columns represent predicted classes.



| Actual / Predicted | Meningioma | Glioma | Pituitary |

|---|---:|---:|---:|

| Meningioma | 93 | 14 | 5 |

| Glioma | 4 | 203 | 1 |

| Pituitary | 1 | 7 | 113 |



\## 6. Analysis of Results



\- The model achieved an overall accuracy of 92.74%.

\- Macro recall reached 91.34%, exceeding the overall 90% target.

\- Glioma achieved the highest recall at 97.60%.

\- Pituitary achieved a recall of 93.39%.

\- Meningioma achieved a recall of 83.04%, which is below the target.



The confusion matrix indicates that some Meningioma samples were incorrectly classified as Glioma or Pituitary. This suggests that Meningioma classification needs further improvement.



\## 7. Conclusion



The ResNet50 model achieved promising overall performance, with 92.74% accuracy and 91.34% macro recall.



Although the overall macro recall exceeds 90%, the target was not achieved for every individual class. Meningioma has the lowest recall and requires further investigation and improvement.



Class-wise evaluation is important because a strong overall score does not guarantee equally reliable performance across all categories.



\## 8. Source of Evaluation Results



The metrics and confusion matrix in this report are based on the existing project evaluation artifact:



`reports/resnet50\_test\_evaluation.json`



The evaluation was not independently rerun during this reporting step because the trained checkpoint `models/resnet50\_best.pth` was unavailable locally.

