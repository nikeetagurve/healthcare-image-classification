# Grad-CAM Review and Limitations

**Project:** Healthcare Diagnostic Lab Image Classification
**Prepared by:** Veda M V
**Assigned task:** December 9, 2026
**Review date:** December 15, 2026

## 1. Objective

The purpose of this review is to examine the existing
Grad-CAM visualizations generated using the ResNet50
model and understand the strengths and limitations
of its visual explanations.

## 2. Model Configuration

- Architecture: ResNet50
- Target layer: model.layer4[-1]
- Input dimensions: 224 x 224
- Input channels: 3
- Normalization: ImageNet
- Number of classes: 3

## 3. Visual Review

![Grad-CAM Examples](figures/gradcam_examples.png)

| Actual Class | Predicted Class | Confidence |
|---|---|---:|
| Meningioma | Meningioma | 78.0% |
| Glioma | Glioma | 96.0% |
| Pituitary | Pituitary | 80.0% |

All three displayed examples were correctly classified.

### Meningioma

The heatmap shows relatively concentrated activation
near the visible bright region of the MRI. However,
the activation also extends into surrounding tissue.

### Glioma

The heatmap shows strong activation across multiple
regions of the image. Although the prediction confidence
is 96%, the highlighted regions are relatively broad.

### Pituitary

The heatmap shows scattered activation across several
regions, including peripheral structures and areas
outside the head.

This suggests that further investigation is needed
to determine whether the model relies on relevant
tumor features or unrelated image characteristics.

## 4. Key Findings

- All three displayed predictions match their true labels.
- The concentration of activation differs across classes.
- Higher prediction confidence does not necessarily
  indicate more accurate tumor localization.
- Some highlighted regions extend beyond potentially
  relevant anatomical areas.
- Grad-CAM provides useful exploratory information
  about model behavior.

## 5. Limitations

- Only three representative examples were reviewed.
- Grad-CAM produces relatively coarse spatial maps.
- Heatmaps are not equivalent to tumor segmentation masks.
- Prediction confidence is not a measure of localization
  accuracy or clinical reliability.
- The model may rely on background or unrelated features.
- Ground-truth tumor masks were not compared quantitatively.
- Incorrectly classified examples were not included
  in this visual review.
- Clinical validity has not been established.

## 6. Recommendations

- Review more test images from each tumor category.
- Include correctly and incorrectly classified examples.
- Compare heatmaps with available ground-truth tumor masks.
- Consider localization metrics such as IoU and Dice
  after defining an appropriate heatmap threshold.
- Investigate activation outside relevant anatomical areas.
- Evaluate explanation consistency across patients
  and MRI orientations.
- Seek expert review before considering clinical use.

## 7. Conclusion

The reviewed Grad-CAM visualizations provide useful
insights into the regions influencing ResNet50 predictions.

However, the presence of broad and scattered activation
demonstrates that correct classification alone does not
guarantee reliable tumor localization.

Grad-CAM should therefore be treated as an exploratory
interpretability technique rather than a clinical
diagnostic or segmentation tool.

This review is based on existing generated visualizations.
No additional model training or quantitative localization
evaluation was performed.
