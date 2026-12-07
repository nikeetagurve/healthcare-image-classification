# Dataset Inspection Report

## 1. Overview
- Dataset directory: `/Users/nikeetasandeepgurve/Downloads/healthcare-image-classification/data/raw/brain_tumor_dataset`
- Total files inspected: 3064
- Valid MRI files: 3064
- Corrupt or invalid files: 0

## 2. File Formats
| Format | Count |
|---|---:|
| .mat | 3064 |

## 3. Image Data Types
| Data type | Count |
|---|---:|
| int16 | 3064 |

## 4. Class Distribution
| Class | Label | Images | Percentage |
|---|---:|---:|---:|
| Meningioma | 1 | 708 | 23.11% |
| Glioma | 2 | 1426 | 46.54% |
| Pituitary Tumor | 3 | 930 | 30.35% |
| **Total** | | **3064** | **100%** |

![Class distribution](figures/inspected_class_distribution.png)

## 5. Image Dimensions
| Dimensions | Images |
|---|---:|
| 256x256 | 15 |
| 512x512 | 3049 |

![Image dimensions](figures/inspected_image_dimensions.png)

## 6. Data Quality
- Corrupt/unreadable files: 0
- Constant images: 0
- Required fields checked: image, label, PID, tumorMask
- Image dimensionality: 2D
- Image pixel finiteness: checked
- Tumor mask dimensions: checked against image dimensions

## 7. Invalid Files
No corrupt or structurally invalid files detected.

## 8. Notes
- This report inspects MATLAB v7.3 files.
- `cvind.mat` is excluded because it contains CV indices.
- Raw dataset files are not modified.
- Patient-level duplicate and split-leakage checks are handled separately.
