Final QA and Environment Validation Report

Project: Healthcare Diagnostic Lab Image Classification
Prepared by: Veda M V
Assigned deadline: 14 December 2026
Validation date: 15 December 2026

1. Objective

The purpose of this validation was to check the functionality of the project components in a fresh Google Colab environment and identify any remaining issues before final submission.

2. Testing Environment

- Platform: Google Colab (Linux)
- Python: 3.13.18
- PyTorch: 2.14.1+cpu
- Torchvision: 0.29.1+cpu
- NumPy: 2.4.6
- MLflow: 3.18.0
- Pytest: 9.2.0
- Hardware: CPU
- CUDA availability: False

Existing compatible dependencies were retained, and MLflow was installed separately. The environment differs from the exact versions specified in requirements.txt.

3. Test Execution

Command used:

"python -m pytest tests/ -v --tb=short"

Test module| Passed| Failed| Skipped
API| 6| 0| 0
Baseline CNN| 7| 0| 0
Dataset integrity| 5| 0| 0
Grad-CAM| 3| 0| 0
Integration| 0| 0| 1
Prediction| 5| 0| 0
Total| 26| 0| 1

Execution time: 5.78 seconds

4. QA Checklist

- [x] Repository cloned into a fresh Colab environment.
- [x] Required dependency availability checked.
- [x] Missing MLflow dependency installed.
- [x] Baseline CNN output shape validated.
- [x] Model output checked for finite values.
- [x] Backward propagation tested.
- [x] Early stopping behaviour validated.
- [x] Learning-rate reduction behaviour tested.
- [x] Dataset integrity unit tests passed.
- [x] Grad-CAM unit tests passed.
- [x] API and prediction unit tests passed.
- [x] Complete test suite executed.
- [x] Reason for skipped integration test identified.
- [ ] Real-model end-to-end prediction verified.
- [ ] Baseline CNN training metrics generated.
- [ ] Training optimization performance compared.
- [ ] Exact pinned dependency environment reproduced.

5. Skipped Integration Test

The real-model end-to-end prediction test was skipped because the real model checkpoint or test image was unavailable.

The reason was confirmed using:

"python -m pytest tests/test_integration.py -v -rs"

This test should be repeated when the required model checkpoint and test image are available.

6. Limitations

The validation was performed in a CPU-based Colab environment. Full CNN training and optimization experiments were not completed during this validation.

The learning-rate scheduling test verifies scheduler behaviour independently rather than the complete training pipeline. Therefore, improvements in accuracy, validation loss or training efficiency cannot yet be confirmed.

The dependency versions also differ from the project's pinned requirements, so exact environment reproducibility remains unverified.

7. Conclusion

A total of 27 tests were collected, with 26 passing, zero failing and one skipped. All seven newly added baseline CNN and training optimization unit tests passed.

The tested components demonstrated successful unit-level functionality. Full training, real-model integration and exact environment reproducibility require further validation.
