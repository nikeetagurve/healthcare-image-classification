# Brain Tumor MRI Classification -- Testing Findings

**Task:** Test image loading, preprocessing, model loading, prediction
inputs, and API behavior.\
**Branch:** `feat/aditya-data-pipeline`\
**Latest testing commit:** `6ab2c89` --
`test: add real model end-to-end integration test`

## 1. Objective

Validate the brain tumor classification inference workflow and API
through automated tests, and record the test results.

The project uses a trained ResNet50 model to classify MRI images into
Meningioma, Glioma, and Pituitary classes.

## 2. Test Environment and Assets

  Item                             Observed value
  -------------------------------- ------------------------------
  Operating system                 Windows
  Python                           3.12.6
  Test framework                   pytest 9.2.0
  Model                            ResNet50
  Input image size                 224 × 224
  Model checkpoint                 `models/resnet50_best.pth`
  Checkpoint size                  94,376,995 bytes
  Processed test-image directory   `data/processed/test/images`
  Integration-test image           `image_0001.npy`
  Image shape                      `(224, 224)`
  Image dtype                      `float32`
  Image value range                `0.0` to `1.0`
  Finite-value check               Passed

The integration test converts the processed NumPy image into PNG bytes
because the prediction pipeline accepts uploaded image bytes.

## 3. Automated Test Results

Final full-suite command:

``` powershell
python -m pytest -v
```

**Final result: 20 passed, 1 warning.**

  --------------------------------------------------------------------------------------
  Test module                                         Tests passed Coverage
  ----------------------------------- ---------------------------- ---------------------
  `tests/test_api.py`                                            6 API home and health
                                                                   endpoints, valid
                                                                   prediction upload,
                                                                   unsupported file
                                                                   type, empty upload,
                                                                   invalid image
                                                                   preprocessing

  `tests/test_dataset_integrity.py`                              5 Duplicate-image
                                                                   hashes, patient-level
                                                                   split isolation,
                                                                   class-weight ordering
                                                                   and validation

  `tests/test_gradcam.py`                                        3 Heatmap validity,
                                                                   explicit target
                                                                   class, batch-size
                                                                   validation

  `tests/test_predict.py`                                        5 Valid preprocessing,
                                                                   constant-image
                                                                   preprocessing, mocked
                                                                   model loading,
                                                                   missing checkpoint,
                                                                   prediction input and
                                                                   response

  `tests/test_integration.py`                                    1 Real checkpoint
                                                                   loading and
                                                                   end-to-end prediction
                                                                   using a processed MRI
                                                                   test image

  **Total**                                                 **20** **All tests passed**
  --------------------------------------------------------------------------------------

## 4. Findings by Test Area

### Image loading and preprocessing

Tests cover: - Decoding valid image bytes. - Resizing images to 224 ×
224. - Producing `float32` arrays. - Checking finite values and the
`[0, 1]` range. - Handling constant images. - Rejecting invalid image
data.

### Model loading

Unit tests verify: - Model-loading behavior with a mocked checkpoint and
mocked model. - Evaluation mode after initialization. - Target-layer
selection. - `FileNotFoundError` when the checkpoint is missing.

The integration test separately loads the actual
`models/resnet50_best.pth` checkpoint.

### Prediction inputs and outputs

The prediction unit test checks: - Input tensor shape:
`(1, 3, 224, 224)`. - Input tensor dtype: `float32`. - CPU device
placement in the isolated unit test. - Predicted class and class
index. - Confidence and class-wise probabilities. - Base64-encoded
heatmap and overlay outputs.

### API behavior

The API tests verify: - `GET /` returns API information and supported
classes. - `GET /health` reports readiness when the test predictor is
initialized. - `POST /predict` accepts a valid PNG and returns the
expected response structure. - Unsupported file types are rejected. -
Empty uploads are rejected. - Invalid image data is handled.

API endpoint tests use a fake predictor to test request handling and
response behavior independently of real model inference.

### Grad-CAM

Tests verify: - Heatmap validity and expected dimensions. - Explicit
target-class support. - Rejection of batch sizes greater than one.

The real-model integration test also checks that the returned heatmap
and overlay decode into valid PNG images.

## 5. Real-Model Integration Test

`tests/test_integration.py` uses: - The actual trained checkpoint:
`models/resnet50_best.pth`. - A processed MRI test image:
`data/processed/test/images/image_0001.npy`. - The actual
`BrainTumorPredictor`. - The actual Grad-CAM inference utility.

It verifies: 1. The trained checkpoint loads successfully. 2. The model
is in evaluation mode. 3. The test image has the expected shape, dtype,
and finite values. 4. The prediction pipeline returns a supported class.
5. Confidence is within `[0, 1]`. 6. Class probabilities are valid and
sum approximately to 1. 7. The heatmap and overlay are valid PNG images.

**Result:** `test_real_model_end_to_end_prediction` passed.

Separate command:

``` powershell
python -m pytest tests/test_integration.py -v -s
```

Observed result: **1 passed in 35.74 seconds.**

## 6. Additional Manual Verification

During the task: - Started the FastAPI application using Uvicorn. -
Verified `/health` returned `{"status": "healthy"}`. - Uploaded a real
MRI image through Swagger UI. - Received HTTP 200 from the prediction
endpoint. - Observed a Glioma prediction with a confidence score of
approximately `0.9849` (98.49%). - Received class-wise probabilities, a
Base64 heatmap, and a Base64 overlay. - Ran
`scripts/generate_gradcam.py` and generated example figures for
Meningioma, Glioma, and Pituitary.

The confidence score is the model's output score; it is not necessarily
a clinically calibrated probability. Grad-CAM is an interpretability
aid, not a clinical diagnosis.

## 7. Warning Observed

The final test run reported one warning:

``` text
StarletteDeprecationWarning:
Using `httpx` with `starlette.testclient` is deprecated;
install `httpx2` instead.
```

This warning did not cause test failures. The suite completed with **20
passed**.

## 8. Commands Used

Run the complete suite:

``` powershell
python -m pytest -v
```

Run prediction pipeline tests:

``` powershell
python -m pytest tests/test_predict.py -v
```

Run the real-model integration test:

``` powershell
python -m pytest tests/test_integration.py -v -s
```

Check Git status:

``` powershell
git status
```

## 9. Files Added for Testing

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `tests/test_predict.py`             Unit tests for preprocessing,
                                      model-loading behavior, and
                                      prediction inputs/outputs

  `tests/test_integration.py`         End-to-end test using the real
                                      trained checkpoint and a processed
                                      MRI test image
  -----------------------------------------------------------------------

Other test modules included in the final run: - `tests/test_api.py` -
`tests/test_dataset_integrity.py` - `tests/test_gradcam.py`

## 10. Conclusion

The assigned testing task was completed with automated coverage for
image loading and preprocessing, model-loading behavior, prediction
inputs and outputs, Grad-CAM generation, and API behavior.

The final suite completed with **20 passed and 1 non-blocking
deprecation warning**. A real-checkpoint integration test also passed
using an actual processed MRI test image.

**Evidence:** The final full-suite pytest output and the separate
real-model integration-test output.
