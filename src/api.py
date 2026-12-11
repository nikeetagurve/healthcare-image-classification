
"""FastAPI application for brain tumor prediction with Grad-CAM."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.modeling.predict import BrainTumorPredictor


predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once when the API starts."""
    global predictor

    predictor = BrainTumorPredictor()
    yield
    predictor = None


app = FastAPI(
    title="Brain Tumor MRI Classification API",
    description=(
        "ResNet50-based brain tumor classification "
        "with Grad-CAM visual explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def home():
    return {
        "message": "Brain Tumor Classification API is running",
        "model": "ResNet50",
        "classes": ["Meningioma", "Glioma", "Pituitary"],
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy" if predictor is not None else "not_ready"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict the tumor class and return Grad-CAM visualizations."""

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not ready.",
        )

    allowed_types = {"image/jpeg", "image/png"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are supported.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:
        result = predictor.predict(image_bytes)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the API logs.",
        ) from error
