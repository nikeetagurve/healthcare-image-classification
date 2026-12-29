from pathlib import Path
from io import BytesIO

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.modeling.resnet50 import create_resnet50, CLASS_NAMES, INPUT_SIZE
from src.features import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "resnet50_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(
    title="Brain Tumor Classification API",
    description="ResNet50-based MRI image classification API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


model = None
model_status = "Trained checkpoint not found"


def load_model():
    global model, model_status

    if not MODEL_PATH.exists():
        model_status = "Trained checkpoint missing"
        return

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        loaded_model = create_resnet50(
            num_classes=3,
            pretrained=False,
            freeze_backbone=False
        )

        loaded_model.load_state_dict(checkpoint["model_state_dict"])
        loaded_model.to(DEVICE)
        loaded_model.eval()

        model = loaded_model
        model_status = "Loaded successfully"

    except Exception as error:
        model = None
        model_status = f"Model loading failed: {error}"


load_model()


def prepare_image(image):
    image = image.convert("L")
    image_array = np.array(image, dtype=np.float32)

    processed = preprocess_image(
        image_array,
        image_size=(INPUT_SIZE, INPUT_SIZE)
    )

    processed = np.repeat(processed[np.newaxis, :, :], 3, axis=0)

    tensor = torch.from_numpy(processed).float()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    tensor = (tensor - mean) / std

    return tensor.unsqueeze(0).to(DEVICE)


@app.get("/api")
def home():
    return {
        "message": "Brain Tumor Classification API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "device": str(DEVICE),
        "model_status": model_status,
        "checkpoint_available": MODEL_PATH.exists()
    }


@app.post("/predict-basic")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Trained checkpoint resnet50_best.pth is unavailable."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        image = Image.open(BytesIO(contents))
        image.verify()

        image = Image.open(BytesIO(contents))
        image_tensor = prepare_image(image)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)

            confidence, predicted_index = torch.max(probabilities, dim=1)

        predicted_class = CLASS_NAMES[predicted_index.item()]

        return {
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": round(confidence.item() * 100, 2),
            "probabilities": {
                CLASS_NAMES[index]: round(
                    probabilities[0][index].item() * 100, 2
                )
                for index in range(len(CLASS_NAMES))
            }
        }

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read image. Upload a valid image."
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

    finally:
        await file.close()

# NEUROSCAN_GRADCAM_ENDPOINT

from src.modeling.predict import BrainTumorPredictor

_gradcam_predictor = None


@app.post("/predict")
async def predict_with_gradcam(file: UploadFile = File(...)):
    global _gradcam_predictor

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise ValueError("Empty image file")

        if _gradcam_predictor is None:
            _gradcam_predictor = BrainTumorPredictor(model=model)

        result = _gradcam_predictor.predict(image_bytes)

        result["filename"] = file.filename
        result["predicted_class"] = result.get("prediction")
        result["predicted_class_index"] = result.get("predicted_class_index")


        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        )


# NEUROSCAN_FRONTEND_SERVING
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

FRONTEND_DIR = PROJECT_ROOT / "frontend"

@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")

app.mount(
    "/",
    StaticFiles(directory=str(FRONTEND_DIR), html=True),
    name="frontend"
)
