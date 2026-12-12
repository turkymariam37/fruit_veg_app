import io
import traceback
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from smart_engine import FreshnessClassifier

app = FastAPI(
    title="Food Quality Grading Assistant API",
    description="REST API for fruit and vegetable freshness classification and storage guidance",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://fruitvegapp.vercel.app",
        "*",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = FreshnessClassifier(
    model_path="best_fruit_veg_20_model (1).pth",
    classes_path="classes.json",
    min_confidence_pct=65.0,
)

BASE_DIR = Path(__file__).resolve().parent


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        return {"message": "index.html not found"}
    return FileResponse(index_path)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Food Quality Grading Assistant API"}


@app.post("/predict")
async def predict_produce(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=10),
    min_confidence: float = Query(default=65.0, ge=0.0, le=100.0),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        Image.open(io.BytesIO(raw_bytes)).verify()
    except (UnidentifiedImageError, Exception):
        raise HTTPException(
            status_code=400, detail="Please upload a valid image file."
        )

    classifier.min_confidence_pct = float(min_confidence)
    try:
        result = classifier.predict_image(io.BytesIO(raw_bytes), top_k=top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500, detail=f"Model inference error: {str(e)}"
        )

    clean_result = {
        k: v
        for k, v in result.items()
        if k not in {"pil_image", "input_tensor"}
    }
    return clean_result