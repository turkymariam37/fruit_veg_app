import io
from pathlib import Path
import threading
import traceback

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from smart_engine import FreshnessClassifier

app = FastAPI(
    title="Food Quality Grading Assistant API",
    description=(
        "REST API for fruit and vegetable freshness classification and storage"
        " guidance"
    ),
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

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_fruit_veg_20_model.pth"
CLASSES_PATH = BASE_DIR / "classes.json"
ENGINE_PATH = BASE_DIR / "smart_engine.py"
FRONTEND_PATH = BASE_DIR / "index.html"

if not MODEL_PATH.exists():
  raise FileNotFoundError(
      f"Missing required model file: {MODEL_PATH.name} in {BASE_DIR}"
  )
if not CLASSES_PATH.exists():
  raise FileNotFoundError(
      f"Missing required classes file: {CLASSES_PATH.name} in {BASE_DIR}"
  )
if not ENGINE_PATH.exists():
  raise FileNotFoundError(
      f"Missing required engine file: {ENGINE_PATH.name} in {BASE_DIR}"
  )

classifier = FreshnessClassifier(
    model_path=str(MODEL_PATH),
    classes_path=str(CLASSES_PATH),
    min_confidence_pct=65.0,
)
predict_lock = threading.Lock()


@app.get("/", include_in_schema=False)
def serve_frontend():
  if not FRONTEND_PATH.exists():
    return {"message": f"{FRONTEND_PATH.name} not found"}
  return FileResponse(FRONTEND_PATH, media_type="text/html; charset=utf-8")


@app.get("/health")
def health_check():
  return {
      "status": "ok",
      "service": "Food Quality Grading Assistant API",
      "files": {
          "model": MODEL_PATH.name,
          "classes": CLASSES_PATH.name,
          "engine": ENGINE_PATH.name,
      },
      "num_classes": len(classifier.classes),
  }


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
    with Image.open(io.BytesIO(raw_bytes)) as img:
      img.verify()
  except (UnidentifiedImageError, OSError, Exception):
    raise HTTPException(
        status_code=400, detail="Please upload a valid image file."
    )

  try:
    with predict_lock:
      classifier.min_confidence_pct = float(min_confidence)
      result = classifier.predict_image(io.BytesIO(raw_bytes), top_k=top_k)
  except ValueError as e:
    raise HTTPException(status_code=400, detail=str(e))
  except Exception as e:
    traceback.print_exc()
    raise HTTPException(
        status_code=500, detail=f"Model inference error: {str(e)}"
    )

  clean_result = {
      k: v for k, v in result.items() if k not in {"pil_image", "input_tensor"}
  }
  return clean_result