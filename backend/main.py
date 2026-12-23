import sys
from pathlib import Path

# Make `predictor` importable from both `uvicorn main:app` and `uvicorn backend.main:app`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import predictor


# -----------------------------
# Pydantic models (request bodies)
# -----------------------------

class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float


class FertilizerInput(BaseModel):
    # Same names (and spelling) as the training dataset
    Temparature: float
    Humidity: float
    Moisture: float
    Soil_Type: str
    Crop_Type: str
    Nitrogen: float
    Potassium: float
    Phosphorous: float


app = FastAPI(title="Crop AI Backend")

# Allow frontend / mobile app to call this API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can restrict later
    allow_methods=["*"],
    allow_headers=["*"],
)

# Fail at startup, with the real error, if a model is missing or incompatible.
predictor.load_all()


# -----------------------------
# Routes
# -----------------------------

@app.get("/")
def root():
    return {"message": "Crop AI Backend is running."}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.head("/health")
def health_head():
    return Response(status_code=200)


@app.post("/predict-disease")
def predict_disease(file: UploadFile = File(...)):
    """Predict crop disease from uploaded image."""
    try:
        return predictor.predict_disease(file.file.read())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recommend-crop")
def recommend_crop(data: CropInput):
    """Recommend a crop based on soil & climate."""
    return {"recommended_crop": predictor.recommend_crop(**data.model_dump())}


@app.post("/recommend-fertilizer")
def recommend_fertilizer(data: FertilizerInput):
    """Recommend fertilizer based on soil, crop and conditions."""
    try:
        name = predictor.recommend_fertilizer(
            data.Temparature, data.Humidity, data.Moisture, data.Soil_Type,
            data.Crop_Type, data.Nitrogen, data.Potassium, data.Phosphorous,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"recommended_fertilizer": name}
