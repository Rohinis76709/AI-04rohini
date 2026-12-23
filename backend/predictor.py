"""Model loading and inference, shared by the FastAPI backend and the Streamlit app."""

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = (224, 224)  # same as used in training

# The training folder contained a nested copy of the dataset, so the network has a
# 16th output for a folder called "PlantVillage". It is not a disease: ignore it.
JUNK_CLASS = "PlantVillage"

# Position in the list = numeric code used in training (LabelEncoder sorts names).
# models/fert_categorical_encoders.pkl can't be used: it was re-fitted on the
# already-encoded columns, so it only knows numbers, not names.
SOIL_TYPES = ["Black", "Clayey", "Loamy", "Red", "Sandy"]
CROP_TYPES = [
    "Barley", "Cotton", "Ground Nuts", "Maize", "Millets", "Oil seeds",
    "Paddy", "Pulses", "Sugarcane", "Tobacco", "Wheat",
]


@lru_cache(maxsize=1)
def _disease_assets():
    # Imported here so the crop/fertilizer features don't pay for TensorFlow.
    # oneDNN makes this model about 60x slower on TensorFlow 2.22. Must be set before the import.
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    from tensorflow.keras.models import load_model

    model = load_model(MODELS_DIR / "crop_disease_final.keras", compile=False)
    mapping = json.loads((MODELS_DIR / "disease_class_mapping.json").read_text())
    labels = [mapping[str(i)] for i in range(len(mapping))]
    if model.output_shape[-1] != len(labels):
        raise RuntimeError(
            f"Disease model has {model.output_shape[-1]} outputs but the mapping has {len(labels)} labels."
        )
    return model, labels


@lru_cache(maxsize=1)
def _crop_assets():
    return tuple(
        joblib.load(MODELS_DIR / name)
        for name in ("crop_recommendation_model.pkl", "crop_scaler.pkl", "crop_label_encoder.pkl")
    )


@lru_cache(maxsize=1)
def _fertilizer_assets():
    return tuple(
        joblib.load(MODELS_DIR / name)
        for name in (
            "fertilizer_recommendation_model.pkl",
            "fert_scaler.pkl",
            "fert_label_encoder.pkl",
        )
    )


def load_all() -> None:
    """Load every model now, so problems show up at startup."""
    _disease_assets()
    _crop_assets()
    _fertilizer_assets()


def predict_disease(image_bytes: bytes) -> dict:
    """Raises ValueError if the bytes are not a readable image."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("The uploaded file is not a valid image.") from e

    # Nearest-neighbour matches the resizing Keras used during training.
    img = img.resize(IMG_SIZE, Image.Resampling.NEAREST)
    batch = np.asarray(img, dtype="float32")[None] / 255.0

    model, labels = _disease_assets()
    probs = model.predict(batch, verbose=0)[0].astype("float64")
    probs[labels.index(JUNK_CLASS)] = 0.0
    probs /= max(probs.sum(), 1e-12)

    index = int(np.argmax(probs))
    return {
        "predicted_class_index": index,
        "disease_label": labels[index],
        "confidence": float(probs[index]),
    }


def _classify(model, scaler, label_encoder, values: list[float]) -> str:
    X = pd.DataFrame([values], columns=scaler.feature_names_in_)
    return str(label_encoder.inverse_transform(model.predict(scaler.transform(X)))[0])


def recommend_crop(N, P, K, temperature, humidity, ph, rainfall) -> str:
    return _classify(*_crop_assets(), [N, P, K, temperature, humidity, ph, rainfall])


def recommend_fertilizer(
    temperature, humidity, moisture, soil_type, crop_type, nitrogen, potassium, phosphorous
) -> str:
    """Raises ValueError for a soil or crop type the model was not trained on."""
    if soil_type not in SOIL_TYPES:
        raise ValueError(f"Unknown Soil_Type: {soil_type}. Valid values: {SOIL_TYPES}")
    if crop_type not in CROP_TYPES:
        raise ValueError(f"Unknown Crop_Type: {crop_type}. Valid values: {CROP_TYPES}")

    return _classify(
        *_fertilizer_assets(),
        [
            temperature, humidity, moisture,
            SOIL_TYPES.index(soil_type), CROP_TYPES.index(crop_type),
            nitrogen, potassium, phosphorous,
        ],
    )
