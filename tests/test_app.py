import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import predictor
from main import app

client = TestClient(app)
IMAGES = ROOT / "datasets" / "PlantVillage"
needs_images = pytest.mark.skipif(not IMAGES.is_dir(), reason="PlantVillage dataset not downloaded")


def fertilizer_body(**changes):
    return {
        "Temparature": 26, "Humidity": 52, "Moisture": 38, "Soil_Type": "Sandy", "Crop_Type": "Maize",
        "Nitrogen": 37, "Potassium": 0, "Phosphorous": 0, **changes,
    }


def test_health():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.head("/health").status_code == 200


@needs_images
def test_disease_labels_line_up_with_model():
    """An off-by-one label mapping scores about 14% here; the correct one about 86%."""
    _, labels = predictor._disease_assets()
    hits = total = 0
    for label in labels:
        if label == predictor.JUNK_CLASS:
            continue
        for path in sorted((IMAGES / label).iterdir())[:4]:
            result = predictor.predict_disease(path.read_bytes())
            assert result["disease_label"] != predictor.JUNK_CLASS
            hits += result["disease_label"] == label
            total += 1
    assert hits / total > 0.7


@needs_images
def test_disease_endpoint():
    path = next((IMAGES / "Pepper__bell___healthy").iterdir())
    r = client.post("/predict-disease", files={"file": ("leaf.jpg", path.read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    assert 0 <= r.json()["confidence"] <= 1


def test_disease_endpoint_rejects_non_image():
    r = client.post("/predict-disease", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_recommend_crop():
    body = {"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82, "ph": 6.5, "rainfall": 202.9}
    assert client.post("/recommend-crop", json=body).json() == {"recommended_crop": "rice"}


def test_fertilizer_matches_dataset():
    df = pd.read_csv(ROOT / "datasets" / "Fertilizer_Prediction.csv")
    assert predictor.SOIL_TYPES == sorted(df["Soil Type"].unique())
    assert predictor.CROP_TYPES == sorted(df["Crop Type"].unique())
    for row in df.drop_duplicates("Crop Type").itertuples(index=False):
        assert predictor.recommend_fertilizer(*row[:-1]) == row[-1]


@pytest.mark.parametrize("change", [{"Soil_Type": "Moon"}, {"Crop_Type": "Moon"}])
def test_fertilizer_rejects_unknown_types(change):
    assert client.post("/recommend-fertilizer", json=fertilizer_body(**change)).status_code == 400


def test_dashboard():
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert "Recommended Crop" in at.success[0].value
    at.button[1].click().run()
    assert not at.exception
    assert "Recommended Fertilizer" in at.success[0].value
