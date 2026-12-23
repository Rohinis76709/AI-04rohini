

# **🌾 CropAI – AI-powered Agricultural Assistant**

*A Deep Learning + Machine Learning-based system for crop disease detection, crop recommendation, and fertilizer recommendation.*

![CropAI Banner](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/ChatGPT%20Image%20Dec%208,%202025,%2002_39_04%20AM.png?raw=true)

---

# 🚀 **Project Overview**

CropAI is a fully integrated, end-to-end AI system for farmers that can:

1. **Detect crop disease** from an image
2. **Recommend the best crop** based on soil & climate parameters
3. **Recommend the right fertilizer** based on crop, soil type, nutrients

Includes:

* **ML + DL Models**
* **FastAPI Backend**
* **Streamlit Dashboard**
* **Cloud Deployment**
* *(Mobile app coming soon)*

---

## 🏷️ Tech Stack Badges

<div align="center">
  
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Render](https://img.shields.io/badge/Render-Deployment-46E3B7?logo=render&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![EfficientNet](https://img.shields.io/badge/EfficientNet-Transfer%20Learning-brightgreen)

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Projects-blueviolet)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Neural%20Networks-red)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-XRay%20Analysis-yellow)

![Status](https://img.shields.io/badge/Status-Active-success)

</div>

---

# 🔥 **Features**

## 🩻 1. Crop Disease Detection (Computer Vision)

* Trained MobileNetV2 on the **PlantVillage dataset**
* Input: leaf image
* Output: disease label + confidence

**API Endpoint:** `POST /predict-disease`
**Example Response:**

```json
{
  "predicted_class_index": 7,
  "disease_label": "Tomato_Early_blight",
  "confidence": 0.83
}
```

---

## 🌱 2. Crop Recommendation System

Uses soil & climate parameters:

* N, P, K
* Temperature
* Humidity
* pH
* Rainfall

**API Endpoint:** `POST /recommend-crop`
**Example Response:**

```json
{
  "recommended_crop": "rice"
}
```

---

## 🌾 3. Fertilizer Recommendation System

Based on:

* Temperature, Humidity, Moisture
* Soil Type, Crop Type
* N, P, K

**API Endpoint:** `POST /recommend-fertilizer`
**Example Response:**

```json
{
  "recommended_fertilizer": "Urea"
}
```

---

# 🧱 **Project Architecture**

```mermaid
graph TD
    A["PlantVillage Image Dataset"] --> B["Crop Disease Model (MobileNetV2)"]
    C["Crop & Fertilizer Datasets"] --> D["Tabular ML Models"]

    B --> E["Saved Models Folder"]
    D --> E

    E --> F["FastAPI Backend"]

    F --> G["Streamlit Dashboard"]
    F --> H["Mobile App (Future)"]
    F --> I["Cloud Deployment (Render/AWS/Railway)"]
```

---

# 🌍 **Live API (Render Deployment)**

The backend is publicly deployed via **Render**.

* **Base URL:** `https://cropai-project.onrender.com/`
* **Swagger Docs:** `https://cropai-project.onrender.com/docs`
* **Streamlit Interface:** `https://cropai-frontend-4pqb78lunteeyimtbp2vhs.streamlit.app/`

> ⚠️ *Note: Render free tier sleeps when idle. First request may take 20–40 seconds.*

---

# 📡 **API Reference (Quick)**

## **GET /health**

Check server status.

Response:

```json
{ "status": "ok" }
```

---

## **POST /predict-disease**

Predict disease from uploaded image.

**Body:** multipart form-data → `file`

**Response example:**

```json
{
  "predicted_class_index": 7,
  "disease_label": "Tomato_Early_blight",
  "confidence": 0.83
}
```

---

## **POST /recommend-crop**

**Body:**

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 22.0,
  "humidity": 80.0,
  "ph": 6.5,
  "rainfall": 200.0
}
```

**Response:**

```json
{ "recommended_crop": "rice" }
```

---

## **POST /recommend-fertilizer**

**Body:**

```json
{
  "Temparature": 26.0,
  "Humidity": 52.0,
  "Moisture": 38.0,
  "Soil_Type": "Loamy",
  "Crop_Type": "Sugarcane",
  "Nitrogen": 50.0,
  "Potassium": 40.0,
  "Phosphorous": 40.0
}
```

**Response:**

```json
{ "recommended_fertilizer": "Urea" }
```

---

# 🖼️ **Screenshots**

All screenshots are stored in the `/screenshots` folder on GitHub.

### **Dashboard Homepage**

![Dashboard Homepage](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/screenschots/dashboard_homepage.jpg)

### **Disease Prediction**
![Disease Prediction](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/screenschots/crop_diseas1.jpg)
![Disease Prediction](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/screenschots/crop_diseas2.jpg)

### **Crop Recommendation**
![Crop Recommendation](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/screenschots/crop_reccomendation.jpg)

### **Fertilizer Recommendation**
![Fertilizer Recommendation](https://github.com/AKHIL-SAURABH/CropAI-Project/blob/master/screenschots/fertilizer_recommendation.jpg)



---

# 🧠 **How to Run Locally**

Use **Python 3.12**. Run everything from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The dashboard loads the models itself, so it does not need the backend.

### Optional: REST API

```bash
pip install -r requirements-backend.txt
uvicorn backend.main:app --port 8000
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The PlantVillage images are not in this repository (the app does not need them). The two tests that use
them are skipped unless you copy the images from the
[original project](https://github.com/AKHIL-SAURABH/CropAI-Project) into `datasets/PlantVillage`.

---

# ☁️ **Deploy on Streamlit Community Cloud**

| Setting | Value |
| --- | --- |
| Branch | `main` |
| Main file path | `dashboard/app.py` |
| Python version (Advanced settings) | `3.12` |

---

# 🎯 **Future Improvements**

* Better disease classification accuracy
* More crops & fertilizers
* Full mobile app (Flutter)
* Multi-language farmer UI
* Deployment across scalable cloud infra
* Improve accuracy with heavy fine-tuning
* Deploy backend + dashboard to Render/Railway/AWS
* Add real-time weather API integration
* Build farmer login + recommendation history

---

# 📄 **License**

This project is licensed under the **MIT License**.
Feel free to use it, modify it, and build upon it with proper attribution.

---

# 💼 **Why This Project Matters**

This project demonstrates:

* 🧠 Deep Learning (CV with MobileNetV2)
* 📊 Machine Learning (RandomForest, preprocessing)
* ⚙️ API engineering (FastAPI, Pydantic, CORS)
* 🖥️ Interactive dashboards (Streamlit)
* 🧩 Full end-to-end design (data → model → API → UI)
* 🧱 Production-ready architecture

Perfect for:

* Resume
* LinkedIn posts
* Interviews
* Final-year projects
* ML engineering portfolios

---

# 👤 **Author**

**Akhil Saurabh**


