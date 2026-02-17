import os
import json
import random
import shutil
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
import numpy as np
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing import image
# from PIL import Image
# import io

app = FastAPI(title="Antigravity LLLT API")

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
MODEL_PATH = "backend/models/fracture_model.h5"
UPLOAD_DIR = "backend/uploads"
RULES_FILE = "backend/lllt_rules.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Load Rules
try:
    with open(RULES_FILE, 'r') as f:
        LLLT_RULES = json.load(f)
except Exception as e:
    print(f"Error loading rules: {e}")
    LLLT_RULES = {}

# Global Model Variable
model = None

# Mock Model Loading (Real loading commented out until training finishes)
def load_ml_model():
    global model
    # try:
    #     model = load_model(MODEL_PATH)
    #     print("Model loaded successfully.")
    # except Exception as e:
    #     print(f"Model not found or error: {e}. Using Mock Prediction.")
    #     model = None
    pass

@app.on_event("startup")
async def startup_event():
    load_ml_model()

class AnalysisResponse(BaseModel):
    filename: str
    fracture_present: bool
    confidence: float
    fracture_type: str
    age_group: str
    severity: str
    severity_score: int
    lllt_recommendation: dict
    visualization_url: Optional[str] = None

@app.get("/")
def read_root():
    return {"message": "Antigravity LLLT Backend is verified and running."}

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_xray(file: UploadFile = File(...), age_input: Optional[str] = None):
    # Save file
    file_location = f"{UPLOAD_DIR}/{file.filename}"
    with open(file_location, "wb+") as file_object:
        shutil.copyfileobj(file.file, file_object)

    # 1. Fracture Detection (Mocked if model missing, else Real)
    # Ideally: img = image.load_img(file_location, target_size=(224, 224)) ...
    
    # MOCK LOGIC FOR PROTOTYPE (Replace with model.predict)
    # Simulating detection based on random chance or filename keywords if needed
    is_fracture = random.choice([True, False]) 
    confidence = random.uniform(0.7, 0.99)

    # 2. Attribute Analysis (Mock Classifiers)
    fracture_types = ["Fresh Fracture", "Delayed Union", "Post-surgical", "Vertebral", "Osteoporotic"]
    age_groups = ["Infant", "Child", "Adult", "Elderly"]
    severities = ["Mild", "Moderate", "Severe"]

    detected_type = random.choice(fracture_types) if is_fracture else "None"
    detected_age = age_input if age_input in age_groups else random.choice(age_groups)
    detected_severity = random.choice(severities) if is_fracture else "None"
    severity_score = random.randint(1, 10) if is_fracture else 0

    # 3. LLLT Recommendation Engine
    recommendation = {}
    if is_fracture:
        matrix = LLLT_RULES.get("treatment_matrix", {}).get(detected_age, {})
        adjustments = LLLT_RULES.get("fracture_adjustments", {}).get(detected_type, {})
        
        # Merge logic
        recommendation = {
            "frequency_hz": matrix.get("frequency_hz", "100-1000"),
            "wavelength_nm": matrix.get("wavelength_nm", "808"),
            "power_mw": matrix.get("power_mw_limit", 500),
            "duration": matrix.get("duration_minutes", "5") + " minutes",
            "sessions_per_week": adjustments.get("sessions", 3),
            "therapy_period": f"{adjustments.get('weeks', 4)} weeks",
            "notes": adjustments.get("frequency_mod", "Standard query")
        }
        
        # Safety Overrides
        if detected_age == "Infant":
            recommendation["power_mw"] = int(recommendation["power_mw"]) * 0.5
            recommendation["notes"] += " | SAFETY: Power reduced by 50% for Infant."
    else:
        recommendation = {
            "message": "No fracture detected. LLLT not recommended for healthy bone unless for pain relief."
        }

    return {
        "filename": file.filename,
        "fracture_present": is_fracture,
        "confidence": round(confidence * 100, 2),
        "fracture_type": detected_type,
        "age_group": detected_age,
        "severity": detected_severity,
        "severity_score": severity_score,
        "lllt_recommendation": recommendation
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
