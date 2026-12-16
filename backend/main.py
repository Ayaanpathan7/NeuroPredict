"""
NeuroPredict API.

Start it from the backend folder (after running train_model.py):
    uvicorn main:app --reload
"""
import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

import storage
from voice_features import generate_voice_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_FILE = BASE_DIR / "data" / "parkinsons_updrs.data"


def load_artefacts():
    needed = ["best_model.pkl", "scaler.pkl", "features.pkl", "model_accuracy.pkl", "metrics.json"]
    missing = [name for name in needed if not (MODEL_DIR / name).exists()]
    if missing:
        raise RuntimeError(f"Missing model files {missing}. Run 'python train_model.py' first.")

    model = joblib.load(MODEL_DIR / "best_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = joblib.load(MODEL_DIR / "features.pkl")
    accuracy = joblib.load(MODEL_DIR / "model_accuracy.pkl")
    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return model, scaler, features, accuracy, metrics


model, scaler, features, model_r2_percent, metrics = load_artefacts()
storage.init_history()

app = FastAPI(title="NeuroPredict API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PatientInput(BaseModel):
    age: int = Field(ge=18, le=100)
    gender: str
    tremor: int = Field(ge=0, le=5)
    rigidity: int = Field(ge=0, le=5)
    bradykinesia: int = Field(ge=0, le=5)
    balance: int = Field(ge=0, le=5)
    walking_difficulty: int = Field(ge=0, le=5)
    speech_problem: int = Field(ge=0, le=5)
    sleep_disorder: int = Field(ge=0, le=5)
    loss_of_smell: int = Field(ge=0, le=5)
    # the next five are recorded for context, the trained model does not use them
    sleep_hours: float = Field(default=7, ge=0, le=24)
    physical_activity: int = Field(default=0, ge=0, le=5)
    stress_level: str = "Low"
    disease_duration: float = Field(default=0, ge=0, le=60)
    updrs_score: Optional[float] = Field(default=None, ge=0, le=260)

    @field_validator("gender")
    @classmethod
    def check_gender(cls, value):
        value = value.strip().lower()
        if value not in ("male", "female"):
            raise ValueError("gender must be 'male' or 'female'")
        return value

    @field_validator("stress_level")
    @classmethod
    def check_stress(cls, value):
        if value not in ("Low", "Medium", "High"):
            raise ValueError("stress_level must be Low, Medium or High")
        return value


def severity_label(score):
    if score < 10:
        return "Very Mild"
    if score < 20:
        return "Mild"
    if score < 35:
        return "Moderate"
    return "Severe"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: PatientInput):
    data = patient.model_dump()

    # estimated voice measurements from the symptom ratings
    row = generate_voice_features(data)

    # motor UPDRS estimate: twice the sum of the five motor ratings
    motor_updrs = 2 * (
        patient.tremor
        + patient.rigidity
        + patient.bradykinesia
        + patient.balance
        + patient.walking_difficulty
    )
    row["age"] = patient.age
    row["sex"] = 1 if patient.gender == "female" else 0  # UCI coding: 0 male, 1 female
    row["motor_UPDRS"] = motor_updrs

    # columns must be in the same order as during training
    frame = pd.DataFrame([row])[features]
    scaled = scaler.transform(frame)

    score = round(max(float(model.predict(scaled)[0]), 0.0), 2)
    level = severity_label(score)
    patient_id = storage.save_prediction(patient.age, patient.gender, score, level)

    return {
        "patient_id": patient_id,
        "updrs_score": score,
        "severity": level,
        "model_r2": model_r2_percent,
    }


@app.get("/stats")
def stats():
    return {
        "total_patients": len(storage.read_history()),
        "model_name": metrics["deployed_model"],
        "r2_score": metrics["subject_split"]["XGBoost"]["r2"],
        "feature_count": metrics["dataset"]["features"],
    }


@app.get("/model-info")
def model_info():
    xgb = metrics["subject_split"]["XGBoost"]  # unseen-patient results
    return {
        "model": metrics["deployed_model"],
        "r2": xgb["r2"],
        "mae": xgb["mae"],
        "rmse": xgb["rmse"],
        "best_params": metrics["best_params"],
        **metrics["dataset"],
    }


@app.get("/feature-importances")
def feature_importances():
    return metrics["feature_importance"]


@app.get("/shap-importances")
def shap_importances():
    return metrics["shap_importance"]


@app.get("/model-comparison")
def model_comparison():
    table = []
    for name, result in metrics["random_split"].items():
        table.append(
            {
                "model": name,
                "r2": result["r2"],
                "mae": result["mae"],
                "rmse": result["rmse"],
                "cv_r2": result["cv_r2_mean"],
                "cv_r2_std": result["cv_r2_std"],
                "subject_split_r2": metrics["subject_split"][name]["r2"],
                "subject_split_mae": metrics["subject_split"][name]["mae"],
            }
        )
    return table


@app.get("/prediction-plot")
def prediction_plot(limit: int = 50):
    results = pd.read_csv(MODEL_DIR / "prediction_results.csv").head(limit)
    return results.round(2).to_dict(orient="records")


@app.get("/dataset-preview")
def dataset_preview(rows: int = 10):
    if not DATA_FILE.exists():
        raise HTTPException(status_code=404, detail="Dataset file not found on the server")
    return pd.read_csv(DATA_FILE).head(rows).to_dict(orient="records")


@app.get("/history")
def history():
    return storage.read_history()


@app.delete("/history/{patient_id}")
def delete_history(patient_id: str):
    if not storage.delete_prediction(patient_id):
        raise HTTPException(status_code=404, detail="Patient record not found")
    return {"deleted": patient_id}
