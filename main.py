import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# =============================================================================
# CONFIG
# =============================================================================
TIMESTEPS = 30
NUM_FEATURES = 11

FEATURES = [
    "cam_count", "cam_duration", "cam_bg_ratio",
    "loc_freq", "loc_bg_ratio",
    "mic_duration", "mic_bg_flag",
    "data_upload", "data_download",
    "bg_data", "reserved"
]

LABELS = ["Low Risk", "Medium Risk", "High Risk"]

# Absolute paths so the server works no matter which folder it is started from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "lstm_permission_model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

# Class names the Android app expects in the "label" field
APP_LABELS = ["Safe", "Suspicious", "Dangerous"]

# =============================================================================
# LOAD MODEL
# =============================================================================
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# =============================================================================
# API
# =============================================================================
app = FastAPI(title="Permission Abuse Detection API")


@app.get("/", tags=["Health"])
def root():
    return {"status": "running", "service": "ShieldUp AI API"}

# =============================================================================
# SCHEMAS
# =============================================================================
class Event(BaseModel):
    cam_count: float
    cam_duration: float
    cam_bg_ratio: float
    loc_freq: float
    loc_bg_ratio: float
    mic_duration: float
    mic_bg_flag: int
    data_upload: float
    data_download: float
    bg_data: float
    reserved: float = 0


class SessionRequest(BaseModel):
    session_id: str
    events: List[Event]


# =============================================================================
# PREPROCESSING (SAME AS INFERENCE)
# =============================================================================
def smart_pad_session(session: np.ndarray) -> np.ndarray:
    """
    Pad or truncate session to exactly TIMESTEPS
    """
    if session.ndim != 2 or session.shape[1] != NUM_FEATURES:
        raise ValueError(f"Each timestep must have {NUM_FEATURES} features")

    # Truncate
    if session.shape[0] > TIMESTEPS:
        session = session[:TIMESTEPS]

    # Pad (repeat last timestep)
    if session.shape[0] < TIMESTEPS:
        pad = np.repeat(
            session[-1][np.newaxis, :],
            TIMESTEPS - session.shape[0],
            axis=0
        )
        session = np.vstack([session, pad])

    return session


def preprocess_session(session: np.ndarray) -> np.ndarray:
    """
    Full preprocessing pipeline (identical to inference)
    """
    session = smart_pad_session(session)

    # (1, T, F)
    x = session.reshape(1, TIMESTEPS, NUM_FEATURES)

    # Scale in 2D then reshape back
    x_2d = x.reshape(-1, NUM_FEATURES)
    x_scaled = scaler.transform(x_2d).reshape(1, TIMESTEPS, NUM_FEATURES)

    return x_scaled


# =============================================================================
# ENDPOINT
# =============================================================================
@app.post("/predict")
def predict_session(data: SessionRequest):

    if len(data.events) == 0:
        raise HTTPException(status_code=400, detail="Session has no events")

    # Convert events → numpy array
    session = np.array(
        [[getattr(e, f) for f in FEATURES] for e in data.events],
        dtype=float
    )

    try:
        x = preprocess_session(session)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Predict
    probs = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    p_safe, p_susp, p_dang = (round(float(p), 3) for p in probs[:3])

    # Response shape matches the Android app's PredictionResponse:
    #   prediction: Int, label: "Safe"/"Suspicious"/"Dangerous",
    #   probabilities: {safe, suspicious, dangerous}
    # The capitalised keys and risk_level are kept for anything that used the old format.
    return {
        "session_id": data.session_id,
        "prediction": pred_idx,
        "label": APP_LABELS[pred_idx],
        "risk_level": LABELS[pred_idx],
        "confidence": round(float(probs[pred_idx]), 3),
        "probabilities": {
            "safe": p_safe,
            "suspicious": p_susp,
            "dangerous": p_dang,
            "Safe": p_safe,
            "Suspicious": p_susp,
            "Dangerous": p_dang,
        },
    }
