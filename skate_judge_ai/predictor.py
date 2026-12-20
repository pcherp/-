"""Optional trained ML predictors for jump type / rotations / landing stability."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
JUMP_TYPE_MODEL = MODEL_DIR / "jump_type_model.joblib"
REVOLUTIONS_MODEL = MODEL_DIR / "revolutions_model.joblib"
LANDING_MODEL = MODEL_DIR / "landing_model.joblib"


def _load(path: Path):
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def predict_jump(pose_features: np.ndarray) -> dict:
    type_model = _load(JUMP_TYPE_MODEL)
    rev_model = _load(REVOLUTIONS_MODEL)
    result = {"jump_type": None, "revolutions": None, "confidence": None,
              "model_ready": bool(type_model and rev_model)}
    if type_model is None or rev_model is None:
        return result
    x = np.asarray(pose_features, dtype=np.float32).reshape(1, -1)
    type_prediction = type_model.predict(x)[0]
    rev_prediction = int(rev_model.predict(x)[0])
    probabilities = getattr(type_model, "predict_proba", None)
    confidence = float(np.max(probabilities(x))) if probabilities else None
    result.update({"jump_type": str(type_prediction), "revolutions": rev_prediction,
                   "confidence": confidence})
    return result


def predict_landing(pose_features: np.ndarray) -> dict:
    model = _load(LANDING_MODEL)
    if model is None:
        return {"model_ready": False, "label": None, "confidence": None}
    x = np.asarray(pose_features, dtype=np.float32).reshape(1, -1)
    label = str(model.predict(x)[0])
    probabilities = getattr(model, "predict_proba", None)
    confidence = float(np.max(probabilities(x))) if probabilities else None
    return {"model_ready": True, "label": label, "confidence": confidence}
