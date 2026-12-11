"""Real-time offline URL prediction module using the trained best ML model."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from src.feature_extraction import (
    FEATURE_COLUMNS,
    analyze_url_patterns,
    extract_url_features,
    validate_url,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "models" / "evaluation_summary.json"


def load_model_and_metadata(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    summary_path: Path | str = DEFAULT_SUMMARY_PATH,
) -> tuple[Any, Dict[str, Any]]:
    """Load the persisted best model and its evaluation metadata."""
    m_path = Path(model_path)
    if not m_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{m_path}'. Run 'python -m src.model_training' first."
        )
    model = joblib.load(m_path)

    metadata: Dict[str, Any] = {}
    s_path = Path(summary_path)
    if s_path.exists():
        with open(s_path, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    return model, metadata


def predict_url(
    url: str,
    model: Any | None = None,
    metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Validate a URL, extract its lexical features locally, and return prediction details."""
    is_valid, error_msg = validate_url(url)
    if not is_valid:
        raise ValueError(error_msg)

    if model is None:
        model, loaded_meta = load_model_and_metadata()
        if metadata is None:
            metadata = loaded_meta

    cleaned_url = url.strip()
    features = extract_url_features(cleaned_url)
    feature_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    pred_label = int(model.predict(feature_df)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feature_df)[0]
        legit_prob = float(probs[0])
        mal_prob = float(probs[1])
        supports_probability = True
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(feature_df)[0])
        mal_prob = 1.0 / (1.0 + math.exp(-score))
        legit_prob = 1.0 - mal_prob
        supports_probability = True
    else:
        mal_prob = float(pred_label)
        legit_prob = 1.0 - mal_prob
        supports_probability = False

    prediction_text = "Malicious" if pred_label == 1 else "Legitimate"
    confidence = mal_prob if pred_label == 1 else legit_prob
    analysis = analyze_url_patterns(cleaned_url, features)

    model_name = (metadata or {}).get("best_model_name", type(model).__name__)

    return {
        "url": cleaned_url,
        "label": pred_label,
        "prediction": prediction_text,
        "confidence": round(confidence, 4),
        "malicious_probability": round(mal_prob, 4),
        "legitimate_probability": round(legit_prob, 4),
        "supports_probability": supports_probability,
        "model_name": model_name,
        "features": features,
        "analysis": analysis,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


if __name__ == "__main__":
    sample_urls = [
        "en.wikipedia.org/wiki/Python",
        "https://www.google.com",
        "http://192.168.1.1/login.php?verify=account",
        "http://paypal-secure-verify.tk/signin/update",
    ]
    loaded_model, loaded_meta = load_model_and_metadata()
    for test_url in sample_urls:
        res = predict_url(test_url, model=loaded_model, metadata=loaded_meta)
        print(
            f"{res['url']:48s} -> {res['prediction']:10s} "
            f"(confidence={res['confidence']:.2%}, P_mal={res['malicious_probability']:.2%})"
        )
