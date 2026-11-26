import joblib
import pandas as pd

from features import prepare_features


def load_bundle(path: str = "model.joblib") -> dict:
    return joblib.load(path)


def risk_level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "High"
    if p >= threshold / 2:
        return "Medium"
    return "Low"


def predict(bundle: dict, records: list) -> list:
    """records: list of dicts with raw applicant fields -> list of default probabilities."""
    X = prepare_features(pd.DataFrame(records))
    return bundle["pipeline"].predict_proba(X)[:, 1].tolist()
