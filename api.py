"""FastAPI service.   Run:  uvicorn api:app --reload"""
import os
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from predictor import load_bundle, predict, risk_level

bundle = load_bundle(os.getenv("MODEL_PATH", "model.joblib"))
app = FastAPI(title="Home Credit Default Risk API")


class Applicant(BaseModel):
    """Raw dataset columns. Everything is optional: a missing value is imputed by the model."""
    NAME_CONTRACT_TYPE: Optional[str] = None
    CODE_GENDER: Optional[str] = None
    CNT_CHILDREN: Optional[float] = None
    AMT_INCOME_TOTAL: Optional[float] = None
    AMT_CREDIT: Optional[float] = None
    AMT_ANNUITY: Optional[float] = None
    AMT_GOODS_PRICE: Optional[float] = None
    NAME_INCOME_TYPE: Optional[str] = None
    NAME_EDUCATION_TYPE: Optional[str] = None
    NAME_FAMILY_STATUS: Optional[str] = None
    NAME_HOUSING_TYPE: Optional[str] = None
    REGION_POPULATION_RELATIVE: Optional[float] = None
    DAYS_BIRTH: Optional[float] = None
    DAYS_EMPLOYED: Optional[float] = None
    DAYS_REGISTRATION: Optional[float] = None
    DAYS_ID_PUBLISH: Optional[float] = None
    OWN_CAR_AGE: Optional[float] = None
    FLAG_EMP_PHONE: Optional[float] = None
    FLAG_WORK_PHONE: Optional[float] = None
    OCCUPATION_TYPE: Optional[str] = None
    CNT_FAM_MEMBERS: Optional[float] = None
    REGION_RATING_CLIENT: Optional[float] = None
    ORGANIZATION_TYPE: Optional[str] = None
    EXT_SOURCE_1: Optional[float] = None
    EXT_SOURCE_2: Optional[float] = None
    EXT_SOURCE_3: Optional[float] = None
    DAYS_LAST_PHONE_CHANGE: Optional[float] = None
    AMT_REQ_CREDIT_BUREAU_HOUR: Optional[float] = None
    AMT_REQ_CREDIT_BUREAU_MON: Optional[float] = None
    AMT_REQ_CREDIT_BUREAU_QRT: Optional[float] = None
    AMT_REQ_CREDIT_BUREAU_YEAR: Optional[float] = None


def _result(p: float) -> dict:
    return {"probability": round(p, 4), "risk": risk_level(p, bundle["threshold"])}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
def meta():
    return {"threshold": bundle["threshold"], "val_auc": bundle["val_auc"],
            "categories": bundle["categories"]}


@app.post("/predict")
def predict_one(applicant: Applicant):
    return _result(predict(bundle, [applicant.model_dump()])[0])


@app.post("/predict_batch")
def predict_many(applicants: List[Applicant]):
    probs = predict(bundle, [a.model_dump() for a in applicants])
    return [_result(p) for p in probs]
