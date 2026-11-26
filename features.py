"""Feature engineering shared by training AND serving (same code = no train/serve mismatch)."""
import numpy as np
import pandas as pd

RAW_NUMERIC = [
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "REGION_POPULATION_RELATIVE", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH", "OWN_CAR_AGE", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "DAYS_LAST_PHONE_CHANGE", "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
]
CATEGORICAL = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

NEW_NUMERIC = [
    "DAYS_EMPLOYED_ANOM", "OWN_CAR_AGE_HIGH",
    "EXT_SOURCE_COUNT", "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN",
    "EXT_SOURCE_1_MISSING", "EXT_SOURCE_2_MISSING", "EXT_SOURCE_3_MISSING", "OWN_CAR_AGE_MISSING",
    "AGE_YEARS", "EMPLOYED_YEARS", "EMPLOYED_TO_AGE", "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "CREDIT_GOODS_RATIO", "INCOME_PER_PERSON",
    "CHILDREN_RATIO",
]
NUMERIC = RAW_NUMERIC + NEW_NUMERIC
FEATURES = NUMERIC + CATEGORICAL


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw applicant rows -> model-ready features (same steps as the notebook)."""
    df = df.copy()

    # make sure every raw column exists and has a clean dtype (missing -> NaN)
    for c in RAW_NUMERIC + CATEGORICAL:
        if c not in df.columns:
            df[c] = np.nan
    df[RAW_NUMERIC] = df[RAW_NUMERIC].apply(pd.to_numeric, errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)

    # anomalies
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["OWN_CAR_AGE_HIGH"] = (df["OWN_CAR_AGE"] >= 64).astype(int)

    # external scores
    df["EXT_SOURCE_COUNT"] = df[EXT].notna().sum(axis=1)
    df["EXT_SOURCE_MEAN"] = df[EXT].mean(axis=1)
    df["EXT_SOURCE_MIN"] = df[EXT].min(axis=1)
    for c in EXT + ["OWN_CAR_AGE"]:
        df[c + "_MISSING"] = df[c].isnull().astype(int)

    # ratios
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365
    df["EMPLOYED_TO_AGE"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    fam = df["CNT_FAM_MEMBERS"].replace(0, np.nan)
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / fam
    df["CHILDREN_RATIO"] = df["CNT_CHILDREN"] / fam

    return df.replace([np.inf, -np.inf], np.nan)[FEATURES]
