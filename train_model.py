"""Train the model and save everything the API needs into model.joblib.

Usage:  python train_model.py --data input/train.csv
"""
import argparse
import gc

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from features import CATEGORICAL, NUMERIC, prepare_features

THRESHOLD = 0.15  # best-F1 threshold found in the notebook


def make_classifier():
    try:  # same model as the notebook
        from xgboost import XGBClassifier
        print("Using XGBoost")
        return XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.03, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, gamma=0.1, reg_alpha=0.1, reg_lambda=2,
            eval_metric="auc", random_state=42, n_jobs=-1,
        )
    except ImportError:  # fallback so the script still runs without xgboost
        from sklearn.ensemble import HistGradientBoostingClassifier
        print("xgboost not installed -> using sklearn HistGradientBoosting instead")
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=450, max_depth=4,
            l2_regularization=2.0, min_samples_leaf=50, random_state=42,
        )


def make_pipeline():
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
    ])
    pre = ColumnTransformer(
        [("num", "passthrough", NUMERIC), ("cat", cat, CATEGORICAL)],
        sparse_threshold=0,
    )
    return Pipeline([("preprocessor", pre), ("classifier", make_classifier())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="input/train.csv")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    raw = pd.read_csv(args.data)
    y = raw["TARGET"].copy()
    categories = {c: sorted(raw[c].dropna().unique().tolist()) for c in CATEGORICAL}
    X = prepare_features(raw)
    del raw
    X[NUMERIC] = X[NUMERIC].astype("float32")
    gc.collect()

    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = make_pipeline().fit(X_tr, y_tr)
    auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
    print(f"Validation ROC-AUC: {auc:.4f}")

    del model, X_tr, X_va, y_tr, y_va
    gc.collect()
    model = make_pipeline().fit(X, y)  # final model on all the data
    joblib.dump({"pipeline": model, "threshold": THRESHOLD,
                 "categories": categories, "val_auc": round(float(auc), 4)}, args.out)
    print("Saved ->", args.out)
