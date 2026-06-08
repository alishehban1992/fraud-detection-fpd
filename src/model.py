"""Simple logistic-regression fraud / FPD scoring model with rule-based fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "fico_score",
    "address_age_months",
    "employment_tenure_months",
    "n_inquiries_30d",
    "device_fp_reuse_count",
    "ssn_reuse_count",
    "address_velocity_30d",
    "thin_file_flag",
    "income_annual",
    "requested_amount",
]


def train_fpd_model(df: pd.DataFrame, target: str = "fpd_flag") -> dict:
    X = df[FEATURES].astype(float)
    y = df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, p)
    yhat = (p >= 0.5).astype(int)
    cm = confusion_matrix(yte, yhat)
    coef = pd.DataFrame(
        {"feature": FEATURES, "coef": pipe.named_steps["clf"].coef_[0]}
    ).sort_values("coef", key=abs, ascending=False)
    return {"model": pipe, "auc": round(float(auc), 4), "confusion": cm, "coef": coef}


def synthetic_identity_score(df: pd.DataFrame) -> pd.Series:
    """Heuristic synthetic-identity risk score (0-1) using reuse / velocity signals."""
    s = (
        0.35 * np.minimum(df["device_fp_reuse_count"], 5) / 5
        + 0.35 * np.minimum(df["ssn_reuse_count"], 3) / 3
        + 0.20 * np.minimum(df["address_velocity_30d"], 5) / 5
        + 0.10 * df["thin_file_flag"]
    )
    return s.clip(0, 1).round(3)


def fpd_by_segment(df: pd.DataFrame, by: str) -> pd.DataFrame:
    grp = (
        df.groupby(by, as_index=False)
        .agg(applications=("application_id", "nunique"),
             fpd_rate=("fpd_flag", "mean"),
             fraud_rate=("fraud_flag", "mean"))
    )
    grp["fpd_rate"] = grp["fpd_rate"].round(4)
    grp["fraud_rate"] = grp["fraud_rate"].round(4)
    return grp.sort_values("fpd_rate", ascending=False)
