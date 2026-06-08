"""Synthetic loan application dataset for fraud / First-Payment-Default analytics.

Each row is one loan application with attributes commonly used in synthetic-
identity-fraud detection (address velocity, SSN/PAN reuse signal, thin file,
employment tenure, device fingerprint reuse).

Target: `fpd_flag` = 1 if borrower missed the first scheduled payment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(123)

CHANNELS = ["Online", "Branch", "Partner"]
PRODUCTS = ["Credit Card", "Personal Loan", "Auto Loan"]


def generate_applications(n: int = 15000) -> pd.DataFrame:
    apply_dates = pd.date_range("2024-01-01", "2024-12-01", freq="D")
    df = pd.DataFrame(
        {
            "application_id": [f"A{str(i).zfill(7)}" for i in range(n)],
            "apply_date": RNG.choice(apply_dates, n),
            "channel": RNG.choice(CHANNELS, n, p=[0.55, 0.25, 0.20]),
            "product": RNG.choice(PRODUCTS, n, p=[0.50, 0.30, 0.20]),
            "applicant_age": RNG.integers(18, 75, n),
            "income_annual": RNG.lognormal(mean=10.8, sigma=0.45, size=n).round(2),
            "requested_amount": RNG.lognormal(mean=8.5, sigma=0.6, size=n).round(2),
            "fico_score": RNG.normal(700, 70, n).clip(540, 830).round().astype(int),
            "address_age_months": RNG.integers(0, 240, n),
            "employment_tenure_months": RNG.integers(0, 360, n),
            "n_inquiries_30d": RNG.poisson(2, n),
            # Velocity / reuse risk indicators
            "device_fp_reuse_count": RNG.poisson(0.4, n),  # how many other apps share device fingerprint
            "ssn_reuse_count": RNG.poisson(0.15, n),
            "address_velocity_30d": RNG.poisson(0.6, n),   # other apps from same address in 30d
            "thin_file_flag": RNG.choice([0, 1], n, p=[0.85, 0.15]),
        }
    )

    # Latent fraud probability based on signals.
    score = (
        0.55 * df["device_fp_reuse_count"]
        + 0.95 * df["ssn_reuse_count"]
        + 0.40 * df["address_velocity_30d"]
        + 0.60 * df["thin_file_flag"]
        + 0.08 * (df["n_inquiries_30d"] > 4).astype(int)
        + 0.0015 * (700 - df["fico_score"]).clip(lower=0)
        - 0.003 * np.log1p(df["employment_tenure_months"])
    )
    fraud_prob = 1 / (1 + np.exp(-(score - 2.0)))
    df["fraud_flag"] = (RNG.random(n) < fraud_prob).astype(int)

    # FPD is more likely if fraud, but also driven by FICO and inquiries.
    fpd_prob = np.where(
        df["fraud_flag"] == 1,
        0.75,
        0.02 + 0.0010 * (700 - df["fico_score"]).clip(lower=0) + 0.015 * df["n_inquiries_30d"],
    )
    df["fpd_flag"] = (RNG.random(n) < fpd_prob).astype(int)

    return df


def main() -> None:
    out = Path(__file__).resolve().parent
    df = generate_applications()
    df.to_csv(out / "applications.csv", index=False)
    print(f"Wrote {len(df):,} rows. Fraud rate: {df['fraud_flag'].mean():.2%} | FPD rate: {df['fpd_flag'].mean():.2%}")


if __name__ == "__main__":
    main()
