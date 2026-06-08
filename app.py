"""Fraud Detection & First-Payment-Default Analytics — Streamlit app.

Run: streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).parent))
from src.model import fpd_by_segment, synthetic_identity_score, train_fpd_model

DATA_PATH = Path(__file__).parent / "data" / "applications.csv"

st.set_page_config(page_title="Fraud & FPD Analytics", page_icon="FD", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error("Run: `python data/generate_data.py`")
        st.stop()
    return pd.read_csv(DATA_PATH, parse_dates=["apply_date"])


@st.cache_resource(show_spinner=False)
def get_model(df: pd.DataFrame):
    return train_fpd_model(df)


def main() -> None:
    st.title("Fraud Detection & First-Payment-Default Analytics")
    st.caption(
        "Identifies synthetic-identity-fraud risk and early-stage FPD trends on a "
        "synthetic loan-application dataset. Logistic-regression scorecard + heuristic SI score."
    )

    df = load()
    df["si_score"] = synthetic_identity_score(df)

    with st.sidebar:
        st.header("Filters")
        ch = st.multiselect("Channel", sorted(df["channel"].unique()),
                            default=list(df["channel"].unique()))
        pr = st.multiselect("Product", sorted(df["product"].unique()),
                            default=list(df["product"].unique()))

    df_f = df[df["channel"].isin(ch) & df["product"].isin(pr)]
    if df_f.empty:
        st.warning("No data matches filters.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Applications", f"{len(df_f):,}")
    c2.metric("Fraud rate", f"{df_f['fraud_flag'].mean()*100:.2f}%")
    c3.metric("FPD rate", f"{df_f['fpd_flag'].mean()*100:.2f}%")
    c4.metric("Avg request", f"${df_f['requested_amount'].mean():,.0f}")
    c5.metric("Avg FICO", f"{df_f['fico_score'].mean():.0f}")

    st.divider()

    t1, t2, t3, t4 = st.tabs(["FPD by segment", "Synthetic-ID score", "Model performance", "Triage queue"])

    with t1:
        c1, c2 = st.columns(2)
        seg_ch = fpd_by_segment(df_f, "channel")
        seg_pr = fpd_by_segment(df_f, "product")
        c1.plotly_chart(
            px.bar(seg_ch, x="channel", y=["fpd_rate", "fraud_rate"], barmode="group",
                   title="FPD & Fraud rates by channel")
            .update_yaxes(tickformat=".1%"),
            use_container_width=True,
        )
        c2.plotly_chart(
            px.bar(seg_pr, x="product", y=["fpd_rate", "fraud_rate"], barmode="group",
                   title="FPD & Fraud rates by product")
            .update_yaxes(tickformat=".1%"),
            use_container_width=True,
        )

    with t2:
        st.subheader("Synthetic-Identity heuristic score distribution")
        fig = px.histogram(df_f, x="si_score", color=df_f["fraud_flag"].map({0: "Genuine", 1: "Fraud"}),
                           barmode="overlay", nbins=40, opacity=0.7,
                           labels={"color": "Outcome"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            df_f.sort_values("si_score", ascending=False)[
                ["application_id", "channel", "product", "fico_score",
                 "device_fp_reuse_count", "ssn_reuse_count", "address_velocity_30d",
                 "si_score", "fraud_flag", "fpd_flag"]
            ].head(50),
            use_container_width=True,
        )

    with t3:
        res = get_model(df)
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC (test)", f"{res['auc']:.3f}")
        c1.write("Confusion matrix (test):")
        cm = res["confusion"]
        c1.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))
        c2.plotly_chart(
            px.bar(res["coef"].head(10), x="coef", y="feature", orientation="h",
                   title="Top features (|coef|)"),
            use_container_width=True,
        )

    with t4:
        st.subheader("High-risk applications — Triage queue")
        thresh = st.slider("Min synthetic-ID score", 0.0, 1.0, 0.4, 0.05)
        queue = df_f[df_f["si_score"] >= thresh].sort_values("si_score", ascending=False)
        st.caption(f"{len(queue):,} applications above threshold (≈ {len(queue) / len(df_f) * 100:.1f}% of volume)")
        st.dataframe(
            queue[
                ["application_id", "apply_date", "channel", "product", "requested_amount",
                 "fico_score", "device_fp_reuse_count", "ssn_reuse_count",
                 "address_velocity_30d", "si_score", "fpd_flag"]
            ].head(200),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
