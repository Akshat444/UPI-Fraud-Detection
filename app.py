
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib


# ============================================================
# TrustLayer Dashboard
# ============================================================

st.set_page_config(
    page_title="TrustLayer — UPI Fraud Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "fraud_detection.csv"
MODEL_FILE = BASE_DIR / "trustlayer_xgboost.pkl"
PREPROCESSOR_FILE = BASE_DIR / "trustlayer_preprocessor.pkl"
METRICS_FILE = BASE_DIR / "trustlayer_metrics.csv"
PREDICTIONS_FILE = BASE_DIR / "trustlayer_test_predictions.csv"
CONFIG_FILE = BASE_DIR / "trustlayer_config.json"
ABLATION_FILE = BASE_DIR / "trustlayer_ablation_results.csv"


# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .brand {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
    }

    .subtitle {
        color: #6b7280;
        margin-top: -8px;
        margin-bottom: 24px;
    }

    .risk-high {
        color: #b91c1c;
        font-weight: 800;
    }

    .risk-medium {
        color: #b45309;
        font-weight: 800;
    }

    .risk-low {
        color: #15803d;
        font-weight: 800;
    }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        padding: 14px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Helpers ----------
@st.cache_data
def load_csv(path_string):
    return pd.read_csv(path_string)


@st.cache_resource
def load_pickle(path_string):
    return joblib.load(path_string)


@st.cache_data
def load_json(path_string):
    with open(path_string, "r", encoding="utf-8") as f:
        return json.load(f)


def circular_hour_distance(a, b):
    diff = np.abs(a - b)
    return np.minimum(diff, 24 - diff)


def risk_band(score):
    if score >= 0.90:
        return "BLOCK"
    if score >= 0.70:
        return "COOLING-OFF"
    return "ALLOW"


def risk_label(score):
    if score >= 0.90:
        return "High"
    if score >= 0.70:
        return "Medium"
    return "Low"


def format_inr(value):
    try:
        return f"₹{value:,.0f}"
    except Exception:
        return "—"


def ensure_predictions(df):
    """
    Prefer the saved test predictions from 04_TrustLayer.
    If they are unavailable but the model + preprocessor exist,
    score the complete dataset using the saved artifacts.
    """
    pred = None

    if PREDICTIONS_FILE.exists():
        try:
            pred = load_csv(str(PREDICTIONS_FILE))
            if "fraud_probability" in pred.columns:
                return pred.copy(), "Saved TrustLayer test predictions"
        except Exception:
            pass

    if MODEL_FILE.exists() and PREPROCESSOR_FILE.exists():
        try:
            model = load_pickle(str(MODEL_FILE))
            preprocessor = load_pickle(str(PREPROCESSOR_FILE))

            config = {}
            if CONFIG_FILE.exists():
                config = load_json(str(CONFIG_FILE))

            features = config.get("all_features", [
                "avg_transaction_amount",
                "usual_transaction_hour",
                "transaction_amount",
                "merchant_category",
                "is_new_recipient",
                "amount_deviation",
                "transaction_hour",
                "hour_deviation",
                "session_duration_min",
                "call_active",
                "call_duration_min",
                "screen_share_active",
                "remote_access_active",
                "otp_delay_sec",
            ])

            working = df.copy()

            if (
                "transaction_hour" in working.columns
                and "usual_transaction_hour" in working.columns
            ):
                working["hour_deviation"] = circular_hour_distance(
                    working["transaction_hour"],
                    working["usual_transaction_hour"],
                )

            missing = [c for c in features if c not in working.columns]
            if missing:
                return None, f"Missing model features: {', '.join(missing)}"

            X = working[features].copy()
            Xp = preprocessor.transform(X)
            probabilities = model.predict_proba(Xp)[:, 1]

            scored = working.copy()
            scored["fraud_probability"] = probabilities

            threshold = float(config.get("best_threshold", 0.5))
            scored["prediction"] = (
                scored["fraud_probability"] >= threshold
            ).astype(int)

            return scored, "Live scoring using saved TrustLayer model"

        except Exception as exc:
            return None, f"Model scoring failed: {exc}"

    return None, "No prediction artifact or model/preprocessor found."


# ---------- Header ----------
st.markdown('<div class="brand">🛡️ TrustLayer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Context-aware UPI fraud monitoring dashboard · synthetic evaluation prototype</div>',
    unsafe_allow_html=True,
)


# ---------- Sidebar ----------
st.sidebar.header("Dashboard")

if not DATA_FILE.exists():
    st.error(
        "fraud_detection.csv was not found. Put the dataset in the same folder as app.py."
    )
    st.stop()

try:
    df = load_csv(str(DATA_FILE))
except Exception as exc:
    st.error(f"Could not load fraud_detection.csv: {exc}")
    st.stop()

# Dataset-derived filtering
filtered_df = df.copy()

st.sidebar.subheader("Filters")

if "merchant_category" in df.columns:
    merchant_options = sorted(df["merchant_category"].dropna().astype(str).unique())
    selected_merchants = st.sidebar.multiselect(
        "Merchant category",
        merchant_options,
        default=merchant_options,
    )
    filtered_df = filtered_df[
        filtered_df["merchant_category"].astype(str).isin(selected_merchants)
    ]

if "fraud_label" in df.columns:
    label_filter = st.sidebar.multiselect(
        "Actual class",
        ["Legitimate", "Fraud"],
        default=["Legitimate", "Fraud"],
    )
    allowed_labels = [0 if x == "Legitimate" else 1 for x in label_filter]
    filtered_df = filtered_df[filtered_df["fraud_label"].isin(allowed_labels)]

if "transaction_amount" in df.columns:
    min_amount = float(df["transaction_amount"].min())
    max_amount = float(df["transaction_amount"].max())
    amount_range = st.sidebar.slider(
        "Transaction amount",
        min_value=min_amount,
        max_value=max_amount,
        value=(min_amount, max_amount),
    )
    filtered_df = filtered_df[
        filtered_df["transaction_amount"].between(*amount_range)
    ]

# ---------- Predictions ----------
prediction_df, prediction_source = ensure_predictions(filtered_df)

if prediction_df is not None:
    working = prediction_df.copy()

    if "fraud_probability" not in working.columns and "prediction" in working.columns:
        working["fraud_probability"] = working["prediction"].astype(float)

    working["risk_score"] = working["fraud_probability"].clip(0, 1) * 100
    working["risk_band"] = working["risk_score"].apply(
        lambda x: risk_band(x / 100)
    )

    # The saved test predictions contain actual labels and predictions.
    if "prediction" not in working.columns:
        threshold = 0.50
        if CONFIG_FILE.exists():
            try:
                threshold = float(load_json(str(CONFIG_FILE)).get("best_threshold", 0.50))
            except Exception:
                pass
        working["prediction"] = (
            working["fraud_probability"] >= threshold
        ).astype(int)
else:
    working = filtered_df.copy()
    working["fraud_probability"] = np.nan
    working["risk_score"] = np.nan
    working["risk_band"] = "Unavailable"
    working["prediction"] = np.nan

st.caption(f"Data source: {prediction_source}")


# ---------- Top metrics ----------
total_transactions = len(working)

if "fraud_label" in working.columns and total_transactions:
    actual_fraud = int(working["fraud_label"].sum())
    fraud_rate = actual_fraud / total_transactions
else:
    actual_fraud = 0
    fraud_rate = 0

if working["fraud_probability"].notna().any():
    avg_risk = float(working["fraud_probability"].mean())
    predicted_high = int((working["fraud_probability"] >= 0.90).sum())
    predicted_medium = int(
        (
            (working["fraud_probability"] >= 0.70)
            & (working["fraud_probability"] < 0.90)
        ).sum()
    )
else:
    avg_risk = np.nan
    predicted_high = 0
    predicted_medium = 0

total_value = (
    float(working["transaction_amount"].sum())
    if "transaction_amount" in working.columns
    else 0
)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Transactions", f"{total_transactions:,}")
c2.metric("Actual fraud", f"{actual_fraud:,}")
c3.metric("Fraud rate", f"{fraud_rate:.2%}")
c4.metric(
    "Average risk",
    f"{avg_risk:.1%}" if not np.isnan(avg_risk) else "N/A",
)
c5.metric("Transaction value", format_inr(total_value))


# ---------- Main dashboard ----------
st.divider()

left, right = st.columns([1.4, 1])

with left:
    st.subheader("Risk distribution")

    if working["fraud_probability"].notna().any():
        hist = px.histogram(
            working,
            x="risk_score",
            nbins=25,
            labels={"risk_score": "Risk score", "count": "Transactions"},
        )
        hist.add_vline(x=70, line_dash="dash", annotation_text="Cooling-off")
        hist.add_vline(x=90, line_dash="dash", annotation_text="Block")
        hist.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(hist, use_container_width=True)
    else:
        st.info("Risk scores are unavailable until the TrustLayer model artifacts are placed beside app.py.")

with right:
    st.subheader("Intervention decisions")

    if working["fraud_probability"].notna().any():
        bands = (
            working["risk_band"]
            .value_counts()
            .reindex(["ALLOW", "COOLING-OFF", "BLOCK"])
            .fillna(0)
            .reset_index()
        )
        bands.columns = ["decision", "count"]

        fig = px.pie(
            bands,
            names="decision",
            values="count",
            hole=0.55,
        )
        fig.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No intervention scores available.")


# ---------- Context signals ----------
st.subheader("Contextual risk signals")

signal_cols = [
    ("call_active", "Active calls"),
    ("screen_share_active", "Screen sharing"),
    ("remote_access_active", "Remote access"),
    ("is_new_recipient", "New recipient"),
]

signal_values = []

for col, label in signal_cols:
    if col in working.columns:
        value = pd.to_numeric(working[col], errors="coerce").fillna(0).mean()
        signal_values.append(
            {"Signal": label, "Rate": value * 100}
        )

if signal_values:
    signal_df = pd.DataFrame(signal_values)
    fig = px.bar(
        signal_df,
        x="Rate",
        y="Signal",
        orientation="h",
        text=signal_df["Rate"].map(lambda x: f"{x:.1f}%"),
        labels={"Rate": "Transactions (%)"},
    )
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Context signal columns were not found in the dataset.")


# ---------- Risk by context ----------
st.subheader("Risk by session context")

context_rows = []

for col, label in [
    ("call_active", "Call active"),
    ("screen_share_active", "Screen sharing"),
    ("remote_access_active", "Remote access"),
    ("is_new_recipient", "New recipient"),
]:
    if col in working.columns and working["fraud_probability"].notna().any():
        temp = working.copy()
        temp["_signal"] = pd.to_numeric(temp[col], errors="coerce").fillna(0)
        for value, name in [(0, "No"), (1, "Yes")]:
            subset = temp[temp["_signal"] == value]
            if len(subset):
                context_rows.append(
                    {
                        "Signal": label,
                        "State": name,
                        "Average risk": subset["fraud_probability"].mean() * 100,
                        "Transactions": len(subset),
                    }
                )

if context_rows:
    context_df = pd.DataFrame(context_rows)
    fig = px.bar(
        context_df,
        x="Signal",
        y="Average risk",
        color="State",
        barmode="group",
        hover_data=["Transactions"],
        labels={"Average risk": "Average risk score"},
    )
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)


# ---------- Model performance ----------
st.divider()
st.subheader("Model performance")

metrics_df = None

if METRICS_FILE.exists():
    try:
        metrics_df = load_csv(str(METRICS_FILE))
    except Exception:
        metrics_df = None

if metrics_df is not None and len(metrics_df):
    metric_cols = [
        c for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        if c in metrics_df.columns
    ]

    if metric_cols:
        cols = st.columns(len(metric_cols))
        row = metrics_df.iloc[0]

        for col, metric in zip(cols, metric_cols):
            value = row[metric]
            col.metric(metric.replace("_", " ").upper(), f"{float(value):.3f}")

        st.caption(
            "These metrics are loaded from the saved TrustLayer evaluation artifact."
        )
else:
    st.info("trustlayer_metrics.csv not found. Model metrics will appear after running 04_TrustLayer.ipynb.")


# ---------- Transaction explorer ----------
st.divider()
st.subheader("High-risk transaction explorer")

explorer = working.copy()

if "fraud_probability" in explorer.columns:
    explorer = explorer.sort_values(
        "fraud_probability",
        ascending=False,
        na_position="last",
    )

display_cols = [
    c for c in [
        "transaction_id",
        "user_id",
        "transaction_amount",
        "merchant_category",
        "is_new_recipient",
        "call_active",
        "screen_share_active",
        "remote_access_active",
        "otp_delay_sec",
        "fraud_probability",
        "risk_band",
        "fraud_label",
        "prediction",
        "scenario",
    ]
    if c in explorer.columns
]

if display_cols:
    table = explorer[display_cols].head(100).copy()

    if "fraud_probability" in table.columns:
        table["fraud_probability"] = table["fraud_probability"].map(
            lambda x: f"{x:.1%}" if pd.notna(x) else "—"
        )

    if "transaction_amount" in table.columns:
        table["transaction_amount"] = table["transaction_amount"].map(format_inr)

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.warning("No displayable transaction columns were found.")


# ---------- Selected transaction ----------
st.subheader("Transaction investigation")

if "transaction_id" in working.columns and len(working):
    ids = working["transaction_id"].astype(str).tolist()
    selected_id = st.selectbox("Select transaction", ids)

    selected = working[
        working["transaction_id"].astype(str) == selected_id
    ].iloc[0]

    score = selected.get("fraud_probability", np.nan)

    a, b, c = st.columns(3)

    if pd.notna(score):
        a.metric("Risk score", f"{score:.1%}")
        b.metric("Decision", risk_band(float(score)))
        c.metric("Prediction", "Fraud" if selected.get("prediction", 0) == 1 else "Legitimate")
    else:
        a.metric("Risk score", "N/A")
        b.metric("Decision", "Unavailable")
        c.metric("Prediction", "Unavailable")

    detail_cols = st.columns(4)

    details = [
        ("Amount", format_inr(selected.get("transaction_amount", np.nan))),
        ("Merchant", str(selected.get("merchant_category", "—"))),
        ("New recipient", str(selected.get("is_new_recipient", "—"))),
        ("Transaction hour", str(selected.get("transaction_hour", "—"))),
        ("Call active", str(selected.get("call_active", "—"))),
        ("Call duration", str(selected.get("call_duration_min", "—"))),
        ("Screen sharing", str(selected.get("screen_share_active", "—"))),
        ("Remote access", str(selected.get("remote_access_active", "—"))),
    ]

    for i, (label, value) in enumerate(details):
        detail_cols[i % 4].markdown(f"**{label}**  \n{value}")

    # Explainable context flags
    reasons = []

    if selected.get("is_new_recipient", 0) == 1:
        reasons.append("New recipient")

    if selected.get("call_active", 0) == 1:
        reasons.append("Active call during transaction")

    if selected.get("screen_share_active", 0) == 1:
        reasons.append("Screen sharing active")

    if selected.get("remote_access_active", 0) == 1:
        reasons.append("Remote access active")

    if pd.notna(selected.get("otp_delay_sec", np.nan)):
        try:
            if float(selected["otp_delay_sec"]) <= 5:
                reasons.append("Short OTP entry delay")
        except Exception:
            pass

    if pd.notna(selected.get("amount_deviation", np.nan)):
        try:
            if float(selected["amount_deviation"]) >= 2:
                reasons.append("Large amount deviation")
        except Exception:
            pass

    if reasons:
        st.markdown("**Observed risk signals**")
        for reason in reasons:
            st.write(f"• {reason}")
    else:
        st.info("No additional rule-based context flags were detected.")


# ---------- Ablation ----------
if ABLATION_FILE.exists():
    st.divider()
    st.subheader("TrustLayer feature ablation")

    try:
        ablation = load_csv(str(ABLATION_FILE))

        metric_candidates = [
            c for c in ["precision", "recall", "f1", "roc_auc", "pr_auc"]
            if c in ablation.columns
        ]

        if "model" in ablation.columns and metric_candidates:
            melted = ablation.melt(
                id_vars=["model"],
                value_vars=metric_candidates,
                var_name="metric",
                value_name="score",
            )

            fig = px.bar(
                melted,
                x="model",
                y="score",
                color="metric",
                barmode="group",
                labels={"score": "Score"},
            )
            fig.update_layout(
                height=420,
                yaxis_range=[0, 1.05],
            )
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                ablation.round(4),
                use_container_width=True,
                hide_index=True,
            )
    except Exception as exc:
        st.warning(f"Could not load ablation results: {exc}")


# ---------- Footer ----------
st.divider()
st.caption(
    "TrustLayer current review: context-aware fraud detection evaluated on synthetic session data. "
    "CoerceSim is not included in this version."
)
