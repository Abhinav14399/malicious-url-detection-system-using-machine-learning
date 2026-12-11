"""Streamlit Web Application for the Malicious URL Detection System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.feature_extraction import FEATURE_COLUMNS, FEATURE_LABELS
from src.prediction import load_model_and_metadata, predict_url

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "cleaned_urls.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"

st.set_page_config(
    page_title="Malicious URL Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for status badges and cards
st.markdown(
    """
    <style>
    .result-card {
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-legit {
        background-color: rgba(22, 163, 74, 0.12);
        border-color: #16a34a;
    }
    .result-malicious {
        background-color: rgba(220, 38, 38, 0.12);
        border-color: #dc2626;
    }
    .result-title-legit {
        color: #15803d;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
    }
    .result-title-malicious {
        color: #b91c1c;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0;
    }
    .small-muted {
        color: #6b7280;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_bundle() -> tuple[Any, Dict[str, Any]]:
    """Load and cache the best trained model and evaluation metadata."""
    return load_model_and_metadata()


@st.cache_data
def get_comparison_table() -> pd.DataFrame:
    """Load model comparison metrics table."""
    csv_path = MODELS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data
def get_feature_importance_table() -> pd.DataFrame:
    """Load Random Forest feature importance table."""
    csv_path = MODELS_DIR / "feature_importance.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_data
def get_cleaned_dataset() -> pd.DataFrame:
    """Load the cleaned URL dataset for interactive browsing."""
    if not DATASET_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATASET_PATH)


def init_session_state() -> None:
    """Initialize session state keys."""
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""


def append_history(result: Dict[str, Any]) -> None:
    """Append a prediction result to the session history list."""
    row: Dict[str, Any] = {
        "Timestamp": result["timestamp"],
        "URL": result["url"],
        "Prediction": result["prediction"],
        "Confidence (%)": round(result["confidence"] * 100, 2),
        "Malicious Prob (%)": round(result["malicious_probability"] * 100, 2),
        "Legitimate Prob (%)": round(result["legitimate_probability"] * 100, 2),
        "Model": result["model_name"],
        "Matched Keywords": ", ".join(result["analysis"]["matched_keywords"]) or "None",
    }
    for col in FEATURE_COLUMNS:
        row[FEATURE_LABELS[col]] = result["features"][col]
    st.session_state["history"].insert(0, row)


def render_sidebar(metadata: Dict[str, Any]) -> None:
    """Render sidebar with system summary, quick examples, and disclaimer."""
    with st.sidebar:
        st.header("System Overview")
        best_name = metadata.get("best_model_name", "N/A")
        train_n = metadata.get("train_samples", 0)
        test_n = metadata.get("test_samples", 0)

        st.metric("Active Model", best_name)
        col1, col2 = st.columns(2)
        col1.metric("Train URLs", f"{train_n:,}")
        col2.metric("Test URLs", f"{test_n:,}")

        st.divider()
        st.subheader("Sample Test URLs")
        st.caption("Click a sample to populate the scanner input:")

        samples = {
            "Legitimate: Wikipedia": "en.wikipedia.org/wiki/Python",
            "Legitimate: GitHub": "github.com/scikit-learn/scikit-learn",
            "Legitimate: Amazon": "amazon.com/dp/B09G9FPHY6",
            "Suspicious: IP + Login": "http://192.168.1.1/login.php?verify=account",
            "Suspicious: Phishing TLD": "http://paypal-secure-verify.tk/signin/update",
            "Suspicious: Shortener + @": "http://bit.ly/free-bonus@verify-account.xyz",
        }
        for label, sample_url in samples.items():
            if st.button(label, key=f"sample_{label}", width="stretch"):
                st.session_state["url_input"] = sample_url

        st.divider()
        st.warning(
            "**Important Disclaimer:** Predictions are generated solely from local lexical URL "
            "features using learned statistical patterns—without opening or fetching the URL. "
            "No ML model can guarantee a URL is 100% safe; false positives and false negatives "
            "can occur (for example, `malicious_phish.csv` benign samples frequently omit `https://`)."
        )


def render_scanner_tab(model: Any, metadata: Dict[str, Any]) -> None:
    """Render the real-time URL scanner and explainability interface."""
    st.subheader("Real-Time URL Threat Analyzer")
    st.write(
        "Enter a URL below to inspect its structural and lexical properties locally. "
        "The system **never connects to or opens** the submitted URL."
    )

    with st.form("url_scanner_form", clear_on_submit=False):
        url_text = st.text_input(
            "Enter URL to Analyze",
            key="url_input",
            placeholder="e.g., en.wikipedia.org/wiki/Machine_learning or http://192.168.1.1/login.php",
        )
        submitted = st.form_submit_button("Analyze URL", type="primary")

    if submitted:
        try:
            result = predict_url(url_text, model=model, metadata=metadata)
            st.session_state["last_result"] = result
            append_history(result)
        except ValueError as err:
            st.error(f"Validation Error: {err}")
            return

    result = st.session_state.get("last_result")
    if not result:
        st.info("Submit a URL above (or choose a sample from the sidebar) to view prediction results.")
        return

    is_malicious = result["label"] == 1
    card_cls = "result-malicious" if is_malicious else "result-legit"
    title_cls = "result-title-malicious" if is_malicious else "result-title-legit"
    status_icon = "🚨" if is_malicious else "✅"
    status_desc = (
        "Warning: This URL exhibits patterns associated with malicious, phishing, malware, or defacement URLs."
        if is_malicious
        else "This URL aligns with benign/legitimate structural patterns learned by the model."
    )

    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <p class="{title_cls}">{status_icon} Prediction: {result['prediction'].upper()}</p>
            <p style="margin: 0.4rem 0 0.2rem 0;"><strong>Target URL:</strong> <code>{result['url']}</code></p>
            <p style="margin: 0;">{status_desc}</p>
            <p class="small-muted" style="margin-top: 0.5rem;">
                Model: {result['model_name']} | Evaluated at: {result['timestamp']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Confidence and probability breakdown
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction Confidence", f"{result['confidence'] * 100:.2f}%")
    m2.metric("Legitimate Probability", f"{result['legitimate_probability'] * 100:.2f}%")
    m3.metric("Malicious Probability", f"{result['malicious_probability'] * 100:.2f}%")

    st.caption("Malicious Risk Score")
    st.progress(min(max(result["malicious_probability"], 0.0), 1.0))

    # Feature-based explanation
    st.markdown("### Why Was This URL Classified This Way?")
    analysis = result["analysis"]
    exp_col1, exp_col2 = st.columns(2)

    with exp_col1:
        st.markdown("**Detected Suspicious / Risk Indicators**")
        if analysis["risk_factors"]:
            for item in analysis["risk_factors"]:
                st.markdown(f"- 🔴 {item}")
        else:
            st.markdown("- 🟢 No high-risk lexical red flags detected.")

    with exp_col2:
        st.markdown("**Observed Benign / Protective Indicators**")
        if analysis["protective_factors"]:
            for item in analysis["protective_factors"]:
                st.markdown(f"- 🟢 {item}")
        else:
            st.markdown("- ⚪ Few standard benign indicators observed.")

    # Extracted features table
    st.markdown("### Extracted URL Features")
    feats = result["features"]
    binary_keys = {
        "has_ip_address",
        "has_https",
        "has_url_shortener",
        "has_at_symbol",
        "has_suspicious_port",
        "has_encoded_chars",
        "has_suspicious_tld",
    }

    rows: List[Dict[str, str]] = []
    for col in FEATURE_COLUMNS:
        val = feats[col]
        if col in binary_keys:
            display_val = "Yes (1)" if int(val) == 1 else "No (0)"
        elif isinstance(val, float) and not val.is_integer():
            display_val = f"{val:.4f}"
        else:
            display_val = str(int(val) if isinstance(val, (int, float)) else val)
        rows.append({"Feature": FEATURE_LABELS[col], "Feature Key": col, "Extracted Value": display_val})

    feat_df = pd.DataFrame(rows)
    st.dataframe(feat_df, width="stretch", hide_index=True)


def render_dashboard_tab(metadata: Dict[str, Any]) -> None:
    """Render model comparison metrics, ROC curves, confusion matrices, and feature importance."""
    st.subheader("Model Performance & Evaluation Dashboard")

    best_name = metadata.get("best_model_name", "N/A")
    rationale = metadata.get("selection_rationale", "")
    if rationale:
        st.success(f"**Best Model Selected: {best_name}** — {rationale}")

    # Dataset Breakdown
    ds_sum = metadata.get("dataset_summary", {})
    type_dist = ds_sum.get("type_distribution", {})
    if ds_sum:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Dataset Rows", f"{ds_sum.get('raw_rows', 0):,}")
        c2.metric("Unique Cleaned URLs", f"{ds_sum.get('after_deduplication', 0):,}")
        c3.metric("Duplicates Removed", f"{ds_sum.get('duplicates_removed', 0):,}")
        c4.metric("Extracted Features", f"{len(FEATURE_COLUMNS)}")

    if type_dist:
        st.markdown("#### Dataset Category Distribution (Cleaned Unique URLs)")
        dist_df = pd.DataFrame(
            [{"Category": k.title(), "Count": v} for k, v in type_dist.items()]
        )
        col_chart, col_table = st.columns([2, 1])
        with col_chart:
            fig, ax = plt.subplots(figsize=(7, 3.4))
            sns.barplot(data=dist_df, x="Category", y="Count", hue="Category", palette="Set2", legend=False, ax=ax)
            ax.set_title("URL Counts by Category")
            ax.set_ylabel("Number of URLs")
            for container in ax.containers:
                ax.bar_label(container, fmt="%d")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_table:
            dist_df["Share (%)"] = (dist_df["Count"] / dist_df["Count"].sum() * 100).round(2)
            st.dataframe(dist_df, width="stretch", hide_index=True)

    # Model Comparison Table
    comp_df = get_comparison_table()
    if not comp_df.empty:
        st.markdown("#### Model Evaluation Comparison (Stratified 20% Test Set)")
        st.dataframe(comp_df, width="stretch", hide_index=True)

    # Comparison & ROC Plots
    plot_col1, plot_col2 = st.columns(2)
    comp_img = PLOTS_DIR / "model_comparison.png"
    roc_img = PLOTS_DIR / "roc_curves.png"
    with plot_col1:
        st.markdown("#### Metric Comparison Chart")
        if comp_img.exists():
            st.image(str(comp_img), width="stretch")
    with plot_col2:
        st.markdown("#### ROC-AUC Curves")
        if roc_img.exists():
            st.image(str(roc_img), width="stretch")

    # Confusion Matrix Explorer
    cm_map = metadata.get("confusion_matrices", {})
    if cm_map:
        st.markdown("#### Confusion Matrices")
        cm_tab1, cm_tab2 = st.tabs(["Interactive Model Confusion Matrix", "All Models Grid"])
        with cm_tab1:
            selected_model = st.selectbox("Select Model", list(cm_map.keys()))
            cm = np.array(cm_map[selected_model])
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Legitimate (0)", "Malicious (1)"],
                yticklabels=["Legitimate (0)", "Malicious (1)"],
                ax=ax_cm,
            )
            ax_cm.set_title(f"Confusion Matrix — {selected_model}")
            ax_cm.set_xlabel("Predicted Label")
            ax_cm.set_ylabel("True Label")
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)
        with cm_tab2:
            cm_img = PLOTS_DIR / "confusion_matrices.png"
            if cm_img.exists():
                st.image(str(cm_img), width="stretch")

    # Random Forest Feature Importance
    imp_df = get_feature_importance_table()
    if not imp_df.empty:
        st.markdown("#### Random Forest Feature Importance")
        fi_col1, fi_col2 = st.columns([3, 2])
        with fi_col1:
            fi_img = PLOTS_DIR / "feature_importance.png"
            if fi_img.exists():
                st.image(str(fi_img), width="stretch")
        with fi_col2:
            st.dataframe(imp_df, width="stretch", hide_index=True)


def render_history_tab() -> None:
    """Render prediction session history and downloadable CSV report."""
    st.subheader("Session Prediction History & CSV Export")
    history: List[Dict[str, Any]] = st.session_state.get("history", [])

    if not history:
        st.info("No URLs analyzed in this session yet. Analyze URLs in the 'Live URL Scanner' tab.")
        return

    hist_df = pd.DataFrame(history)
    total_scanned = len(hist_df)
    mal_count = int((hist_df["Prediction"] == "Malicious").sum())
    legit_count = total_scanned - mal_count

    h1, h2, h3 = st.columns(3)
    h1.metric("Total URLs Scanned", total_scanned)
    h2.metric("Legitimate Flagged", legit_count)
    h3.metric("Malicious Flagged", mal_count)

    csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
    b1, b2 = st.columns([1, 4])
    with b1:
        st.download_button(
            label="Download CSV Report",
            data=csv_bytes,
            file_name="url_prediction_report.csv",
            mime="text/csv",
            type="primary",
        )
    with b2:
        if st.button("Clear Session History"):
            st.session_state["history"] = []
            st.rerun()

    summary_cols = [
        "Timestamp",
        "URL",
        "Prediction",
        "Confidence (%)",
        "Malicious Prob (%)",
        "Matched Keywords",
        "Model",
    ]
    st.dataframe(hist_df[summary_cols], width="stretch", hide_index=True)


def render_dataset_tab() -> None:
    """Render interactive Dataset Explorer for browsing cleaned URLs."""
    st.subheader("Dataset Explorer (`cleaned_urls.csv`)")
    df = get_cleaned_dataset()
    if df.empty:
        st.warning("Cleaned dataset not found at `dataset/cleaned_urls.csv`. Run `python -m src.data_preprocessing`.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Unique URLs", f"{len(df):,}")
    c2.metric("Legitimate (`0`)", f"{int((df['label'] == 0).sum()):,}")
    c3.metric("Malicious (`1`)", f"{int((df['label'] == 1).sum()):,}")

    f1, f2, f3 = st.columns([1.2, 2, 1])
    with f1:
        category = st.selectbox(
            "Filter by Category",
            options=["All", "benign", "phishing", "defacement", "malware"],
        )
    with f2:
        search_query = st.text_input("Search URL substring", placeholder="e.g., paypal, wikipedia, .tk, login")
    with f3:
        max_rows = st.selectbox("Rows to display", options=[50, 100, 250, 500, 1000], index=1)

    filtered = df
    if category != "All":
        filtered = filtered[filtered["type"] == category]
    if search_query.strip():
        filtered = filtered[filtered["url"].str.contains(search_query.strip(), case=False, na=False, regex=False)]

    st.caption(f"Showing top {min(max_rows, len(filtered)):,} of {len(filtered):,} matching records.")
    preview_df = filtered.head(max_rows).copy()
    preview_df["binary_label"] = preview_df["label"].map({0: "Legitimate (0)", 1: "Malicious (1)"})
    st.dataframe(preview_df[["url", "type", "binary_label"]], width="stretch", hide_index=True)

    if not preview_df.empty:
        st.download_button(
            label="Download Displayed Sample (CSV)",
            data=preview_df.to_csv(index=False).encode("utf-8"),
            file_name=f"dataset_sample_{category}.csv",
            mime="text/csv",
        )


def render_about_tab() -> None:
    """Render architecture notes, feature glossary, and safety limitations."""
    st.subheader("System Architecture & Methodology")
    st.markdown(
        """
        **Pipeline Overview:**
        1. **Dataset Collection & Cleaning (`src/data_preprocessing.py`):** Loads `malicious_phish.csv`
           containing *Benign*, *Phishing*, *Malware*, and *Defacement* URLs, removes invalid/duplicate
           entries, and creates a stratified 80/20 train-test split preserving all four URL category ratios.
        2. **Offline Feature Extraction (`src/feature_extraction.py`):** Extracts 22 lexical and structural
           features locally from each URL string without ever making network connections or visiting the URL.
        3. **Leakage-Free Model Training (`src/model_training.py`):** Fits scalers strictly inside
           scikit-learn pipelines on the training split, trains Logistic Regression, Decision Tree,
           Random Forest, Support Vector Machine (SVM), and XGBoost, and selects the best model using
           combined F1-Score and ROC-AUC.
        4. **Real-Time Prediction & Explainability (`src/prediction.py` + `app.py`):** Validates submitted
           URLs, computes class probabilities, surfaces risk indicators, and logs exportable session reports.
        """
    )

    st.markdown("### Limitations & Responsible Use")
    st.markdown(
        """
        - **Statistical Pattern Learning Only:** Predictions rely strictly on URL surface/lexical patterns
          and do not inspect webpage HTML, JavaScript payloads, DNS records, WHOIS age, or SSL certificates.
        - **False Positives & False Negatives:** Compromised legitimate domains or newly styled benign URLs
          can trigger misclassifications. In particular, older benign crawls in `malicious_phish.csv` omit
          `https://` prefixes in >91% of samples, which can bias predictions when `https://` is supplied.
        - **Advisory Tool:** Treat predictions as an educational decision-support signal, never as a
          security guarantee.
        """
    )


def main() -> None:
    """Application entrypoint."""
    init_session_state()

    st.title("🛡️ Malicious URL Detection System Using Machine Learning")
    st.caption(
        "Offline lexical URL classification powered by Scikit-Learn & XGBoost — "
        "analyzing URL structure without visiting target websites."
    )

    try:
        model, metadata = get_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    render_sidebar(metadata)

    tab_scan, tab_dash, tab_data, tab_hist, tab_about = st.tabs(
        [
            "🔍 Live URL Scanner",
            "📊 Model Performance Dashboard",
            "📂 Dataset Explorer",
            "📜 Prediction History & Export",
            "📘 Architecture & Limitations",
        ]
    )

    with tab_scan:
        render_scanner_tab(model, metadata)
    with tab_dash:
        render_dashboard_tab(metadata)
    with tab_data:
        render_dataset_tab()
    with tab_hist:
        render_history_tab()
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
