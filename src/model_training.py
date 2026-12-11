"""Model training, evaluation, comparison, visualization, and model persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from src.data_preprocessing import prepare_and_save_dataset, split_dataset
from src.feature_extraction import FEATURE_COLUMNS, FEATURE_LABELS, extract_features_batch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"


def build_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate candidate classification models with proper scaling pipelines where needed."""
    models: Dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=20,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=24,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Support Vector Machine (SVM)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(max_iter=3000, dual=False, random_state=random_state),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )

    return models


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 150) -> Tuple[List[float], List[float]]:
    """Downsample ROC curve arrays for compact JSON serialization while preserving shape."""
    if len(fpr) <= max_points:
        return [round(float(x), 5) for x in fpr], [round(float(y), 5) for y in tpr]
    idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return [round(float(fpr[i]), 5) for i in idx], [round(float(tpr[i]), 5) for i in idx]


def _save_comparison_plot(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Generate grouped bar chart comparing model evaluation metrics."""
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = metrics_df.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")

    plt.figure(figsize=(12, 6))
    sns.set_style("whitegrid")
    ax = sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Model Performance Comparison Across Evaluation Metrics", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=15, ha="right")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_confusion_matrices_plot(confusion_map: Dict[str, List[List[int]]], out_path: Path) -> None:
    """Plot confusion matrix heatmaps for every trained model."""
    n_models = len(confusion_map)
    cols = 3
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for idx, (name, cm) in enumerate(confusion_map.items()):
        ax = axes_flat[idx]
        sns.heatmap(
            np.array(cm),
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legitimate (0)", "Malicious (1)"],
            yticklabels=["Legitimate (0)", "Malicious (1)"],
            ax=ax,
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for j in range(idx + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle("Confusion Matrices (Test Set)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def _save_roc_curves_plot(roc_data: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    """Plot overlaid ROC curves for all models."""
    plt.figure(figsize=(9, 6.5))
    sns.set_style("whitegrid")
    for name, payload in roc_data.items():
        plt.plot(
            payload["fpr"],
            payload["tpr"],
            linewidth=2,
            label=f"{name} (AUC = {payload['auc']:.4f})",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.02])
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR / Recall)")
    plt.title("ROC Curves Comparison (Test Set)", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def _save_feature_importance_plot(importance_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Random Forest feature importances sorted descending."""
    top_df = importance_df.sort_values("Importance", ascending=True)
    plt.figure(figsize=(10, 7))
    sns.set_style("whitegrid")
    plt.barh(top_df["Feature Label"], top_df["Importance"], color="#1f77b4")
    plt.xlabel("Gini Importance (Mean Decrease in Impurity)")
    plt.title("Random Forest Feature Importance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def train_and_evaluate(random_state: int = 42) -> Dict[str, Any]:
    """Run full preprocessing, stratified splitting, feature extraction, training, and evaluation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and cleaning dataset...")
    cleaned_df, dataset_summary = prepare_and_save_dataset()

    print("2. Performing stratified 80/20 train-test split (no data leakage)...")
    train_df, test_df = split_dataset(cleaned_df, test_size=0.2, random_state=random_state)

    print(f"3. Extracting {len(FEATURE_COLUMNS)} URL features for train ({len(train_df)}) and test ({len(test_df)})...")
    t_feat = time.time()
    X_train = extract_features_batch(train_df["url"])
    y_train = train_df["label"].to_numpy()
    X_test = extract_features_batch(test_df["url"])
    y_test = test_df["label"].to_numpy()
    print(f"   Feature extraction completed in {time.time() - t_feat:.2f}s")

    # Fit and save standalone StandardScaler strictly on X_train for diagnostics/reproducibility
    standalone_scaler = StandardScaler()
    standalone_scaler.fit(X_train)
    joblib.dump(standalone_scaler, MODELS_DIR / "scaler.joblib")

    models = build_models(random_state=random_state)
    results: List[Dict[str, Any]] = []
    confusion_map: Dict[str, List[List[int]]] = {}
    roc_data: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Any] = {}

    print("4. Training and evaluating models...")
    for name, model in models.items():
        t_start = time.time()
        model.fit(X_train, y_train)
        train_seconds = round(time.time() - t_start, 2)

        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            y_prob = 1.0 / (1.0 + np.exp(-scores))
        else:
            y_prob = y_pred.astype(float)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fpr_ds, tpr_ds = _downsample_roc(fpr, tpr)

        results.append(
            {
                "Model": name,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-Score": round(float(f1), 4),
                "ROC-AUC": round(float(roc_auc), 4),
                "Train Time (s)": train_seconds,
            }
        )
        confusion_map[name] = cm
        roc_data[name] = {"fpr": fpr_ds, "tpr": tpr_ds, "auc": round(float(roc_auc), 4)}
        trained_models[name] = model

        print(
            f"   {name:30s} | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} "
            f"| F1={f1:.4f} | AUC={roc_auc:.4f} | {train_seconds}s"
        )

    metrics_df = pd.DataFrame(results)
    # Composite selection criterion: prioritize F1-Score and ROC-AUC (not accuracy alone)
    metrics_df["Selection Score"] = (0.5 * metrics_df["F1-Score"] + 0.5 * metrics_df["ROC-AUC"]).round(4)
    metrics_df = metrics_df.sort_values(by=["Selection Score", "F1-Score", "ROC-AUC"], ascending=False).reset_index(
        drop=True
    )

    best_row = metrics_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib", compress=3)
    metrics_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    # Extract Random Forest feature importances
    rf_model = trained_models["Random Forest"]
    importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Feature Label": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
            "Importance": [round(float(val), 6) for val in rf_model.feature_importances_],
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    importance_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    # Generate plots
    _save_comparison_plot(metrics_df, PLOTS_DIR / "model_comparison.png")
    _save_confusion_matrices_plot(confusion_map, PLOTS_DIR / "confusion_matrices.png")
    _save_roc_curves_plot(roc_data, PLOTS_DIR / "roc_curves.png")
    _save_feature_importance_plot(importance_df, PLOTS_DIR / "feature_importance.png")

    summary_payload: Dict[str, Any] = {
        "dataset_summary": dataset_summary,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_type_distribution": train_df["type"].value_counts().to_dict(),
        "test_type_distribution": test_df["type"].value_counts().to_dict(),
        "feature_columns": FEATURE_COLUMNS,
        "best_model_name": best_model_name,
        "selection_rationale": (
            f"Selected '{best_model_name}' based on combined F1-Score ({best_row['F1-Score']:.4f}) "
            f"and ROC-AUC ({best_row['ROC-AUC']:.4f}), balancing Precision ({best_row['Precision']:.4f}) "
            f"and Recall ({best_row['Recall']:.4f}) rather than Accuracy alone."
        ),
        "metrics": metrics_df.to_dict(orient="records"),
        "confusion_matrices": confusion_map,
        "roc_curves": roc_data,
    }

    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"\n5. Best Model Selected: {best_model_name}")
    print(f"   Saved model & artifacts to: {MODELS_DIR}")
    return summary_payload


if __name__ == "__main__":
    train_and_evaluate()
