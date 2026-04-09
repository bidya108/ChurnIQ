# src/evaluation/evaluate.py
"""
Model evaluation module.
Computes ML metrics + business cost analysis + generates all evaluation plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from typing import Dict, Tuple, Optional

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Business defaults ($ per event) — override via config
COST_FN = 500   # Missing a churner (lost revenue)
COST_FP = 50    # Unnecessary retention offer sent


# ── Core metrics ──────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Return a dict of all key metrics at the given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    business_cost = (fn * COST_FN) + (fp * COST_FP)

    return {
        "roc_auc":   round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc":    round(average_precision_score(y_true, y_prob), 4),
        "f1":        round(f1_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred), 4),
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "business_cost_usd": int(business_cost),
        "threshold": threshold,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    strategy: str = "f1",
) -> float:
    """
    Find the classification threshold that maximises a given metric.

    strategy: 'f1' | 'business_cost' | 'youden'
    """
    thresholds = np.linspace(0.05, 0.95, 181)

    if strategy == "f1":
        scores = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
                  for t in thresholds]
        return float(thresholds[np.argmax(scores)])

    elif strategy == "business_cost":
        costs = []
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            costs.append(fn * COST_FN + fp * COST_FP)
        return float(thresholds[np.argmin(costs)])

    elif strategy == "youden":
        fpr, tpr, thresh = roc_curve(y_true, y_prob)
        j = tpr - fpr
        idx = np.argmax(j)
        return float(thresh[idx])

    return 0.5


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_roc_curves(
    model_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_true: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    """
    Overlay ROC curves for multiple models.

    Args:
        model_results: {model_name: (y_true, y_prob)}
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626"]

    for (name, (yt, yp)), color in zip(model_results.items(), colors):
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name}  (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    return fig


def plot_pr_curves(
    model_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save: bool = True,
) -> plt.Figure:
    """Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626"]

    for (name, (yt, yp)), color in zip(model_results.items(), colors):
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax.plot(rec, prec, lw=2, color=color, label=f"{name}  (AP={ap:.3f})")

    baseline = model_results[next(iter(model_results))][0].mean()
    ax.axhline(baseline, ls="--", color="gray", lw=1, label=f"Baseline ({baseline:.2f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "pr_curves.png", dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Best Model",
    save: bool = True,
) -> plt.Figure:
    """Annotated confusion matrix with counts and percentages."""
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=False, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax, cbar=False, linewidths=0.5,
    )
    for i in range(2):
        for j in range(2):
            ax.text(
                j + 0.5, i + 0.4,
                f"{cm[i, j]:,}",
                ha="center", va="center", fontsize=16, fontweight="bold",
                color="white" if cm[i, j] > cm.max() * 0.5 else "black",
            )
            ax.text(
                j + 0.5, i + 0.65,
                f"({cm_pct[i, j]:.1%})",
                ha="center", va="center", fontsize=10,
                color="white" if cm[i, j] > cm.max() * 0.5 else "gray",
            )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / f"confusion_matrix_{model_name.replace(' ', '_')}.png",
                    dpi=150, bbox_inches="tight")
    return fig


def plot_threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    """
    Plot Precision, Recall, F1, and Business Cost vs decision threshold.
    Helps choose the right operating point.
    """
    thresholds = np.linspace(0.05, 0.95, 181)
    precisions, recalls, f1s, costs = [], [], [], []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))
        costs.append((fn * COST_FN + fp * COST_FP) / 1000)  # $ thousands

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(thresholds, precisions, label="Precision", color="#2563EB")
    ax1.plot(thresholds, recalls, label="Recall", color="#D97706")
    ax1.plot(thresholds, f1s, label="F1", color="#059669", lw=2.5)
    best_t = thresholds[np.argmax(f1s)]
    ax1.axvline(best_t, ls="--", color="red", alpha=0.6, label=f"Best F1 @ {best_t:.2f}")
    ax1.set_xlabel("Threshold"); ax1.set_ylabel("Score")
    ax1.set_title("Metric vs Threshold"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(thresholds, costs, color="#7C3AED", lw=2)
    best_cost_t = thresholds[np.argmin(costs)]
    ax2.axvline(best_cost_t, ls="--", color="red", alpha=0.6,
                label=f"Min cost @ {best_cost_t:.2f}")
    ax2.set_xlabel("Threshold"); ax2.set_ylabel("Business Cost ($K)")
    ax2.set_title("Business Cost vs Threshold"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle("Threshold Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "threshold_analysis.png", dpi=150, bbox_inches="tight")
    return fig


def plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Reliability / calibration curve."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, "s-", color="#2563EB", label=model_name)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150, bbox_inches="tight")
    return fig


def generate_model_card(metrics: Dict, model_name: str) -> str:
    """Generate a markdown model card string."""
    return f"""# Model Card: {model_name}

## Performance (Test Set)
| Metric | Value |
|--------|-------|
| ROC-AUC | {metrics['roc_auc']} |
| PR-AUC | {metrics['pr_auc']} |
| F1 Score | {metrics['f1']} |
| Precision | {metrics['precision']} |
| Recall | {metrics['recall']} |
| Accuracy | {metrics['accuracy']} |

## Confusion Matrix
| | Predicted No Churn | Predicted Churn |
|---|---|---|
| **Actual No Churn** | {metrics['tn']} (TN) | {metrics['fp']} (FP) |
| **Actual Churn** | {metrics['fn']} (FN) | {metrics['tp']} (TP) |

## Business Impact
- Decision threshold: `{metrics['threshold']}`
- Estimated business cost: **${metrics['business_cost_usd']:,}**
  - FN cost (missed churners): {metrics['fn']} × ${COST_FN} = ${metrics['fn']*COST_FN:,}
  - FP cost (wasted retention): {metrics['fp']} × ${COST_FP} = ${metrics['fp']*COST_FP:,}
"""


if __name__ == "__main__":
    # Smoke test with random data
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 200)
    y_prob = rng.uniform(0, 1, 200)
    m = compute_metrics(y_true, y_prob)
    print(m)
    print(generate_model_card(m, "Test Model"))