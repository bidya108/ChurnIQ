# src/evaluation/explainability.py
"""
XAI (Explainability) module.
Generates SHAP values, LIME explanations, and partial dependence plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from loguru import logger
from typing import Optional, List

import shap
from lime import lime_tabular

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ── SHAP ──────────────────────────────────────────────────────────────────────

class SHAPExplainer:
    """
    Wraps SHAP TreeExplainer (for tree models) and KernelExplainer (fallback).
    Computes and caches shap_values for reuse across plot methods.
    """

    def __init__(self, pipeline, X_background: pd.DataFrame, model_name: str = "model"):
        self.pipeline = pipeline
        self.model_name = model_name
        self.feature_names = None
        self.shap_values = None
        self.X_transformed = None

        # Extract the final estimator from the pipeline
        self.estimator = pipeline.named_steps.get("model") or pipeline[-1]

        # Transform X through all pre-model steps
        pre_steps = list(pipeline.steps[:-1])
        from sklearn.pipeline import Pipeline as SKPipeline
        self._pre_pipeline = SKPipeline(pre_steps)

        logger.info(f"Building SHAP explainer for {model_name} ({type(self.estimator).__name__})")

        try:
            X_bg_t = self._pre_pipeline.transform(X_background)
            self.explainer = shap.TreeExplainer(self.estimator, data=X_bg_t)
            self._use_tree = True
        except Exception:
            logger.warning("TreeExplainer failed, falling back to KernelExplainer (slower)")
            X_bg_t = self._pre_pipeline.transform(X_background)
            self.explainer = shap.KernelExplainer(
                self.estimator.predict_proba, shap.kmeans(X_bg_t, 50)
            )
            self._use_tree = False

    def compute(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for a dataset."""
        self.X_transformed = self._pre_pipeline.transform(X)
        sv = self.explainer.shap_values(self.X_transformed)
        # For binary classifiers: take positive class
        if isinstance(sv, list) and len(sv) == 2:
            sv = sv[1]
        self.shap_values = sv
        logger.info(f"SHAP values computed. Shape: {self.shap_values.shape}")
        return self.shap_values

    def _get_feature_names(self) -> list:
        """Try to extract feature names from the preprocessor."""
        try:
            pp = self.pipeline.named_steps.get("preprocessor")
            if pp is not None:
                return list(pp.get_feature_names_out())
        except Exception:
            pass
        if self.X_transformed is not None:
            return [f"feature_{i}" for i in range(self.X_transformed.shape[1])]
        return []

    # ── Plots ────────────────────────────────────────────────────────────────

    def plot_beeswarm(self, max_display: int = 20, save: bool = True) -> plt.Figure:
        """SHAP beeswarm — shows feature impact distribution across all samples."""
        if self.shap_values is None:
            raise RuntimeError("Call .compute(X) first.")
        feature_names = self._get_feature_names()
        explanation = shap.Explanation(
            values=self.shap_values,
            base_values=self.explainer.expected_value
            if not isinstance(self.explainer.expected_value, np.ndarray)
            else self.explainer.expected_value[1],
            data=self.X_transformed,
            feature_names=feature_names,
        )
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots.beeswarm(explanation, max_display=max_display, show=False)
        plt.title(f"SHAP Beeswarm — {self.model_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            plt.savefig(FIGURES_DIR / f"shap_beeswarm_{self.model_name}.png",
                        dpi=150, bbox_inches="tight")
        return plt.gcf()

    def plot_summary_bar(self, max_display: int = 20, save: bool = True) -> plt.Figure:
        """Mean absolute SHAP feature importance bar chart."""
        if self.shap_values is None:
            raise RuntimeError("Call .compute(X) first.")
        feature_names = self._get_feature_names()
        mean_shap = np.abs(self.shap_values).mean(axis=0)
        indices = np.argsort(mean_shap)[::-1][:max_display]

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(
            [feature_names[i] if i < len(feature_names) else f"f{i}" for i in indices[::-1]],
            mean_shap[indices[::-1]],
            color="#2563EB", alpha=0.85,
        )
        ax.set_xlabel("Mean |SHAP value|", fontsize=12)
        ax.set_title(f"Feature Importance (SHAP) — {self.model_name}",
                     fontsize=13, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        if save:
            fig.savefig(FIGURES_DIR / f"shap_importance_{self.model_name}.png",
                        dpi=150, bbox_inches="tight")
        return fig

    def plot_waterfall(self, idx: int = 0, save: bool = True) -> plt.Figure:
        """SHAP waterfall for a single prediction — shows how each feature pushes the score."""
        if self.shap_values is None:
            raise RuntimeError("Call .compute(X) first.")
        feature_names = self._get_feature_names()
        base_val = (
            self.explainer.expected_value
            if not isinstance(self.explainer.expected_value, np.ndarray)
            else self.explainer.expected_value[1]
        )
        explanation = shap.Explanation(
            values=self.shap_values[idx],
            base_values=base_val,
            data=self.X_transformed[idx],
            feature_names=feature_names,
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(explanation, show=False)
        plt.title(f"SHAP Waterfall — Sample #{idx}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            fig.savefig(FIGURES_DIR / f"shap_waterfall_sample{idx}.png",
                        dpi=150, bbox_inches="tight")
        return plt.gcf()

    def plot_dependence(
        self,
        feature_idx: int,
        interaction_idx: Optional[int] = None,
        save: bool = True,
    ) -> plt.Figure:
        """SHAP dependence plot for a single feature."""
        if self.shap_values is None:
            raise RuntimeError("Call .compute(X) first.")
        feature_names = self._get_feature_names()
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feature_idx, self.shap_values, self.X_transformed,
            feature_names=feature_names,
            interaction_index=interaction_idx,
            show=False, ax=ax,
        )
        fname = feature_names[feature_idx] if feature_idx < len(feature_names) else str(feature_idx)
        ax.set_title(f"SHAP Dependence — {fname}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            fig.savefig(FIGURES_DIR / f"shap_dependence_{fname}.png",
                        dpi=150, bbox_inches="tight")
        return fig


# ── LIME ──────────────────────────────────────────────────────────────────────

class LIMEExplainer:
    """
    Local Interpretable Model-agnostic Explanations.
    Explains individual predictions using local linear approximations.
    """

    def __init__(self, pipeline, X_train: pd.DataFrame):
        self.pipeline = pipeline
        pre_steps = list(pipeline.steps[:-1])
        from sklearn.pipeline import Pipeline as SKPipeline
        self._pre_pipeline = SKPipeline(pre_steps)

        X_train_t = self._pre_pipeline.transform(X_train)
        estimator = pipeline.named_steps.get("model") or pipeline[-1]

        try:
            feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
        except Exception:
            feature_names = [f"feature_{i}" for i in range(X_train_t.shape[1])]

        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data=X_train_t,
            feature_names=feature_names,
            class_names=["No Churn", "Churn"],
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )
        self.estimator = estimator
        logger.info("LIME explainer initialised.")

    def explain_instance(
        self,
        X_instance: pd.DataFrame,
        num_features: int = 15,
        save: bool = True,
        idx: int = 0,
    ) -> plt.Figure:
        """
        Generate LIME explanation for a single customer.

        Args:
            X_instance: Single-row DataFrame.
            num_features: Top N features to show.
        """
        X_t = self._pre_pipeline.transform(X_instance)
        exp = self.explainer.explain_instance(
            X_t[0],
            self.estimator.predict_proba,
            num_features=num_features,
            top_labels=1,
        )
        fig = exp.as_pyplot_figure(label=1)
        fig.suptitle(f"LIME Explanation — Customer #{idx}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        if save:
            fig.savefig(FIGURES_DIR / f"lime_explanation_sample{idx}.png",
                        dpi=150, bbox_inches="tight")
        return fig


# ── Partial Dependence (manual implementation for extra control) ───────────────

def plot_partial_dependence_custom(
    pipeline,
    X: pd.DataFrame,
    feature_name: str,
    n_points: int = 50,
    save: bool = True,
) -> plt.Figure:
    """
    Custom partial dependence plot for a single feature.
    Shows how model output changes as one feature varies, all else equal.
    """
    X_copy = X.copy()
    feature_vals = np.linspace(
        X[feature_name].quantile(0.02),
        X[feature_name].quantile(0.98),
        n_points,
    )
    mean_probs = []
    for val in feature_vals:
        X_copy[feature_name] = val
        probs = pipeline.predict_proba(X_copy)[:, 1]
        mean_probs.append(probs.mean())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(feature_vals, mean_probs, color="#2563EB", lw=2.5)
    ax.fill_between(feature_vals, mean_probs, alpha=0.15, color="#2563EB")
    ax.set_xlabel(feature_name, fontsize=12)
    ax.set_ylabel("Average Predicted Churn Probability", fontsize=12)
    ax.set_title(f"Partial Dependence Plot — {feature_name}", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(FIGURES_DIR / f"pdp_{feature_name}.png", dpi=150, bbox_inches="tight")
    return fig