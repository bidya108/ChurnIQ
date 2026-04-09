
import numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from loguru import logger
import shap

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

class SHAPExplainer:
    def __init__(self, pipeline, X_background, model_name="model"):
        self.pipeline = pipeline
        self.model_name = model_name
        self.shap_values = None
        self.X_transformed = None
        self.estimator = pipeline.named_steps.get("model") or pipeline[-1]
        from sklearn.pipeline import Pipeline as SKP
        self._pre = SKP(list(pipeline.steps[:-1]))
        try:
            self.explainer = shap.TreeExplainer(self.estimator, data=self._pre.transform(X_background))
        except Exception:
            self.explainer = shap.KernelExplainer(self.estimator.predict_proba, shap.kmeans(self._pre.transform(X_background),50))
        logger.info(f"SHAP ready for {model_name}")

    def compute(self, X):
        self.X_transformed = self._pre.transform(X)
        sv = self.explainer.shap_values(self.X_transformed)
        self.shap_values = sv[1] if isinstance(sv,list) else sv
        return self.shap_values

    def _names(self):
        try: return list(self.pipeline.named_steps["preprocessor"].get_feature_names_out())
        except: return [f"f{i}" for i in range(self.X_transformed.shape[1])]

    def plot_summary_bar(self, max_display=20, save=True):
        if self.shap_values is None: raise RuntimeError("Call compute() first")
        names = self._names(); mean_sv = np.abs(self.shap_values).mean(axis=0)
        idx = np.argsort(mean_sv)[::-1][:max_display]
        fig,ax = plt.subplots(figsize=(10,7))
        ax.barh([names[i] if i<len(names) else f"f{i}" for i in idx[::-1]], mean_sv[idx[::-1]], color="#2563EB",alpha=0.85)
        ax.set_xlabel("Mean |SHAP|"); ax.set_title(f"SHAP Importance - {self.model_name}",fontweight="bold"); ax.grid(axis="x",alpha=0.3)
        plt.tight_layout()
        if save: fig.savefig(FIGURES_DIR/f"shap_importance_{self.model_name}.png",dpi=150,bbox_inches="tight")
        return fig

class LIMEExplainer:
    def __init__(self, pipeline, X_train):
        from lime import lime_tabular
        from sklearn.pipeline import Pipeline as SKP
        self._pre = SKP(list(pipeline.steps[:-1]))
        self.estimator = pipeline.named_steps.get("model") or pipeline[-1]
        X_t = self._pre.transform(X_train)
        try: names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
        except: names = [f"f{i}" for i in range(X_t.shape[1])]
        self.explainer = lime_tabular.LimeTabularExplainer(X_t, feature_names=names, class_names=["No Churn","Churn"], mode="classification", random_state=42)
        self._pre_pipe = self._pre
        logger.info("LIME explainer ready")

    def explain_instance(self, X_instance, num_features=15, save=True, idx=0):
        import matplotlib.pyplot as plt
        X_t = self._pre_pipe.transform(X_instance)
        exp = self.explainer.explain_instance(X_t[0], self.estimator.predict_proba, num_features=num_features, top_labels=1)
        fig = exp.as_pyplot_figure(label=1)
        plt.tight_layout()
        if save: fig.savefig(FIGURES_DIR/f"lime_sample{idx}.png", dpi=150, bbox_inches="tight")
        return fig
