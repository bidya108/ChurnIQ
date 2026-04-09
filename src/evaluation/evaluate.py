
import numpy as np, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.metrics import (roc_auc_score,average_precision_score,f1_score,
    precision_score,recall_score,accuracy_score,confusion_matrix,roc_curve)

FIGURES_DIR = Path("reports/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
COST_FN, COST_FP = 500, 50

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob>=threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y_true,y_pred).ravel()
    return {"roc_auc":round(roc_auc_score(y_true,y_prob),4),"pr_auc":round(average_precision_score(y_true,y_prob),4),
        "f1":round(f1_score(y_true,y_pred),4),"precision":round(precision_score(y_true,y_pred,zero_division=0),4),
        "recall":round(recall_score(y_true,y_pred),4),"accuracy":round(accuracy_score(y_true,y_pred),4),
        "tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn),
        "business_cost_usd":int(fn*COST_FN+fp*COST_FP),"threshold":threshold}

def find_optimal_threshold(y_true, y_prob, strategy="f1"):
    thresholds = np.linspace(0.05,0.95,181)
    if strategy=="business_cost":
        costs=[]; 
        for t in thresholds:
            y_p=(y_prob>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y_true,y_p).ravel(); costs.append(fn*COST_FN+fp*COST_FP)
        return float(thresholds[np.argmin(costs)])
    scores=[f1_score(y_true,(y_prob>=t).astype(int),zero_division=0) for t in thresholds]
    return float(thresholds[np.argmax(scores)])

def plot_roc_curves(model_results, y_true, save=True):
    fig,ax = plt.subplots(figsize=(8,6))
    for (name,(yt,yp)),color in zip(model_results.items(),["#2563EB","#7C3AED","#059669","#D97706","#DC2626"]):
        fpr,tpr,_ = roc_curve(yt,yp); ax.plot(fpr,tpr,lw=2,color=color,label=f"{name} (AUC={roc_auc_score(yt,yp):.3f})")
    ax.plot([0,1],[0,1],"k--"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("ROC Curves",fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save: fig.savefig(FIGURES_DIR/"roc_curves.png",dpi=150,bbox_inches="tight")
    return fig

def plot_confusion_matrix(y_true, y_pred, model_name="Model", save=True):
    fig,ax = plt.subplots(figsize=(6,5))
    sns.heatmap(confusion_matrix(y_true,y_pred),annot=True,fmt="d",cmap="Blues",
        xticklabels=["No Churn","Churn"],yticklabels=["No Churn","Churn"],ax=ax,cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion Matrix - {model_name}",fontweight="bold")
    plt.tight_layout()
    if save: fig.savefig(FIGURES_DIR/"confusion_matrix.png",dpi=150,bbox_inches="tight")
    return fig

def plot_threshold_analysis(y_true, y_prob, save=True):
    thresholds = np.linspace(0.05,0.95,181)
    f1s=[f1_score(y_true,(y_prob>=t).astype(int),zero_division=0) for t in thresholds]
    costs=[]
    for t in thresholds:
        y_p=(y_prob>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y_true,y_p).ravel(); costs.append((fn*COST_FN+fp*COST_FP)/1000)
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(14,5))
    ax1.plot(thresholds,f1s,color="#059669",lw=2); ax1.axvline(thresholds[np.argmax(f1s)],ls="--",color="red",alpha=0.6)
    ax1.set_title("F1 vs Threshold"); ax1.grid(alpha=0.3)
    ax2.plot(thresholds,costs,color="#7C3AED",lw=2); ax2.set_title("Business Cost ($K) vs Threshold"); ax2.grid(alpha=0.3)
    plt.suptitle("Threshold Analysis",fontsize=14,fontweight="bold"); plt.tight_layout()
    if save: fig.savefig(FIGURES_DIR/"threshold_analysis.png",dpi=150,bbox_inches="tight")
    return fig

def plot_calibration(y_true, y_prob, model_name="Model", save=True):
    from sklearn.calibration import calibration_curve
    pt,pp = calibration_curve(y_true,y_prob,n_bins=10)
    fig,ax = plt.subplots(figsize=(6,5))
    ax.plot(pp,pt,"s-",color="#2563EB",label=model_name); ax.plot([0,1],[0,1],"k--",label="Perfect")
    ax.set_title("Calibration Curve"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save: fig.savefig(FIGURES_DIR/"calibration_curve.png",dpi=150,bbox_inches="tight")
    return fig

def generate_model_card(metrics, model_name):
    return f"# Model Card: {model_name}\n\nROC-AUC: {metrics['roc_auc']}\nF1: {metrics['f1']}\nBusiness Cost: ${metrics['business_cost_usd']:,}\n"

def plot_pr_curves(model_results, save=True):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(8,6))
    for (name,(yt,yp)),color in zip(model_results.items(),["#2563EB","#7C3AED","#059669","#D97706","#DC2626"]):
        prec,rec,_ = precision_recall_curve(yt,yp); ap = average_precision_score(yt,yp)
        ax.plot(rec,prec,lw=2,color=color,label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves",fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        from pathlib import Path
        fig.savefig(Path("reports/figures")/"pr_curves.png",dpi=150,bbox_inches="tight")
    return fig
