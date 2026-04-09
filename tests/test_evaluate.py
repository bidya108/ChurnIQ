import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.evaluation.evaluate import compute_metrics, find_optimal_threshold

@pytest.fixture
def preds():
    y_true = np.array([1,0,1,1,0,0,1,0,1,0,1,1,0,0,1,0,1,0,0,1])
    y_prob = np.array([0.9,0.1,0.8,0.7,0.2,0.15,0.85,0.3,0.75,0.25,
                       0.95,0.6,0.4,0.05,0.7,0.2,0.8,0.35,0.1,0.65])
    return y_true, y_prob

def test_metric_keys(preds):
    m = compute_metrics(*preds)
    for k in ["roc_auc","f1","precision","recall","tp","tn","fp","fn","business_cost_usd"]:
        assert k in m

def test_roc_auc_range(preds):
    m = compute_metrics(*preds)
    assert 0.0 <= m["roc_auc"] <= 1.0

def test_confusion_sum(preds):
    y_true, y_prob = preds
    m = compute_metrics(y_true, y_prob)
    assert m["tp"]+m["tn"]+m["fp"]+m["fn"] == len(y_true)

def test_business_cost_positive(preds):
    assert compute_metrics(*preds)["business_cost_usd"] >= 0

def test_low_threshold_high_recall(preds):
    y_true, y_prob = preds
    assert compute_metrics(y_true,y_prob,0.1)["recall"] >= compute_metrics(y_true,y_prob,0.9)["recall"]

def test_threshold_f1(preds):
    t = find_optimal_threshold(*preds, strategy="f1")
    assert 0.05 <= t <= 0.95

def test_threshold_business(preds):
    t = find_optimal_threshold(*preds, strategy="business_cost")
    assert 0.05 <= t <= 0.95

def test_perfect_classifier():
    y_true = np.array([0,0,0,1,1,1])
    y_prob = np.array([0.0,0.1,0.2,0.8,0.9,1.0])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["roc_auc"] == 1.0
    assert m["fn"] == 0
