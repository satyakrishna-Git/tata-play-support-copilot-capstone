"""Cost helpers for Part B: choose the alert threshold by money, not by accuracy."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

COST_MISS = 1200    # a churner we did not catch (lost revenue)
COST_OFFER = 300    # a retention offer given to someone who would have stayed
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.10, 0.9001, 0.05)]


def cost_at(y_true, proba, threshold):
    """Total cost in INR if we flag everyone with probability >= threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return COST_MISS * fn + COST_OFFER * fp


def best_threshold(y_true, proba):
    """Return the cheapest threshold and the whole cost curve. Ties go to the smaller threshold."""
    costs = {t: int(cost_at(y_true, proba, t)) for t in THRESHOLDS}
    best = min(costs, key=lambda t: (costs[t], t))
    return best, costs


def report(y_true, proba, threshold):
    """Confusion counts, precision, recall, F1 and total cost at one threshold."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "precision": round(precision_score(y_true, pred), 3),
            "recall": round(recall_score(y_true, pred), 3),
            "F1": round(f1_score(y_true, pred), 3),
            "cost": int(COST_MISS * fn + COST_OFFER * fp)}
