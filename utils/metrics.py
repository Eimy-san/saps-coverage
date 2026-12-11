import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def bacc(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro"))


def macro_auroc(y_true, logits, n_classes):
    y = np.asarray(y_true)
    l = np.asarray(logits)
    aucs = []
    for c in range(n_classes):
        if (y == c).sum() == 0:
            continue
        aucs.append(roc_auc_score((y == c).astype(int), l[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def per_class_recall(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    denom = cm.sum(1)
    return [
        float(cm[i, i] / denom[i]) if denom[i] > 0 else 0.0 for i in range(n_classes)
    ]


def ece(probs, y_true, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def risk_coverage(y_true, pred, conf):
    order = np.argsort(-conf)
    y = np.asarray(y_true)[order]
    p = np.asarray(pred)[order]
    correct = (y == p).astype(float)
    risks = 1.0 - np.cumsum(correct) / (np.arange(len(y)) + 1)
    return risks


def summarize(y_true, y_pred, logits, n_classes):
    probs = torch.softmax(torch.tensor(np.asarray(logits)), 1).numpy()
    return {
        "bacc": bacc(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_auroc": macro_auroc(y_true, logits, n_classes),
        "per_class_recall": per_class_recall(y_true, y_pred, n_classes),
        "ece": ece(probs, y_true),
    }
