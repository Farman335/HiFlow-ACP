"""Evaluation metrics and calibration diagnostics for HiFlow-ACP."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    if y_prob.ndim == 2 and y_prob.shape[1] > 1:
        confidences = np.max(y_prob, axis=1)
        predictions = np.argmax(y_prob, axis=1)
        accuracies = (predictions == y_true).astype(np.float64)
    else:
        probs_1d = y_prob.reshape(-1)
        confidences = np.where(probs_1d >= 0.5, probs_1d, 1.0 - probs_1d)
        predictions = (probs_1d >= 0.5).astype(int)
        accuracies = (predictions == y_true.reshape(-1)).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(accuracies)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)

    has_both = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else 0.0,
        "auroc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "ece": compute_ece(y_true, y_prob),
    }


def _topk_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Compute top-k classification accuracy."""
    k = min(k, y_prob.shape[1])
    topk = np.argsort(y_prob, axis=1)[:, -k:]
    return float(np.mean([yt in row for yt, row in zip(y_true, topk)]))


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute multi-class accuracy, macro/per-class F1, MCC, OvR AUROC/PR-AUC, Top-k, and ECE."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_classes = y_prob.shape[1]
    y_pred = np.argmax(y_prob, axis=1)

    labels = list(range(n_classes))
    names = list(class_names) if class_names is not None else [f"class_{i}" for i in labels]

    per_class_f1_arr = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = {names[i]: float(per_class_f1_arr[i]) for i in labels}

    auroc_vals = []
    pr_auc_vals = []
    for c in labels:
        y_bin = (y_true == c).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            auroc_vals.append(float(roc_auc_score(y_bin, y_prob[:, c])))
            pr_auc_vals.append(float(average_precision_score(y_bin, y_prob[:, c])))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "macro_auroc": float(np.mean(auroc_vals)) if auroc_vals else float("nan"),
        "macro_pr_auc": float(np.mean(pr_auc_vals)) if pr_auc_vals else float("nan"),
        "top2_accuracy": _topk_accuracy(y_true, y_prob, 2),
        "top3_accuracy": _topk_accuracy(y_true, y_prob, 3),
        "ece": compute_ece(y_true, y_prob),
        "per_class_f1": per_class_f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute multi-label classification metrics for 9-cancer ACP profiling."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)
    n_classes = y_true.shape[1]
    names = list(class_names) if class_names is not None else [f"class_{i}" for i in range(n_classes)]

    per_class_f1: dict[str, float] = {}
    per_class_auroc: dict[str, float] = {}
    per_class_prauc: dict[str, float] = {}
    ece_list = []

    for c in range(n_classes):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        yd = y_pred[:, c]
        per_class_f1[names[c]] = float(f1_score(yt, yd, zero_division=0))
        if 0 < yt.sum() < len(yt):
            per_class_auroc[names[c]] = float(roc_auc_score(yt, yp))
            per_class_prauc[names[c]] = float(average_precision_score(yt, yp))
        ece_list.append(compute_ece(yt, yp))

    return {
        "exact_match_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "label_accuracy": float(1.0 - hamming_loss(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_auroc": float(np.mean(list(per_class_auroc.values()))) if per_class_auroc else float("nan"),
        "macro_pr_auc": float(np.mean(list(per_class_prauc.values()))) if per_class_prauc else float("nan"),
        "ece": float(np.mean(ece_list)),
        "per_class_f1": per_class_f1,
        "per_class_auroc": per_class_auroc,
    }
