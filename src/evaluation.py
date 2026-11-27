"""
Metric computation and comparison tables.

Primary metric (README): **F1-score** on the positive class — the Pima and
Breast Cancer targets are moderately imbalanced, where accuracy overstates
performance.  Additional metrics: accuracy, precision, recall, ROC-AUC,
confusion matrix.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_prob: Optional[np.ndarray] = None) -> Dict:
    """Accuracy / F1 / precision / recall (+ ROC-AUC when probabilities given)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


PRIMARY = "f1"
METRIC_ORDER = ["f1", "accuracy", "precision", "recall", "roc_auc"]


def results_table(rows: Sequence[Dict]) -> pd.DataFrame:
    """Build a tidy comparison table from ``{'model': ..., **metrics}`` rows."""
    df = pd.DataFrame(rows)
    cols = [c for c in ["model"] + METRIC_ORDER if c in df.columns]
    extra = [c for c in df.columns if c not in cols and c != "confusion_matrix"]
    return df[cols + extra].reset_index(drop=True)


def format_table(df: pd.DataFrame, float_fmt: str = "{:.3f}") -> str:
    """Pretty-printed table for the console / report."""
    return df.to_string(index=False, float_format=lambda v: float_fmt.format(v))


def aggregate_runs(frames: List[pd.DataFrame], by: str = "model") -> pd.DataFrame:
    """Mean and std of every numeric metric across repeated runs (splits)."""
    metric_cols = [c for c in frames[0].columns if c in METRIC_ORDER]
    all_df = pd.concat(frames, ignore_index=True)
    grouped = all_df.groupby(by)[metric_cols]
    out = grouped.mean().rename(columns=lambda c: f"{c}_mean")
    stds = grouped.std(ddof=0).rename(columns=lambda c: f"{c}_std")
    return out.join(stds).reset_index()
