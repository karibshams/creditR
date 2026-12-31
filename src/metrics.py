"""Evaluation, calibration, PSI drift, and fairness metrics for SahajScore."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) statistic between positives and negatives."""
    order = np.argsort(y_prob)
    y_sorted = np.asarray(y_true)[order]
    n_pos = max(int((y_sorted == 1).sum()), 1)
    n_neg = max(int((y_sorted == 0).sum()), 1)
    cdf_pos = np.cumsum(y_sorted == 1) / n_pos
    cdf_neg = np.cumsum(y_sorted == 0) / n_neg
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute ROC-AUC, PR-AUC, KS, Brier score, and base default rate."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    return {
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 4),
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 4),
        "ks": round(compute_ks(y_t, y_p), 4),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 4),
        "base_rate": round(float(np.mean(y_t)), 4),
        "n_samples": int(len(y_t)),
    }


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, Any]]:
    """Compute quantile-binned calibration curve data."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, labels=False, duplicates="drop")
    grouped = (
        df.groupby("bin", as_index=False)
        .agg(mean_pred=("p", "mean"), observed_rate=("y", "mean"), count=("y", "count"))
        .sort_values("bin")
    )
    return [
        {
            "bin": int(row["bin"]),
            "mean_pred": round(float(row["mean_pred"]), 4),
            "observed_rate": round(float(row["observed_rate"]), 4),
            "count": int(row["count"]),
        }
        for _, row in grouped.iterrows()
    ]


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and current arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(len(exp), 1), 1e-4, None)
    act_pct = np.clip(act_counts / max(len(act), 1), 1e-4, None)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return round(float(psi), 4)


def compute_fairness_table(
    df: pd.DataFrame,
    group_col: str,
    y_true_col: str,
    y_prob_col: str,
    cutoff: float = 0.15,
) -> List[Dict[str, Any]]:
    """Compare approval rate (PD <= cutoff) and actual default rate by group."""
    work = df[[group_col, y_true_col, y_prob_col]].copy()
    work["approved"] = (work[y_prob_col] <= cutoff).astype(int)
    grouped = (
        work.groupby(group_col, as_index=False)
        .agg(
            n_loans=(y_true_col, "count"),
            approval_rate=("approved", "mean"),
            actual_default_rate=(y_true_col, "mean"),
            mean_pd=(y_prob_col, "mean"),
        )
        .sort_values("n_loans", ascending=False)
    )
    return [
        {
            "group": str(row[group_col]),
            "n_loans": int(row["n_loans"]),
            "approval_rate": round(float(row["approval_rate"]), 4),
            "actual_default_rate": round(float(row["actual_default_rate"]), 4),
            "mean_pd": round(float(row["mean_pd"]), 4),
        }
        for _, row in grouped.iterrows()
    ]
