"""Shared statistical and evaluation utilities for RugBench Phase 2 audits (E1-E5, E7).

Implements all statistical refinements requested in post-Week 5 feedback:
  * Prevalence-normalized PR-AUC: AP_lift = (AP - pi) / (1 - pi) (Saito & Rehmsmeier, 2015)
  * Minority benign-class PR-AUC (for reverse-imbalanced datasets such as D1 test, pi=0.745)
  * Independent-unit percentile bootstrap 95% CIs (item-level for D1/D2, cluster bootstrap
    by clone group `dup_group` for D3) so CIs of bounded metrics (SDI, ROC-AUC, MCC) never
    exceed their valid domain.
  * Paired independent-unit bootstrap for shortcut inflation Delta_a = M(shortcut) - M(audited)
  * Holm-Bonferroni correction & Nadeau-Bengio corrected t-test for repeated CV model pairs.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ap_lift(ap: float, prevalence: float) -> float:
    """Prevalence-normalized PR-AUC: (AP - pi) / (1 - pi), 0 = random, 1 = perfect."""
    if prevalence >= 1.0 - 1e-12:
        return 0.0
    return float((ap - prevalence) / (1.0 - prevalence))


def compute_extended_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    """Compute MCC, F1, ROC-AUC, PR-AUC (pos & benign), AP_lift, precision, recall."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    preds = (p >= thr).astype(int)
    pi = float(y.mean())
    has_both = len(np.unique(y)) > 1

    ap_pos = float(average_precision_score(y, p)) if has_both else pi
    # Minority/benign class (y == 0) PR-AUC using 1 - p
    y_ben = 1 - y
    ap_ben = float(average_precision_score(y_ben, 1.0 - p)) if has_both else float(1.0 - pi)
    roc = float(roc_auc_score(y, p)) if has_both else 0.5

    return {
        "mcc": float(matthews_corrcoef(y, preds)) if has_both else 0.0,
        "f1": float(f1_score(y, preds, zero_division=0)),
        "roc_auc": roc,
        "pr_auc": ap_pos,
        "ap_lift": ap_lift(ap_pos, pi),
        "pr_auc_benign": ap_ben,
        "ap_lift_benign": ap_lift(ap_ben, 1.0 - pi),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "prevalence": pi,
    }


def _metric_fn(metric: str, thr: float = 0.50) -> Callable[[np.ndarray, np.ndarray], float]:
    def fn(y: np.ndarray, p: np.ndarray) -> float:
        if len(np.unique(y)) < 2:
            return np.nan
        if metric == "mcc":
            return float(matthews_corrcoef(y, (p >= thr).astype(int)))
        if metric == "f1":
            return float(f1_score(y, (p >= thr).astype(int), zero_division=0))
        if metric == "roc_auc":
            return float(roc_auc_score(y, p))
        if metric == "pr_auc":
            return float(average_precision_score(y, p))
        if metric == "ap_lift":
            pi = float(y.mean())
            return ap_lift(float(average_precision_score(y, p)), pi)
        if metric == "pr_auc_benign":
            return float(average_precision_score(1 - y, 1.0 - p))
        raise ValueError(f"Unknown metric: {metric}")
    return fn


def item_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    metric: str = "mcc",
    thr: float = 0.50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Item-level percentile bootstrap 95% CI returning (point, lo, hi)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    fn = _metric_fn(metric, thr)
    obs = fn(y, p)

    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        v = fn(y[idx], p[idx])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def paired_item_bootstrap_diff(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    metric: str = "mcc",
    thr: float = 0.50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired item-level bootstrap of M(A) - M(B) returning (obs_diff, lo, hi)."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(probs_a, dtype=float)
    pb = np.asarray(probs_b, dtype=float)
    fn = _metric_fn(metric, thr)
    obs = fn(y, pa) - fn(y, pb)

    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        va = fn(y[idx], pa[idx])
        vb = fn(y[idx], pb[idx])
        if not (np.isnan(va) or np.isnan(vb)):
            diffs.append(va - vb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray,
    metric: str = "roc_auc",
    thr: float = 0.50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-level percentile bootstrap 95% CI resampling whole clone groups (`dup_group`)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    g = np.asarray(groups)
    fn = _metric_fn(metric, thr)
    obs = fn(y, p)

    uniq_groups = np.unique(g)
    grp_to_idx = [np.flatnonzero(g == ug) for ug in uniq_groups]
    n_grp = len(grp_to_idx)

    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_grp, size=n_grp)
        idx = np.concatenate([grp_to_idx[i] for i in sampled])
        v = fn(y[idx], p[idx])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def cluster_bootstrap_two_cohort_diff(
    y_a: np.ndarray,
    p_a: np.ndarray,
    g_a: np.ndarray,
    y_b: np.ndarray,
    p_b: np.ndarray,
    g_b: np.ndarray,
    metric: str = "roc_auc",
    thr: float = 0.50,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Independent cluster bootstrap for M(cohort A) - M(cohort B), bounded strictly in [-1, 1]."""
    fn = _metric_fn(metric, thr)
    obs = fn(np.asarray(y_a, dtype=int), np.asarray(p_a, dtype=float)) - fn(
        np.asarray(y_b, dtype=int), np.asarray(p_b, dtype=float)
    )

    def _prep(y, p, g):
        y = np.asarray(y, dtype=int)
        p = np.asarray(p, dtype=float)
        g = np.asarray(g)
        ugs = np.unique(g)
        return y, p, [np.flatnonzero(g == ug) for ug in ugs]

    ya, pa, idx_a = _prep(y_a, p_a, g_a)
    yb, pb, idx_b = _prep(y_b, p_b, g_b)
    na, nb = len(idx_a), len(idx_b)

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_resamples):
        sa = rng.integers(0, na, size=na)
        sb = rng.integers(0, nb, size=nb)
        ia = np.concatenate([idx_a[i] for i in sa])
        ib = np.concatenate([idx_b[i] for i in sb])
        va = fn(ya[ia], pa[ia])
        vb = fn(yb[ib], pb[ib])
        if not (np.isnan(va) or np.isnan(vb)):
            diffs.append(va - vb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(obs), float(lo), float(hi)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return []
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return [float(x) for x in adj]


def nadeau_bengio_ttest(diffs: np.ndarray, nb_ratio: float = 0.25) -> dict:
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd * np.sqrt(1.0 / n + nb_ratio)
    if se > 0:
        t_stat = m / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat = float("inf") if m != 0 else 0.0
        p_val = 0.0 if m != 0 else 1.0
    tq = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n_pairs": n,
        "mean_diff": m,
        "sd_diff": sd,
        "ci95_lo": m - tq * se,
        "ci95_hi": m + tq * se,
        "t_stat": float(t_stat),
        "p_val": p_val,
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def fmt_ci(val: float, lo: float, hi: float, nd: int = 3) -> str:
    return f"{val:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"

