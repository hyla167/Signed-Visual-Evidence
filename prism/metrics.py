from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_curve


def auroc(score, wrong) -> float:
    s = np.asarray(score, np.float64)
    y = np.asarray(wrong).astype(bool)
    if y.all() or (~y).all() or len(s) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tpr_at_fpr(score, wrong, target: float = 0.10) -> float:
    y = np.asarray(wrong).astype(int)
    if y.all() or not y.any():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, np.asarray(score, float), pos_label=1)
    return float(tpr[np.abs(fpr - target).argmin()])


def cpc(score, wrong, num_bins: int = 50) -> float:
    s = np.asarray(score, float)
    acc = 1.0 - np.asarray(wrong, float)
    lo, hi = s.min(), s.max()
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        return float("nan")
    edges = np.linspace(lo, hi, num_bins + 1)
    lowers = edges[:-1].copy()
    lowers[0] = lo - 1e-5
    xs, ys = [], []
    for lower, upper in zip(lowers, edges[1:]):
        idx = np.where((s > lower) & (s <= upper))[0]
        if len(idx):
            xs.append(lower)
            ys.append(1.0 - float((acc[idx] == 1).sum()) / len(idx))
    if len(xs) < 3 or np.std(ys) < 1e-12:
        return float("nan")
    return float(abs(pearsonr(np.array(xs), np.array(ys))[0]))


ALL = {"auroc": auroc, "tpr10": tpr_at_fpr, "cpc": cpc}
