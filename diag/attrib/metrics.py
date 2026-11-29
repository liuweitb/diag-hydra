"""Multi-label attribution metrics (task §6). Y: (n, K) {0,1}; P: (n, K) independent probabilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of one binary label (equal-width bins)."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10):
    """(bin centre, mean predicted, observed frequency, count) per non-empty bin."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [((edges[b] + edges[b + 1]) / 2, p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum()))
            for b in range(bins) if (idx == b).any()]


def evaluate(Y: np.ndarray, P: np.ndarray, types: list[str], threshold: float = 0.5) -> dict:
    Y, P = np.asarray(Y, int), np.clip(np.asarray(P, float), EPS, 1 - EPS)
    per = {}
    for k, t in enumerate(types):
        y, p = Y[:, k], P[:, k]
        both = 0 < y.sum() < len(y)
        per[t] = dict(
            prevalence=float(y.mean()),
            auroc=float(roc_auc_score(y, p)) if both else float("nan"),
            ap=float(average_precision_score(y, p)) if y.sum() else float("nan"),
            brier=float(np.mean((p - y) ** 2)),
            nll=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            ece=ece(y, p),
        )
    H = P >= threshold
    tp, fp, fn = (H & (Y == 1)).sum(0), (H & (Y == 0)).sum(0), (~H & (Y == 1)).sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    mean = lambda key: float(np.nanmean([per[t][key] for t in types]))
    return dict(
        per_type=per,
        mAP=mean("ap"), mean_auroc=mean("auroc"), mean_brier=mean("brier"), mean_nll=mean("nll"), mean_ece=mean("ece"),
        subset_accuracy=float((H == (Y == 1)).all(1).mean()),
        hamming_loss=float((H != (Y == 1)).mean()),
        micro_f1=float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)),
        macro_f1=float(np.nanmean(f1)),
        top1_hit=float(Y[np.arange(len(Y)), P.argmax(1)].mean()),
        n=int(len(Y)),
    )


def cooccurrence_confusion(Y: np.ndarray, P: np.ndarray, types: list[str], threshold: float = 0.5) -> np.ndarray:
    """C[i, j] = among episodes whose TRUE set contains type i, the fraction where type j is PREDICTED
    (>= threshold). Diagonal = recall; off-diagonal mass on j with Y[:, j] = 0 = confusion i -> j."""
    Y, H = np.asarray(Y, bool), np.asarray(P) >= threshold
    C = np.full((len(types), len(types)), np.nan)
    for i in range(len(types)):
        m = Y[:, i]
        if m.any():
            C[i] = H[m].mean(0)
    return C
