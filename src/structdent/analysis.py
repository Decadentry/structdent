"""Across-scan analyses: do voxelwise statistics predict structural variability or bias?"""

from __future__ import annotations

import numpy as np
from scipy import stats


def spearman(x, y) -> dict[str, float]:
    """Spearman rank correlation with its two-sided p-value (NaN for < 3 pairs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": int(ok.sum())}
    r = stats.spearmanr(x[ok], y[ok])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum())}


def loo_r2(
    features: np.ndarray, target: np.ndarray, ridge: float = 1e-3, groups=None
) -> dict[str, float]:
    """Leave-one-out (or leave-one-group-out) R^2 of a ridge linear model (standardised features).

    With ``groups`` (e.g. scan ids when several structures come from one scan), whole groups are
    held out together so that rows from the same scan never inform their own prediction.

    Returns both the in-sample R^2 (as reported by many papers) and the leave-one-out
    predictive R^2 (1 - PRESS / TSS), which can be negative when there is no signal.
    """
    x = np.asarray(features, float)
    y = np.asarray(target, float)
    if x.ndim == 1:
        x = x[:, None]
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    if len(g) != len(y):
        raise ValueError("groups must have one entry per row")
    x, y, g = x[ok], y[ok], g[ok]
    n, p = x.shape
    if n < p + 3:
        return {"r2_in_sample": float("nan"), "r2_loo": float("nan"), "n": int(n), "n_groups": 0}

    def fit(xt, yt):
        mu, sd = xt.mean(0), xt.std(0)
        sd[sd == 0] = 1
        z = (xt - mu) / sd
        a = np.c_[np.ones(len(z)), z]
        reg = ridge * np.eye(a.shape[1])
        reg[0, 0] = 0
        beta = np.linalg.solve(a.T @ a + reg, a.T @ yt)
        return lambda xn: np.c_[np.ones(len(xn)), (xn - mu) / sd] @ beta

    tss = float(((y - y.mean()) ** 2).sum())
    if tss == 0:
        return {"r2_in_sample": float("nan"), "r2_loo": float("nan"), "n": int(n), "n_groups": 0}
    pred_in = fit(x, y)(x)
    r2_in = 1 - float(((y - pred_in) ** 2).sum()) / tss
    press = 0.0
    for gi in np.unique(g):
        test = g == gi
        if (~test).sum() < p + 2:
            return {"r2_in_sample": r2_in, "r2_loo": float("nan"), "n": int(n), "n_groups": 0}
        press += float(((y[test] - fit(x[~test], y[~test])(x[test])) ** 2).sum())
    return {
        "r2_in_sample": r2_in,
        "r2_loo": 1 - press / tss,
        "n": int(n),
        "n_groups": int(np.unique(g).size),
    }


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, stat=np.mean) -> list[float]:
    """Percentile bootstrap 95% CI of a statistic over cases."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
