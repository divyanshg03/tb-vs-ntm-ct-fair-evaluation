"""Evaluation helpers used by every analysis, so results always come with an interval and comparisons are paired.

auc_ci      pooled AUC with a patient-level STRATIFIED bootstrap percentile interval (class counts kept fixed in every resample)
paired_diff AUC(p1) - AUC(p2) on the SAME resamples: difference, interval and a two-sided bootstrap p-value
fold_auc    mean and spread of per-fold AUCs (report next to the pooled AUC: pooling mixes folds whose scores sit on different scales)
fmt         '0.700 [0.650, 0.750]'
A difference is only called a gain if its interval excludes 0. With ~100-500 patients the noise in AUC is about +-0.03 to +-0.05.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def _fast_auc(y, p):
    """Rank-based AUC (Mann-Whitney U), identical to sklearn's value including ties, about 20x faster for bootstrapping."""
    r = rankdata(p); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _resamples(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def auc_ci(y, p, n_boot=2000, seed=0, alpha=0.05):
    y, p = np.asarray(y), np.asarray(p, float)
    a = roc_auc_score(y, p)
    b = np.array([_fast_auc(y[i], p[i]) for i in _resamples(y, n_boot, seed)])
    return a, float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def paired_diff(y, p1, p2, n_boot=2000, seed=0, alpha=0.05):
    y, p1, p2 = np.asarray(y), np.asarray(p1, float), np.asarray(p2, float)
    d = roc_auc_score(y, p1) - roc_auc_score(y, p2)
    b = np.array([_fast_auc(y[i], p1[i]) - _fast_auc(y[i], p2[i]) for i in _resamples(y, n_boot, seed)])
    pv = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return float(d), float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2)), float(pv)


def fold_auc(y, p, fold):
    y, p, fold = np.asarray(y), np.asarray(p, float), np.asarray(fold)
    a = np.array([roc_auc_score(y[fold == k], p[fold == k]) for k in np.unique(fold)])
    return float(a.mean()), float(a.std())


def fmt(a, lo=None, hi=None):
    return f"{a:.3f}" if lo is None else f"{a:.3f} [{lo:.3f}, {hi:.3f}]"


# ----------------------------------------------------------------------------------------------------------------------------------------------
# Within-stratum ("same month") AUC. Scan date alone predicts NTM vs TB with AUC ~0.80 on this dataset, so a pooled AUC can be earned from the
# calendar. The stratified AUC compares each NTM patient ONLY with TB patients from the same stratum (scan month), so nothing about the calendar
# can help: it is the Mantel-Haenszel-style pooled concordance over all within-stratum (NTM, TB) pairs. Strata with only one class add nothing.
# ----------------------------------------------------------------------------------------------------------------------------------------------
def _codes(strata):
    """Integer codes = rank of the stratum in sorted order (so iteration order, and therefore the bootstrap draws, match np.unique(strata))."""
    return np.unique(np.asarray(strata), return_inverse=True)[1].astype(np.int64).ravel()


def _sauc(y, p, s):
    """Stratified AUC on integer stratum codes s (y int 0/1). Vectorised: one grouped rank instead of a Python loop over strata."""
    n_g = np.bincount(s); n1 = np.bincount(s, weights=y).astype(float); den = float((n1 * (n_g - n1)).sum())
    if den == 0:
        return np.nan
    r = pd.Series(p).groupby(s).rank(method="average").values          # within-stratum average ranks (ties count 0.5)
    return float((r[y == 1].sum() - (n1 * (n1 + 1) / 2).sum()) / den)


def strat_auc(y, p, strata):
    return _sauc(np.asarray(y).astype(np.int64), np.asarray(p, float), _codes(strata))


def n_pairs(y, strata):
    y, strata = np.asarray(y), np.asarray(strata)
    return int(sum(int(y[strata == s].sum()) * int((1 - y[strata == s]).sum()) for s in np.unique(strata)))


def _strat_resamples(y, strata, n_boot, seed):
    """Bootstrap within every (stratum, class) cell, so stratum sizes and class counts never change."""
    rng = np.random.default_rng(seed)
    cells = [np.flatnonzero((strata == s) & (y == c)) for s in np.unique(strata) for c in (0, 1)]
    cells = [c for c in cells if len(c)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(c, len(c)) for c in cells])


def strat_auc_ci(y, p, strata, n_boot=2000, seed=0, alpha=0.05):
    y, p, strata = np.asarray(y).astype(np.int64), np.asarray(p, float), _codes(strata)
    a = _sauc(y, p, strata)
    b = np.array([_sauc(y[i], p[i], strata[i]) for i in _strat_resamples(y, strata, n_boot, seed)])
    return a, float(np.nanquantile(b, alpha / 2)), float(np.nanquantile(b, 1 - alpha / 2))


def strat_paired_diff(y, p1, p2, strata, n_boot=2000, seed=0, alpha=0.05):
    y, p1, p2, strata = np.asarray(y).astype(np.int64), np.asarray(p1, float), np.asarray(p2, float), _codes(strata)
    d = _sauc(y, p1, strata) - _sauc(y, p2, strata)
    b = np.array([_sauc(y[i], p1[i], strata[i]) - _sauc(y[i], p2[i], strata[i]) for i in _strat_resamples(y, strata, n_boot, seed)])
    pv = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return float(d), float(np.nanquantile(b, alpha / 2)), float(np.nanquantile(b, 1 - alpha / 2)), float(pv)
