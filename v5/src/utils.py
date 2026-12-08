"""Shared constants, Zindi metric, CV splits, and paired 15-fold statistical tests."""

from __future__ import annotations

import os
import numpy as np
from scipy.special import logit, expit
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

SEED = 42
REPEAT_SEEDS = [42, 1042, 2042]
N_SPLITS = 5
SEG_MAP = {"HVC": 0, "LVC": 1, "MVC": 2}
REF_LOGLOSS = 0.595


def set_global_determinism(seed: int = SEED) -> None:
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Zindi multi-metric leaderboard score: 0.6*(1 - LL/0.595) + 0.4*ROC_AUC."""
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    ll = log_loss(y_true, p, labels=[0, 1])
    auc = roc_auc_score(y_true, p)
    return float(0.6 * (1.0 - ll / REF_LOGLOSS) + 0.4 * auc)


def get_cv_splits(y: np.ndarray, repeat_seeds: list[int] = REPEAT_SEEDS, n_splits: int = N_SPLITS):
    """Return list of repeats; each repeat is a list of (tr_idx, va_idx) tuples."""
    all_splits = []
    for rseed in repeat_seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rseed)
        all_splits.append(list(skf.split(np.zeros(len(y)), y)))
    return all_splits


def bag_logits_to_prob(oof_logits_3rep: np.ndarray) -> np.ndarray:
    """Average logits across repeats and apply sigmoid."""
    return expit(np.mean(oof_logits_3rep, axis=0))


def probs_to_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return logit(np.clip(p, eps, 1.0 - eps))


def paired_comparison(
    oof_new_prob: np.ndarray,
    oof_ref_prob: np.ndarray,
    y: np.ndarray,
    splits,
    name_new: str = "new",
    name_ref: str = "ref",
) -> dict:
    """
    Compare two (3, N) OOF probability arrays over 15 paired folds.
    Gate: t > 2.0, positive mean in 3/3 repeats, and mean paired gain >= +0.0002.
    """
    fold_new, fold_ref = [], []
    rep_deltas = []
    rep_scores_new, rep_scores_ref = [], []

    for rep_idx, folds in enumerate(splits):
        r_diffs = []
        for _, va_idx in folds:
            sn = score(y[va_idx], oof_new_prob[rep_idx, va_idx])
            sr = score(y[va_idx], oof_ref_prob[rep_idx, va_idx])
            fold_new.append(sn)
            fold_ref.append(sr)
            r_diffs.append(sn - sr)
        rep_deltas.append(float(np.mean(r_diffs)))
        rep_scores_new.append(score(y, oof_new_prob[rep_idx]))
        rep_scores_ref.append(score(y, oof_ref_prob[rep_idx]))

    fold_new = np.asarray(fold_new)
    fold_ref = np.asarray(fold_ref)
    diffs = fold_new - fold_ref
    mean_delta = float(diffs.mean())
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    t_stat = float(mean_delta / (se + 1e-12))
    pos_repeats = int(sum(d > 0.0 for d in rep_deltas))

    # Also compute 3-repeat bagged OOF metrics
    bag_new = expit(np.mean(probs_to_logits(oof_new_prob), axis=0))
    bag_ref = expit(np.mean(probs_to_logits(oof_ref_prob), axis=0))
    ll_new, auc_new, sc_new = log_loss(y, bag_new), roc_auc_score(y, bag_new), score(y, bag_new)
    ll_ref, auc_ref, sc_ref = log_loss(y, bag_ref), roc_auc_score(y, bag_ref), score(y, bag_ref)

    passed = (t_stat > 2.0) and (pos_repeats == len(splits)) and (mean_delta >= 0.0002)
    return {
        "name_new": name_new,
        "name_ref": name_ref,
        "fold_mean_new": float(fold_new.mean()),
        "fold_mean_ref": float(fold_ref.mean()),
        "delta": mean_delta,
        "se": se,
        "t_stat": t_stat,
        "pos_repeats": pos_repeats,
        "rep_deltas": rep_deltas,
        "bag_ll": ll_new,
        "bag_auc": auc_new,
        "bag_score": sc_new,
        "bag_delta": float(sc_new - sc_ref),
        "passed": passed,
    }
