"""Second-level CV stackers: Equal-weight logit calibrator and Constrained L2 Segment Stacker."""

from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import log_loss, roc_auc_score
from utils import score


def eval_equal_weight_logit(Z_oofs_3rep: np.ndarray, Z_tests_3rep: np.ndarray, y: np.ndarray, splits):
    """
    Z_oofs_3rep: shape (3, N, M)
    Z_tests_3rep: shape (3, N_test, M)
    """
    n_rep, n_tr, _ = Z_oofs_3rep.shape
    n_te = Z_tests_3rep.shape[1]
    oof_logits = np.zeros((n_rep, n_tr))
    test_logits = np.zeros((n_rep, n_te))
    slopes, b0s = [], []

    for rep, folds in enumerate(splits):
        z_eq = Z_oofs_3rep[rep].mean(axis=1)
        zt_eq = Z_tests_3rep[rep].mean(axis=1)
        for tr_idx, va_idx in folds:
            def nll(p):
                z = p[0] * z_eq[tr_idx] + p[1]
                return np.mean(np.logaddexp(0.0, z) - y[tr_idx] * z)
            res = minimize(nll, [1.0, 0.0], method="BFGS")
            oof_logits[rep, va_idx] = res.x[0] * z_eq[va_idx] + res.x[1]
            test_logits[rep] += (res.x[0] * zt_eq + res.x[1]) / len(folds)
            slopes.append(res.x[0]); b0s.append(res.x[1])

    return oof_logits, test_logits, {"slope": float(np.mean(slopes)), "b0": float(np.mean(b0s))}


def eval_constrained_seg_stacker(
    Z_oofs_3rep: np.ndarray,
    Z_tests_3rep: np.ndarray,
    y: np.ndarray,
    seg_tr: np.ndarray,
    seg_te: np.ndarray,
    splits,
    lam: float = 0.005,
):
    n_rep, n_tr, k_m = Z_oofs_3rep.shape
    n_te = Z_tests_3rep.shape[1]
    oof_logits = np.zeros((n_rep, n_tr))
    test_logits = np.zeros((n_rep, n_te))
    ws, b0s, ds = [], [], []

    for rep, folds in enumerate(splits):
        Z_oof = Z_oofs_3rep[rep]
        Z_te = Z_tests_3rep[rep]
        for tr_idx, va_idx in folds:
            def nll(p):
                w, b0, d = p[:k_m], p[k_m], p[k_m + 1:k_m + 4]
                z = Z_oof[tr_idx] @ w + b0 + d[seg_tr[tr_idx]]
                return np.mean(np.logaddexp(0.0, z) - y[tr_idx] * z) + lam * (np.sum((w - 1.0 / k_m) ** 2) + np.sum(d ** 2))
            bnds = [(0.0, None)] * k_m + [(None, None)] * 4
            init_p = np.array([1.0 / k_m] * k_m + [0.0, 0.0, 0.0, 0.0])
            res = minimize(nll, init_p, method="L-BFGS-B", bounds=bnds)
            w, b0, d = res.x[:k_m], res.x[k_m], res.x[k_m + 1:k_m + 4]
            oof_logits[rep, va_idx] = Z_oof[va_idx] @ w + b0 + d[seg_tr[va_idx]]
            test_logits[rep] += (Z_te @ w + b0 + d[seg_te]) / len(folds)
            ws.append(w); b0s.append(b0); ds.append(d)

    info = {
        "mean_w": np.mean(ws, axis=0),
        "mean_b0": float(np.mean(b0s)),
        "mean_d": np.mean(ds, axis=0),
    }
    return oof_logits, test_logits, info
