"""Step 4: Evaluate Joint SegSlope + MonoCubic Calibration + PriorShift(0.15) and build validated v8 submissions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold, solve_prior_shift
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism


def fit_monocubic_calibrator(z_tr: np.ndarray, y_tr: np.ndarray, lam: float = 5e-4):
    """Strictly monotone (df/dz >= 0.20 on [-5, 5]) smooth cubic logit calibrator."""
    zc = np.clip(z_tr, -5.0, 5.0)
    F = np.column_stack([z_tr, (zc / 3.0) ** 2, (zc / 3.0) ** 3])
    grid = np.linspace(-5.0, 5.0, 100)
    dgrid = np.column_stack([np.ones_like(grid), (2.0 / 9.0) * grid, (3.0 / 27.0) * (grid ** 2)])

    def obj(p):
        eta = p[0] + F @ p[1:]
        prob = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y_tr * np.log(prob) + (1.0 - y_tr) * np.log(1.0 - prob))
        return nll + lam * np.sum(p[2:] ** 2)

    x0 = np.array([0.0, 1.0, 0.0, 0.0])
    cons = {"type": "ineq", "fun": lambda p: (dgrid @ p[1:]) - 0.20}
    res = minimize(obj, x0, method="SLSQP", constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
    return res.x


def apply_monocubic(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -5.0, 5.0)
    F = np.column_stack([z, (zc / 3.0) ** 2, (zc / 3.0) ** 3])
    return p[0] + F @ p[1:]


def fit_joint_seg_monocubic_stacker(Z, y, seg, lam_w=0.005, lam_d=0.01, lam_a=0.005, lam_c=5e-4):
    """Jointly optimize simplex weights w_m, segment offsets d_s, segment slopes a_s, and global cubic S-curve."""
    M = Z.shape[1]
    seg_masks = [(seg == s) for s in (0, 1, 2)]
    grid = np.linspace(-5.0, 5.0, 80)

    def loss_fn(params):
        w = params[:M]
        b0 = params[M]
        d = params[M + 1 : M + 4]
        a = params[M + 4 : M + 7]
        c2, c3 = params[M + 7], params[M + 8]
        base = Z @ w
        z_seg = np.empty_like(base)
        for s in (0, 1, 2):
            ms = seg_masks[s]
            z_seg[ms] = b0 + d[s] + (1.0 + a[s]) * base[ms]
        zc = np.clip(z_seg, -5.0, 5.0)
        eta = z_seg + c2 * ((zc / 3.0) ** 2) + c3 * ((zc / 3.0) ** 3)
        p = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        return nll + lam_w * np.sum((w - 1.0 / M) ** 2) + lam_d * np.sum(d ** 2) + lam_a * np.sum(a ** 2) + lam_c * (c2 ** 2 + c3 ** 2)

    x0 = np.concatenate([np.full(M, 1.0 / M), [0.0], np.zeros(3), np.zeros(3), [0.15, 0.25]])
    bounds = [(0.03, 1.0)] * M + [(-2.0, 2.0)] + [(-1.0, 1.0)] * 3 + [(-0.5, 0.5)] * 3 + [(-1.0, 1.0), (-1.0, 1.0)]
    cons = [
        {"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0},
        {"type": "eq", "fun": lambda p: np.sum(p[M + 1 : M + 4])},
        {"type": "eq", "fun": lambda p: np.sum(p[M + 4 : M + 7])},
        {"type": "ineq", "fun": lambda p: 1.0 + p[M + 7] * (2.0 / 9.0) * grid + p[M + 8] * (3.0 / 27.0) * (grid ** 2) - 0.20},
    ]
    res = minimize(loss_fn, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-9})
    return res.x


def apply_joint_seg_monocubic(Z, seg, params):
    M = Z.shape[1]
    w = params[:M]
    b0 = params[M]
    d = params[M + 1 : M + 4]
    a = params[M + 4 : M + 7]
    c2, c3 = params[M + 7], params[M + 8]
    base = Z @ w
    z_seg = np.empty_like(base)
    for s in (0, 1, 2):
        ms = (seg == s)
        z_seg[ms] = b0 + d[s] + (1.0 + a[s]) * base[ms]
    zc = np.clip(z_seg, -5.0, 5.0)
    return z_seg + c2 * ((zc / 3.0) ** 2) + c3 * ((zc / 3.0) ** 3)


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V7_CACHE = ROOT / "v7" / "cache"
    V8_DIR = ROOT / "v8"
    V8_CACHE = V8_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    sample_sub = pd.read_csv(ROOT / "SampleSubmission.csv")
    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    v7_o = np.load(V7_CACHE / "v7_best_oof_logits.npy")
    v7_t = np.load(V7_CACHE / "v7_best_test_logits.npy")

    # Also test 10-seed + PLR45_5s pool (5 models) and v3_4 pool (4 models)
    Z5_o = np.stack([
        np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy"),
        np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy"),
        np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy"),
        np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy"),
        np.load(V7_CACHE / "PLR45_5s_oof_logits.npy"),
    ], -1)
    Z5_t = np.stack([
        np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy"),
        np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy"),
        np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy"),
        np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy"),
        np.load(V7_CACHE / "PLR45_5s_test_logits.npy"),
    ], -1)

    Z4_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)
    Z4_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]], -1)

    # Extra optional winning V8 candidate if cached on 15 folds
    extra_o_path = V8_CACHE / "v8_winner_oof_logits.npy"
    pools = [("5m_10s+PLR45", Z5_o, Z5_t), ("4m_v3", Z4_o, Z4_t)]
    if extra_o_path.exists():
        eo = np.load(extra_o_path)
        et = np.load(V8_CACHE / "v8_winner_test_logits.npy")
        pools.insert(0, ("6m_+V8win", np.concatenate([Z5_o, eo[..., None]], -1), np.concatenate([Z5_t, et[..., None]], -1)))

    candidates = []
    for pname, Zo, Zt in pools:
        # Pipeline A: SegSlope(0.005) -> OOF MonoCubic(lam=5e-4) -> PriorShift(0.15)
        so_sl, st_sl, info_sl = eval_segslope_15fold(Zo, Zt, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
        cal_o = np.zeros_like(so_sl)
        cal_t = np.zeros_like(st_sl)
        for rep in range(3):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                p_mc = fit_monocubic_calibrator(so_sl[rep, tr_idx], y[tr_idx], lam=5e-4)
                cal_o[rep, va_idx] = apply_monocubic(so_sl[rep, va_idx], p_mc)
                cal_t[rep] += apply_monocubic(st_sl[rep], p_mc) / N_SPLITS
        cal_so, cal_st, c_te1 = apply_prior_shift_15fold(cal_o, cal_t, y, splits)

        # Pipeline B: Joint SegSlope + MonoCubic Stacker -> PriorShift(0.15)
        j_o = np.zeros_like(so_sl)
        j_t = np.zeros_like(st_sl)
        j_params = []
        for rep in range(3):
            for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
                jp = fit_joint_seg_monocubic_stacker(Zo[rep, tr_idx], y[tr_idx], seg_tr[tr_idx], lam_w=0.005, lam_a=0.005, lam_c=5e-4)
                j_o[rep, va_idx] = apply_joint_seg_monocubic(Zo[rep, va_idx], seg_tr[va_idx], jp)
                j_t[rep] += apply_joint_seg_monocubic(Zt[rep], seg_te, jp) / N_SPLITS
                j_params.append(jp)
        j_so, j_st, c_te2 = apply_prior_shift_15fold(j_o, j_t, y, splits)

        # Also Pipeline C: Two-stage MonoCubic WITHOUT post-PriorShift (since intercept b0 calibrated inside MonoCubic)
        for label, co, ct, c_sh in [
            (f"{pname}|SegSl->MonoCub->Shift", cal_so, cal_st, c_te1),
            (f"{pname}|SegSl->MonoCub_raw", cal_o, cal_t, 0.0),
            (f"{pname}|JointSegMonoCub->Shift", j_so, j_st, c_te2),
        ]:
            r = paired_comparison(expit(co), expit(v7_o), y, splits, label, "v7_best")
            rep_sc = float(np.mean([score(y, np.clip(expit(co[i]), 1e-4, 1.0 - 1e-4)) for i in range(3)]))
            print(
                f"{label:32s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} rep={rep_sc:.5f} | vs_v7: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3)",
                flush=True,
            )
            candidates.append({
                "name": label,
                "bag_ll": r["bag_ll"],
                "bag_auc": r["bag_auc"],
                "bag_score": r["bag_score"],
                "mean_rep_score": rep_sc,
                "vs_v7_delta": r["delta"],
                "vs_v7_se": r["se"],
                "vs_v7_t": r["t_stat"],
                "vs_v7_pos": r["pos_repeats"],
                "c_test": float(c_sh),
                "probs": np.clip(expit(ct.mean(axis=0)), 1e-4, 1.0 - 1e-4),
            })

    candidates.sort(key=lambda d: (d["mean_rep_score"], d["bag_score"]), reverse=True)
    # Write top 3 distinct submissions
    chosen = []
    for c in candidates:
        if len(chosen) < 3:
            chosen.append(c)

    v7_sub1 = pd.read_csv(ROOT / "v7" / "sub_1_v7_hybrid_best.csv")["Target"].values
    manifest = []
    for i, item in enumerate(chosen, 1):
        fname = f"sub_{i}_v8_{'best' if i == 1 else ('second' if i == 2 else 'third')}.csv"
        df = sample_sub[["ID"]].copy()
        df["Target"] = item["probs"]
        assert len(df) == 30000 and (df["ID"].values == sample_sub["ID"].values).all()
        df.to_csv(V8_DIR / fname, index=False)
        rec = {k: v for k, v in item.items() if k != "probs"}
        rec["file"] = fname
        rec["test_mean"] = float(item["probs"].mean())
        rec["corr_vs_v7"] = float(np.corrcoef(item["probs"], v7_sub1)[0, 1])
        rec["mad_vs_v7"] = float(np.mean(np.abs(item["probs"] - v7_sub1)))
        manifest.append(rec)
        print(f"Wrote v8/{fname}: {item['name']} | Score={item['bag_score']:.5f} (rep={item['mean_rep_score']:.5f}) | mean={rec['test_mean']:.6f} | MAD_vs_v7={rec['mad_vs_v7']:.6f}", flush=True)

    with open(V8_CACHE / "v8_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
