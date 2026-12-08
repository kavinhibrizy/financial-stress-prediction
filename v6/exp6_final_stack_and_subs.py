"""Final v6 Evaluation: CatBoost_d2 + SegSlope stacker + PriorShift(0.15) and submission builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from exp5_interactions_and_sweep import apply_segstack_slopes, fit_segstack_with_slopes
from stacker import eval_constrained_seg_stacker, eval_equal_weight_logit
from utils import (
    N_SPLITS,
    REPEAT_SEEDS,
    SEED,
    SEG_MAP,
    get_cv_splits,
    paired_comparison,
    score,
    set_global_determinism,
)


def solve_prior_shift(logits: np.ndarray, target_prior: float) -> float:
    return float(
        brentq(lambda c: float(expit(logits + c).mean()) - target_prior, -5.0, 5.0, xtol=1e-10)
    )


def apply_prior_shift_15fold(oof_logits: np.ndarray, test_logits: np.ndarray, y: np.ndarray, splits):
    shifted_oof = np.zeros_like(oof_logits)
    for rep in range(len(splits)):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            c_va = solve_prior_shift(oof_logits[rep, va_idx], float(y[tr_idx].mean()))
            shifted_oof[rep, va_idx] = oof_logits[rep, va_idx] + c_va
    bag_te_l = test_logits.mean(axis=0)
    c_te = solve_prior_shift(bag_te_l, 0.15)
    return shifted_oof, test_logits + c_te, c_te


def eval_segslope_15fold(Z_oof, Z_te, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.01):
    sl_oof = np.zeros((Z_oof.shape[0], Z_oof.shape[1]))
    sl_te = np.zeros((Z_te.shape[0], Z_te.shape[1]))
    ws, bs, ds, as_ = [], [], [], []
    for rep in range(len(splits)):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            w, b0, d, a = fit_segstack_with_slopes(
                Z_oof[rep, tr_idx], y[tr_idx], seg_tr[tr_idx], lam=lam, lam_slope=lam_slope
            )
            sl_oof[rep, va_idx] = apply_segstack_slopes(Z_oof[rep, va_idx], seg_tr[va_idx], w, b0, d, a)
            sl_te[rep] += apply_segstack_slopes(Z_te[rep], seg_te, w, b0, d, a) / N_SPLITS
            ws.append(w)
            bs.append(b0)
            ds.append(d)
            as_.append(a)
    return sl_oof, sl_te, {
        "mean_w": np.mean(ws, axis=0),
        "mean_b0": float(np.mean(bs)),
        "mean_d": np.mean(ds, axis=0),
        "mean_a": np.mean(as_, axis=0),
    }


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V6_DIR = ROOT / "v6"
    V6_CACHE = V6_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    sample_sub = pd.read_csv(ROOT / "SampleSubmission.csv")
    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_oof = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_v3_te = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)
    v3_seg_oof = np.load(V5_CACHE / "v3_segstack_oof_logits.npy")
    v5_best_oof, v5_best_te, _ = apply_prior_shift_15fold(
        v3_seg_oof, np.load(V5_CACHE / "v3_segstack_test_logits.npy"), y, splits
    )

    cb_path = V6_CACHE / "exp3_CatBoost_d2_oof_logits.npy"
    pools = [("v3_4", v3_names, Z_v3_oof, Z_v3_te)]
    if cb_path.exists():
        cb_oof = np.load(cb_path)
        cb_te = np.load(V6_CACHE / "exp3_CatBoost_d2_test_logits.npy")
        pools.append(("v3_4+CatBoost", v3_names + ["CatBoost_d2"], np.concatenate([Z_v3_oof, cb_oof[..., None]], -1), np.concatenate([Z_v3_te, cb_te[..., None]], -1)))

    candidates = []
    for pname, mnames, Zo, Zt in pools:
        print(f"\n=== POOL: {pname} ({mnames}) ===", flush=True)
        # 1. EqualWeight
        eq_o, eq_t, _ = eval_equal_weight_logit(Zo, Zt, y, splits)
        eq_so, eq_st, c_eq = apply_prior_shift_15fold(eq_o, eq_t, y, splits)
        # 2. SegStack (lam=0.005)
        s_o, s_t, s_info = eval_constrained_seg_stacker(Zo, Zt, y, seg_tr, seg_te, splits, lam=0.005)
        s_so, s_st, c_s = apply_prior_shift_15fold(s_o, s_t, y, splits)
        # 3. SegSlope (lam_slope in 0.005, 0.02)
        sl005_o, sl005_t, sl005_info = eval_segslope_15fold(Zo, Zt, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
        sl005_so, sl005_st, c_sl005 = apply_prior_shift_15fold(sl005_o, sl005_t, y, splits)
        sl020_o, sl020_t, sl020_info = eval_segslope_15fold(Zo, Zt, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.020)
        sl020_so, sl020_st, c_sl020 = apply_prior_shift_15fold(sl020_o, sl020_t, y, splits)

        for cname, co, ct, c_te, info in [
            (f"{pname}|Eq+Shift", eq_so, eq_st, c_eq, {"mean_w": np.full(len(mnames), 1.0 / len(mnames))}),
            (f"{pname}|SegStack+Shift", s_so, s_st, c_s, s_info),
            (f"{pname}|SegSlope005+Shift", sl005_so, sl005_st, c_sl005, sl005_info),
            (f"{pname}|SegSlope020+Shift", sl020_so, sl020_st, c_sl020, sl020_info),
        ]:
            r_vs_v3 = paired_comparison(expit(co), expit(v3_seg_oof), y, splits, cname, "v3_raw")
            r_vs_v5 = paired_comparison(expit(co), expit(v5_best_oof), y, splits, cname, "v5_best")
            rep_scores = [score(y, np.clip(expit(co[i]), 1e-4, 1.0 - 1e-4)) for i in range(3)]
            print(
                f"  {cname:28s} | bag_LL={r_vs_v5['bag_ll']:.5f} AUC={r_vs_v5['bag_auc']:.5f} Score={r_vs_v5['bag_score']:.5f} rep={np.mean(rep_scores):.5f} | vs_v5: d={r_vs_v5['delta']:+.6f}±{r_vs_v5['se']:.6f} (t={r_vs_v5['t_stat']:+.2f}, {r_vs_v5['pos_repeats']}/3) | vs_v3: d={r_vs_v3['delta']:+.6f} (t={r_vs_v3['t_stat']:+.2f})",
                flush=True,
            )
            print(f"    w={dict(zip(mnames, np.round(info['mean_w'], 4)))}" + (f" a={np.round(info['mean_a'], 4)}" if "mean_a" in info else ""), flush=True)
            candidates.append({
                "name": cname,
                "bag_ll": r_vs_v5["bag_ll"],
                "bag_auc": r_vs_v5["bag_auc"],
                "bag_score": r_vs_v5["bag_score"],
                "mean_rep_score": float(np.mean(rep_scores)),
                "vs_v5_delta": r_vs_v5["delta"],
                "vs_v5_se": r_vs_v5["se"],
                "vs_v5_t": r_vs_v5["t_stat"],
                "vs_v5_pos": r_vs_v5["pos_repeats"],
                "c_test": float(c_te),
                "probs": np.clip(expit(ct.mean(axis=0)), 1e-4, 1.0 - 1e-4),
            })

    # Rank strictly by 15-fold mean_rep_score (then bag_score)
    candidates.sort(key=lambda d: (d["mean_rep_score"], d["bag_score"]), reverse=True)
    v5_sub1 = pd.read_csv(ROOT / "v5" / "sub_1_primary_cv_best.csv")["Target"].values
    out_manifest = []
    for idx, item in enumerate(candidates[:3], start=1):
        fname = f"sub_{idx}_v6_{'best' if idx == 1 else ('second' if idx == 2 else 'third')}.csv"
        df = sample_sub[["ID"]].copy()
        df["Target"] = item["probs"]
        assert len(df) == 30000 and (df["ID"].values == sample_sub["ID"].values).all()
        df.to_csv(V6_DIR / fname, index=False)
        corr_v5 = float(np.corrcoef(item["probs"], v5_sub1)[0, 1])
        mad_v5 = float(np.mean(np.abs(item["probs"] - v5_sub1)))
        rec = {k: v for k, v in item.items() if k != "probs"}
        rec["file"] = fname
        rec["corr_vs_v5_sub1"] = corr_v5
        rec["mad_vs_v5_sub1"] = mad_v5
        rec["test_mean"] = float(item["probs"].mean())
        out_manifest.append(rec)
        print(f"\nWrote v6/{fname}: {item['name']} | Score={item['bag_score']:.5f} (rep={item['mean_rep_score']:.5f}) | mean={rec['test_mean']:.6f} | corr_vs_v5={corr_v5:.6f} MAD={mad_v5:.6f}", flush=True)

    with open(V6_CACHE / "v6_manifest.json", "w") as f:
        json.dump(out_manifest, f, indent=2)


if __name__ == "__main__":
    main()
