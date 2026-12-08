"""Evaluate pure-DL and full v7 ensembles across 15 folds and write validated v7 submissions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from stacker import eval_constrained_seg_stacker, eval_equal_weight_logit
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V7_DIR = ROOT / "v7"
    V7_CACHE = V7_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    sample_sub = pd.read_csv(ROOT / "SampleSubmission.csv")
    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    # Load baseline v6_best
    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_o = np.stack([np.load(V5_CACHE / f"v3_{m}_oof_logits.npy") for m in v3_names], -1)
    Z_v3_t = np.stack([np.load(V5_CACHE / f"v3_{m}_test_logits.npy") for m in v3_names], -1)
    s_v6, st_v6, _ = eval_segslope_15fold(Z_v3_o, Z_v3_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    v6_o, _, _ = apply_prior_shift_15fold(s_v6, st_v6, y, splits)

    # Load DL caches
    plr35_10s_o = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")
    plr35_10s_t = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")
    plr45_o = np.load(V7_CACHE / "PLR45_5s_oof_logits.npy")
    plr45_t = np.load(V7_CACHE / "PLR45_5s_test_logits.npy")
    tabm_o = np.load(V5_CACHE / "p2d_TabM_oof_logits.npy")
    tabm_t = np.load(V5_CACHE / "p2d_TabM_test_logits.npy")

    # 1. Pure Deep Learning ensembles
    Z_dl2_o = np.stack([plr35_10s_o, plr45_o], -1)
    Z_dl2_t = np.stack([plr35_10s_t, plr45_t], -1)
    dl2_so, dl2_st, _ = eval_segslope_15fold(Z_dl2_o, Z_dl2_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    dl2_o, dl2_t, _ = apply_prior_shift_15fold(dl2_so, dl2_st, y, splits)

    Z_dl3_o = np.stack([plr35_10s_o, plr45_o, tabm_o], -1)
    Z_dl3_t = np.stack([plr35_10s_t, plr45_t, tabm_t], -1)
    dl3_so, dl3_st, _ = eval_segslope_15fold(Z_dl3_o, Z_dl3_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    dl3_o, dl3_t, _ = apply_prior_shift_15fold(dl3_so, dl3_st, y, splits)

    # 2. Hybrid DL-boosted ensembles (v3_4 + PLR45_5s, and 10s_v3_4 + PLR45_5s)
    Z_hyb1_o = np.concatenate([Z_v3_o, plr45_o[..., None]], -1)
    Z_hyb1_t = np.concatenate([Z_v3_t, plr45_t[..., None]], -1)
    h1_so, h1_st, h1_info = eval_segslope_15fold(Z_hyb1_o, Z_hyb1_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    h1_o, h1_t, c_h1 = apply_prior_shift_15fold(h1_so, h1_st, y, splits)

    Z10_o = np.stack([
        np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy"),
        plr35_10s_o,
        np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy"),
        np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy"),
        plr45_o,
    ], -1)
    Z10_t = np.stack([
        np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy"),
        plr35_10s_t,
        np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy"),
        np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy"),
        plr45_t,
    ], -1)
    h2_so, h2_st, h2_info = eval_segslope_15fold(Z10_o, Z10_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.005)
    h2_o, h2_t, c_h2 = apply_prior_shift_15fold(h2_so, h2_st, y, splits)

    # Also test lam_slope=0.020 on Z10
    h3_so, h3_st, h3_info = eval_segslope_15fold(Z10_o, Z10_t, y, seg_tr, seg_te, splits, lam=0.005, lam_slope=0.020)
    h3_o, h3_t, c_h3 = apply_prior_shift_15fold(h3_so, h3_st, y, splits)

    rows = []
    for name, co, ct, info in [
        ("PureDL_2Net(PLR35_10s+PLR45)", dl2_o, dl2_t, None),
        ("PureDL_3Net(+TabM)", dl3_o, dl3_t, None),
        ("v7_Hyb(v3+PLR45)_SegSl005", h1_o, h1_t, h1_info),
        ("v7_Hyb(10s+PLR45)_SegSl005", h2_o, h2_t, h2_info),
        ("v7_Hyb(10s+PLR45)_SegSl020", h3_o, h3_t, h3_info),
    ]:
        r = paired_comparison(expit(co), expit(v6_o), y, splits, name, "v6_best")
        rep_sc = float(np.mean([score(y, np.clip(expit(co[i]), 1e-4, 1.0 - 1e-4)) for i in range(3)]))
        print(
            f"{name:28s} | LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} Score={r['bag_score']:.5f} rep={rep_sc:.5f} | vs_v6: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3)",
            flush=True,
        )
        if info is not None:
            print(f"  weights={np.round(info['mean_w'], 4)} slopes={np.round(info['mean_a'], 4)}", flush=True)
        rows.append({
            "name": name,
            "bag_ll": r["bag_ll"],
            "bag_auc": r["bag_auc"],
            "bag_score": r["bag_score"],
            "mean_rep_score": rep_sc,
            "vs_v6_delta": r["delta"],
            "vs_v6_se": r["se"],
            "vs_v6_t": r["t_stat"],
            "vs_v6_pos": r["pos_repeats"],
            "probs": np.clip(expit(ct.mean(axis=0)), 1e-4, 1.0 - 1e-4),
        })

    # Write top-2 hybrid submissions + best pure-DL submission
    best_hyb = max([r for r in rows if "Hyb" in r["name"]], key=lambda d: (d["mean_rep_score"], d["bag_score"]))
    second_hyb = sorted([r for r in rows if "Hyb" in r["name"] and r is not best_hyb], key=lambda d: (d["mean_rep_score"], d["bag_score"]), reverse=True)[0]
    best_puredl = max([r for r in rows if "PureDL" in r["name"]], key=lambda d: (d["mean_rep_score"], d["bag_score"]))

    for fname, item in [
        ("sub_1_v7_hybrid_best.csv", best_hyb),
        ("sub_2_v7_hybrid_alt.csv", second_hyb),
        ("sub_3_v7_pure_dl.csv", best_puredl),
    ]:
        df = sample_sub[["ID"]].copy()
        df["Target"] = item["probs"]
        assert len(df) == 30000 and (df["ID"].values == sample_sub["ID"].values).all() and np.isfinite(df["Target"].values).all()
        df.to_csv(V7_DIR / fname, index=False)
        print(f"Wrote v7/{fname} ({item['name']}): Score={item['bag_score']:.5f} LL={item['bag_ll']:.5f} AUC={item['bag_auc']:.5f} mean={df['Target'].mean():.6f}", flush=True)

    with open(V7_CACHE / "v7_summary.json", "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "probs"} for r in rows], f, indent=2)


if __name__ == "__main__":
    main()
