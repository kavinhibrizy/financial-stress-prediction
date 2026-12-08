"""V9 Step 6: Full 15-fold sweep over final v9 pools, stacker/calibrator regularization,
diagnostic verification vs v8, and generation of 3 validated Zindi submission CSVs in v9/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v5" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v8"))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from exp6_final_stack_and_subs import apply_prior_shift_15fold, eval_segslope_15fold
from step4_joint_stage2_eval import apply_monocubic, fit_monocubic_calibrator
from utils import N_SPLITS, REPEAT_SEEDS, SEED, SEG_MAP, get_cv_splits, paired_comparison, score, set_global_determinism


def eval_candidate(name, pool_tag, mnames, Zo, Zt, y, seg_tr, seg_te, splits, v8_o, lam=0.005, lam_slope=0.015, lam_cal=5e-4):
    so_sl, st_sl, info = eval_segslope_15fold(Zo, Zt, y, seg_tr, seg_te, splits, lam=lam, lam_slope=lam_slope)
    co = np.zeros_like(so_sl)
    ct = np.zeros_like(st_sl)
    for rep in range(3):
        for _, (tr_i, va_i) in enumerate(splits[rep]):
            pmc = fit_monocubic_calibrator(so_sl[rep, tr_i], y[tr_i], lam=lam_cal)
            co[rep, va_i] = apply_monocubic(so_sl[rep, va_i], pmc)
            ct[rep] += apply_monocubic(st_sl[rep], pmc) / N_SPLITS
    cso, cst, c_te = apply_prior_shift_15fold(co, ct, y, splits)
    r = paired_comparison(expit(cso), expit(v8_o), y, splits, name, "v8_base")
    rep_scores = [score(y, np.clip(expit(cso[i]), 1e-4, 1.0 - 1e-4)) for i in range(3)]
    probs_te = np.clip(expit(cst.mean(axis=0)), 1e-4, 1.0 - 1e-4)
    print(
        f"  {name:34s} | bag_LL={r['bag_ll']:.5f} AUC={r['bag_auc']:.5f} bag_S={r['bag_score']:.5f} "
        f"rep={np.mean(rep_scores):.5f} | vs_v8: d={r['delta']:+.6f}±{r['se']:.6f} (t={r['t_stat']:+.2f}, {r['pos_repeats']}/3) "
        f"| w={np.round(info['mean_w'], 3)} a={np.round(info['mean_a'], 4)}",
        flush=True,
    )
    return {
        "name": name,
        "pool_tag": pool_tag,
        "models": mnames,
        "lam": lam,
        "lam_slope": lam_slope,
        "lam_cal": lam_cal,
        "bag_ll": float(r["bag_ll"]),
        "bag_auc": float(r["bag_auc"]),
        "bag_score": float(r["bag_score"]),
        "mean_rep_score": float(np.mean(rep_scores)),
        "rep_scores": [float(x) for x in rep_scores],
        "vs_v8_delta": float(r["delta"]),
        "vs_v8_se": float(r["se"]),
        "vs_v8_t": float(r["t_stat"]),
        "vs_v8_pos": int(r["pos_repeats"]),
        "c_test": float(c_te),
        "mean_w": [float(x) for x in info["mean_w"]],
        "mean_a": [float(x) for x in info["mean_a"]],
        "mean_d": [float(x) for x in info["mean_d"]],
        "oof_logits": cso,
        "test_logits": cst,
        "probs": probs_te,
    }


def main():
    set_global_determinism(SEED)
    t0 = time.time()
    ROOT = Path(__file__).resolve().parent.parent
    V5_CACHE = ROOT / "v5" / "cache"
    V8_DIR = ROOT / "v8"
    V9_DIR = ROOT / "v9"
    V9_CACHE = V9_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    sample_sub = pd.read_csv(ROOT / "SampleSubmission.csv")
    v8_sub1 = pd.read_csv(V8_DIR / "sub_1_v8_best.csv")["Target"].values

    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    v8_o = np.load(V9_CACHE / "v8_base_oof_logits.npy")

    lin10_o = np.load(V5_CACHE / "p2a_LinLGB_30_10s_oof_logits.npy")
    lin10_t = np.load(V5_CACHE / "p2a_LinLGB_30_10s_test_logits.npy")
    plr10_o = np.load(V5_CACHE / "p2a_PLR_35_10s_oof_logits.npy")
    plr10_t = np.load(V5_CACHE / "p2a_PLR_35_10s_test_logits.npy")
    xgb1_o = np.load(V5_CACHE / "v3_V4_XGB1_oof_logits.npy")
    xgb1_t = np.load(V5_CACHE / "v3_V4_XGB1_test_logits.npy")
    lgb10_o = np.load(V5_CACHE / "p2a_V4_LGB2_10s_oof_logits.npy")
    lgb10_t = np.load(V5_CACHE / "p2a_V4_LGB2_10s_test_logits.npy")
    dis10_o = np.load(V9_CACHE / "v9_PLR35_PureDis_10s_oof_logits.npy")
    dis10_t = np.load(V9_CACHE / "v9_PLR35_PureDis_10s_test_logits.npy")

    pools = [
        (
            "Repl_Dis10s",
            ["LinLGB_10s", "PLR35_PureDis_10s", "V4_XGB1", "V4_LGB2_10s"],
            np.stack([lin10_o, dis10_o, xgb1_o, lgb10_o], -1),
            np.stack([lin10_t, dis10_t, xgb1_t, lgb10_t], -1),
        ),
        (
            "AvgPLR_4m",
            ["LinLGB_10s", "Avg_PLR35_Dis+Ref", "V4_XGB1", "V4_LGB2_10s"],
            np.stack([lin10_o, 0.5 * (plr10_o + dis10_o), xgb1_o, lgb10_o], -1),
            np.stack([lin10_t, 0.5 * (plr10_t + dis10_t), xgb1_t, lgb10_t], -1),
        ),
        (
            "5m_10s+Dis10s",
            ["LinLGB_10s", "PLR_35_10s", "V4_XGB1", "V4_LGB2_10s", "PLR35_PureDis_10s"],
            np.stack([lin10_o, plr10_o, xgb1_o, lgb10_o, dis10_o], -1),
            np.stack([lin10_t, plr10_t, xgb1_t, lgb10_t, dis10_t], -1),
        ),
    ]

    print("=== 15-FOLD FINAL POOL & REGULARIZATION SWEEP (vs v8_base 0.73804) ===", flush=True)
    all_cands = []
    for tag, mnames, Zo, Zt in pools:
        for lam, lam_sl, lam_c in [
            (0.005, 0.015, 5e-4),
            (0.003, 0.015, 5e-4),
            (0.005, 0.025, 5e-4),
            (0.005, 0.015, 3e-4),
        ]:
            cname = f"{tag}|lw{lam}_ls{lam_sl}_lc{lam_c}"
            all_cands.append(
                eval_candidate(cname, tag, mnames, Zo, Zt, y, seg_tr, seg_te, splits, v8_o, lam=lam, lam_slope=lam_sl, lam_cal=lam_c)
            )

    # Pick overall best + best from each distinct pool tag (CV-only selection)
    all_cands.sort(key=lambda d: (d["bag_score"], d["mean_rep_score"]), reverse=True)
    best_overall = all_cands[0]
    best_by_tag = {}
    for c in all_cands:
        if c["pool_tag"] not in best_by_tag:
            best_by_tag[c["pool_tag"]] = c

    chosen = [
        ("sub_1_v9_best.csv", best_overall),
        ("sub_2_v9_avgplr.csv", best_by_tag["AvgPLR_4m"]),
        ("sub_3_v9_5m.csv", best_by_tag["5m_10s+Dis10s"]),
    ]

    # If best_overall already has pool_tag == AvgPLR_4m, keep Repl_Dis10s for sub_2 so all 3 are distinct pools
    if best_overall["pool_tag"] == "AvgPLR_4m":
        chosen[1] = ("sub_2_v9_repldis.csv", best_by_tag["Repl_Dis10s"])

    np.save(V9_CACHE / "v9_best_oof_logits.npy", best_overall["oof_logits"])
    np.save(V9_CACHE / "v9_best_test_logits.npy", best_overall["test_logits"])

    # Segment & calibration bin breakdown vs v8_base
    p_v8 = expit(v8_o.mean(axis=0))
    p_v9 = expit(best_overall["oof_logits"].mean(axis=0))
    print(f"\n=== SEGMENT BREAKDOWN: {best_overall['name']} vs v8_base ===", flush=True)
    for seg_name, s_id in SEG_MAP.items():
        m = seg_tr == s_id
        print(
            f"  {seg_name} (n={m.sum():5d}): "
            f"v8(LL={log_loss(y[m], p_v8[m]):.5f} AUC={roc_auc_score(y[m], p_v8[m]):.5f} S={score(y[m], p_v8[m]):.5f}) -> "
            f"v9(LL={log_loss(y[m], p_v9[m]):.5f} AUC={roc_auc_score(y[m], p_v9[m]):.5f} S={score(y[m], p_v9[m]):.5f}) | "
            f"dS={score(y[m], p_v9[m]) - score(y[m], p_v8[m]):+.6f}",
            flush=True,
        )

    print("\n=== PROBABILITY BIN CALIBRATION (v9 vs v8) ===", flush=True)
    bins = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0]
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p_v9 >= a) & (p_v9 < b)
        print(
            f"  [{a:.2f}, {b:.2f}): n={m.sum():5d} true={y[m].mean():.4f} v8={p_v8[m].mean():.4f} v9={p_v9[m].mean():.4f}",
            flush=True,
        )

    manifest = []
    for fname, item in chosen:
        df = sample_sub[["ID"]].copy()
        df["Target"] = item["probs"]
        assert list(df.columns) == ["ID", "Target"]
        assert len(df) == 30000 and (df["ID"].values == sample_sub["ID"].values).all()
        assert np.isfinite(df["Target"].values).all()
        assert df["Target"].min() >= 1e-4 - 1e-12 and df["Target"].max() <= 1.0 - 1e-4 + 1e-12
        out_path = V9_DIR / fname
        df.to_csv(out_path, index=False)

        corr_v8 = float(np.corrcoef(item["probs"], v8_sub1)[0, 1])
        mad_v8 = float(np.mean(np.abs(item["probs"] - v8_sub1)))
        rec = {k: v for k, v in item.items() if k not in ("oof_logits", "test_logits", "probs")}
        rec["file"] = fname
        rec["test_mean"] = float(item["probs"].mean())
        rec["test_std"] = float(item["probs"].std())
        rec["test_min"] = float(item["probs"].min())
        rec["test_max"] = float(item["probs"].max())
        rec["corr_vs_v8_sub1"] = corr_v8
        rec["mad_vs_v8_sub1"] = mad_v8
        manifest.append(rec)
        print(
            f"\nWrote v9/{fname}: {item['name']} | bag_S={item['bag_score']:.5f} (rep={item['mean_rep_score']:.5f}) "
            f"| d_v8={item['vs_v8_delta']:+.6f} (t={item['vs_v8_t']:+.2f}, {item['vs_v8_pos']}/3) "
            f"| test_mean={rec['test_mean']:.6f} corr_v8={corr_v8:.6f} MAD={mad_v8:.6f}",
            flush=True,
        )

    with open(V9_CACHE / "v9_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone Step 6 in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
