"""Phase 3: Generate 3 validated submission CSVs in v5/ ranked strictly by 15-fold CV."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score

from utils import N_SPLITS, REPEAT_SEEDS, SEED, get_cv_splits, score, set_global_determinism


def solve_prior_shift(logits: np.ndarray, target_prior: float) -> float:
    return float(
        brentq(lambda c: float(expit(logits + c).mean()) - target_prior, -5.0, 5.0, xtol=1e-10)
    )


def apply_fold_prior_shift(oof_logits: np.ndarray, test_logits: np.ndarray, y: np.ndarray, splits, apply_shift: bool):
    if not apply_shift:
        return oof_logits.copy(), test_logits.copy(), 0.0
    shifted_oof = np.zeros_like(oof_logits)
    for rep in range(len(splits)):
        for _, (tr_idx, va_idx) in enumerate(splits[rep]):
            c_va = solve_prior_shift(oof_logits[rep, va_idx], float(y[tr_idx].mean()))
            shifted_oof[rep, va_idx] = oof_logits[rep, va_idx] + c_va
    bag_te_l = test_logits.mean(axis=0)
    c_te = solve_prior_shift(bag_te_l, 0.15)
    return shifted_oof, test_logits + c_te, c_te


def eval_oof_metrics(oof_logits: np.ndarray, y: np.ndarray, splits):
    bag_p = np.clip(expit(oof_logits.mean(axis=0)), 1e-4, 1.0 - 1e-4)
    rep_scores = [score(y, np.clip(expit(oof_logits[r]), 1e-4, 1.0 - 1e-4)) for r in range(len(splits))]
    return {
        "bag_ll": float(log_loss(y, bag_p)),
        "bag_auc": float(roc_auc_score(y, bag_p)),
        "bag_score": float(score(y, bag_p)),
        "mean_rep_score": float(np.mean(rep_scores)),
        "rep_scores": [float(s) for s in rep_scores],
    }


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_DIR = Path(__file__).resolve().parent
    CACHE_DIR = V5_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    sample_sub = pd.read_csv(ROOT / "SampleSubmission.csv")
    y = tr["liquidity_stress_next_30d"].values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    with open(CACHE_DIR / "p2e_f_summary.json", "r") as f:
        summ = json.load(f)

    eq_oof = np.load(CACHE_DIR / "p2e_eq_oof_logits.npy")
    eq_te = np.load(CACHE_DIR / "p2e_eq_test_logits.npy")
    seg005_oof = np.load(CACHE_DIR / "p2e_seg005_oof_logits.npy")
    seg005_te = np.load(CACHE_DIR / "p2e_seg005_test_logits.npy")
    seg010_oof = np.load(CACHE_DIR / "p2e_seg010_oof_logits.npy")
    seg010_te = np.load(CACHE_DIR / "p2e_seg010_test_logits.npy")

    apply_shift = bool(summ["prior_best"]["non_harmful"])
    print(f"Chosen config: {summ['chosen_label']} | Best stack: {summ['best_stack_name']} | Apply prior shift (0.15): {apply_shift}", flush=True)

    # Candidate pool for the 3 diverse final submissions
    candidates = [
        ("SegStack_lam0.005", seg005_oof, seg005_te),
        ("SegStack_lam0.01", seg010_oof, seg010_te),
        ("EqualWeight", eq_oof, eq_te),
        ("Blend50_Eq_Seg005", 0.5 * eq_oof + 0.5 * seg005_oof, 0.5 * eq_te + 0.5 * seg005_te),
    ]

    evaluated = []
    for cname, coof, cte in candidates:
        s_oof, s_te, c_te = apply_fold_prior_shift(coof, cte, y, splits, apply_shift)
        m = eval_oof_metrics(s_oof, y, splits)
        bag_te_p = np.clip(expit(s_te.mean(axis=0)), 1e-4, 1.0 - 1e-4)
        evaluated.append({
            "name": cname,
            "bag_ll": m["bag_ll"],
            "bag_auc": m["bag_auc"],
            "bag_score": m["bag_score"],
            "mean_rep_score": m["mean_rep_score"],
            "c_test": float(c_te),
            "test_mean": float(bag_te_p.mean()),
            "test_min": float(bag_te_p.min()),
            "test_max": float(bag_te_p.max()),
            "probs": bag_te_p,
        })

    # Rank strictly by 15-fold mean repeat CV score (then bag score), respecting Phase 2e best selection if needed
    evaluated.sort(key=lambda d: (d["mean_rep_score"], d["bag_score"]), reverse=True)

    # Select top 3 distinct candidates (ensure #1 matches Phase 2e winner if EqualWeight rule triggered)
    best_by_gate = summ["best_stack_name"]
    ordered = []
    for item in evaluated:
        if item["name"] == best_by_gate:
            ordered.append(item)
            break
    for item in evaluated:
        if item not in ordered and len(ordered) < 3:
            ordered.append(item)

    filenames = [
        "sub_1_primary_cv_best.csv",
        "sub_2_secondary_cv.csv",
        "sub_3_tertiary_diverse.csv",
    ]
    manifest = []
    for fname, item in zip(filenames, ordered):
        out_df = sample_sub[["ID"]].copy()
        out_df["Target"] = item["probs"]
        assert list(out_df.columns) == list(sample_sub.columns)
        assert len(out_df) == len(sample_sub)
        assert (out_df["ID"].values == sample_sub["ID"].values).all()
        assert np.isfinite(out_df["Target"].values).all()
        assert (out_df["Target"].values >= 1e-4).all() and (out_df["Target"].values <= 1.0 - 1e-4).all()

        out_path = V5_DIR / fname
        out_df.to_csv(out_path, index=False)
        row_info = {
            "file": fname,
            "model": item["name"],
            "bag_ll": item["bag_ll"],
            "bag_auc": item["bag_auc"],
            "bag_score": item["bag_score"],
            "mean_rep_score": item["mean_rep_score"],
            "test_mean": item["test_mean"],
            "test_min": item["test_min"],
            "test_max": item["test_max"],
            "c_test": item["c_test"],
        }
        manifest.append(row_info)
        print(
            f"  Wrote {fname}: {item['name']} | bag_LL={item['bag_ll']:.5f}, bag_AUC={item['bag_auc']:.5f}, bag_Score={item['bag_score']:.5f}, mean_rep={item['mean_rep_score']:.5f} | mean={item['test_mean']:.6f} [{item['test_min']:.5f}, {item['test_max']:.5f}]",
            flush=True,
        )

    # Optional read-only comparison with existing submission_v3.csv if present
    sub_v3_path = ROOT / "submission_v3.csv"
    if sub_v3_path.exists():
        v3_df = pd.read_csv(sub_v3_path)
        for item, row_info in zip(ordered, manifest):
            corr = float(np.corrcoef(item["probs"], v3_df["Target"].values)[0, 1])
            mad = float(np.mean(np.abs(item["probs"] - v3_df["Target"].values)))
            row_info["corr_vs_v3"] = corr
            row_info["mad_vs_v3"] = mad
            print(f"    vs submission_v3.csv ({row_info['file']}): corr={corr:.6f}, MAD={mad:.6f}", flush=True)

    with open(CACHE_DIR / "p3_submissions_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
