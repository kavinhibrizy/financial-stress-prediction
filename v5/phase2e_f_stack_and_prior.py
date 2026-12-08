"""Phase 2e & 2f: Constrained segment stacker vs equal-weight logit comparison and prior shift to 0.15."""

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
    """Find scalar intercept delta c such that mean(expit(logits + c)) == target_prior."""
    return float(
        brentq(lambda c: float(expit(logits + c).mean()) - target_prior, -5.0, 5.0, xtol=1e-10)
    )


def evaluate_stack_suite(
    label: str,
    model_names: list[str],
    Z_oofs: np.ndarray,
    Z_tests: np.ndarray,
    y: np.ndarray,
    seg_tr: np.ndarray,
    seg_te: np.ndarray,
    splits,
):
    print(f"\n=== STACK SUITE: {label} ({len(model_names)} models: {model_names}) ===", flush=True)
    eq_oof, eq_te, eq_info = eval_equal_weight_logit(Z_oofs, Z_tests, y, splits)
    eq_bag_p = expit(eq_oof.mean(axis=0))
    print(
        f"  EqualWeight_Logit | bag_LL={log_loss(y, eq_bag_p):.5f} | bag_AUC={roc_auc_score(y, eq_bag_p):.5f} | bag_Score={score(y, eq_bag_p):.5f} | slope={eq_info['slope']:.4f}, b0={eq_info['b0']:.4f}",
        flush=True,
    )

    results = {"EqualWeight": (eq_oof, eq_te, eq_info, None)}
    for lam in [0.005, 0.01]:
        seg_oof, seg_te_out, seg_info = eval_constrained_seg_stacker(
            Z_oofs, Z_tests, y, seg_tr, seg_te, splits, lam=lam
        )
        res = paired_comparison(
            expit(seg_oof), expit(eq_oof), y, splits, f"SegStack(lam={lam})", "EqualWeight"
        )
        w = np.asarray(seg_info["mean_w"], dtype=float)
        flagged = [(m, float(wi)) for m, wi in zip(model_names, w) if wi > 0.30]
        print(
            f"  SegStack(lam={lam:.3f}) vs EqualWeight | delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3 | bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_delta={res['bag_delta']:+.6f}) | beats>2SE={res['t_stat'] > 2.0}",
            flush=True,
        )
        print(f"    mean_w={dict(zip(model_names, np.round(w, 4)))} | weight>0.30 flags={flagged}", flush=True)
        print(f"    mean_b0={seg_info['mean_b0']:.4f}, mean_d={np.round(seg_info['mean_d'], 4)}", flush=True)
        results[f"SegStack_lam{lam}"] = (seg_oof, seg_te_out, seg_info, res)
    return results


def test_prior_shift(
    name: str,
    oof_logits: np.ndarray,
    test_logits: np.ndarray,
    y: np.ndarray,
    splits,
):
    """Evaluate prior-matching shift (target=0.15 on test, fold train prior on OOF va folds)."""
    shifted_oof = np.zeros_like(oof_logits)
    fold_shifts = []
    for rep in range(len(splits)):
        for fold, (tr_idx, va_idx) in enumerate(splits[rep]):
            tr_prior = float(y[tr_idx].mean())
            c_va = solve_prior_shift(oof_logits[rep, va_idx], tr_prior)
            shifted_oof[rep, va_idx] = oof_logits[rep, va_idx] + c_va
            fold_shifts.append(c_va)

    res = paired_comparison(
        expit(shifted_oof), expit(oof_logits), y, splits, f"{name}+PriorShift", name
    )
    te_bag_logits = test_logits.mean(axis=0)
    unshifted_te_p = expit(te_bag_logits)
    c_te = solve_prior_shift(te_bag_logits, 0.15)
    shifted_te_p = expit(te_bag_logits + c_te)

    unshifted_oof_p = expit(oof_logits.mean(axis=0))
    shifted_oof_p = expit(shifted_oof.mean(axis=0))
    print(f"\n=== PHASE 2f PRIOR SHIFT CHECK: {name} ===", flush=True)
    print(
        f"  OOF mean unshifted={unshifted_oof_p.mean():.6f} -> shifted={shifted_oof_p.mean():.6f} (avg fold c={np.mean(fold_shifts):+.6f})",
        flush=True,
    )
    print(
        f"  OOF paired delta={res['delta']:+.6f} ± {res['se']:.6f} (t={res['t_stat']:+.2f}), pos_rep={res['pos_repeats']}/3 | bag_LL={res['bag_ll']:.5f}, bag_AUC={res['bag_auc']:.5f}, bag_Score={res['bag_score']:.5f} (bag_delta={res['bag_delta']:+.6f})",
        flush=True,
    )
    print(
        f"  Test mean unshifted={unshifted_te_p.mean():.6f} -> c_test={c_te:+.6f} -> shifted_mean={shifted_te_p.mean():.6f}",
        flush=True,
    )
    return {
        "name": name,
        "oof_unshifted_mean": float(unshifted_oof_p.mean()),
        "oof_shifted_mean": float(shifted_oof_p.mean()),
        "oof_delta": float(res["delta"]),
        "oof_se": float(res["se"]),
        "oof_t": float(res["t_stat"]),
        "oof_bag_score_unshifted": float(score(y, unshifted_oof_p)),
        "oof_bag_score_shifted": float(res["bag_score"]),
        "oof_bag_delta": float(res["bag_delta"]),
        "test_unshifted_mean": float(unshifted_te_p.mean()),
        "test_c_shift": float(c_te),
        "test_shifted_mean": float(shifted_te_p.mean()),
        "non_harmful": bool(res["delta"] >= -1e-5 and res["t_stat"] > -2.0),
    }


def main():
    set_global_determinism(SEED)
    ROOT = Path(__file__).resolve().parent.parent
    V5_DIR = Path(__file__).resolve().parent
    CACHE_DIR = V5_DIR / "cache"

    tr = pd.read_csv(ROOT / "Train.csv")
    te = pd.read_csv(ROOT / "Test.csv")
    y = tr["liquidity_stress_next_30d"].values
    seg_tr = tr["segment"].map(SEG_MAP).values
    seg_te = te["segment"].map(SEG_MAP).values
    splits = get_cv_splits(y, REPEAT_SEEDS, N_SPLITS)

    # Exact v3 4-model ensemble + optional all-7 historical pool check
    v3_names = ["LinLGB_30", "PLR_35", "V4_XGB1", "V4_LGB2"]
    Z_v3_oof = np.stack([np.load(CACHE_DIR / f"v3_{m}_oof_logits.npy") for m in v3_names], axis=-1)
    Z_v3_te = np.stack([np.load(CACHE_DIR / f"v3_{m}_test_logits.npy") for m in v3_names], axis=-1)

    base_suite = evaluate_stack_suite(
        "Exact v3 4-model Base", v3_names, Z_v3_oof, Z_v3_te, y, seg_tr, seg_te, splits
    )

    all7_names = ["V1_ref", "LinLGB_30", "PLR_35", "EBM_35", "V4_XGB1", "V4_XGB2", "V4_LGB2"]
    Z_all7_oof = np.stack([np.load(CACHE_DIR / f"v3_{m}_oof_logits.npy") for m in all7_names], axis=-1)
    Z_all7_te = np.stack([np.load(CACHE_DIR / f"v3_{m}_test_logits.npy") for m in all7_names], axis=-1)
    all7_suite = evaluate_stack_suite(
        "All 7 Cached v3/v4 Models", all7_names, Z_all7_oof, Z_all7_te, y, seg_tr, seg_te, splits
    )

    res_all7_vs_v3 = paired_comparison(
        expit(all7_suite["SegStack_lam0.005"][0]),
        expit(base_suite["SegStack_lam0.005"][0]),
        y,
        splits,
        "All7_Seg005",
        "v3_4_Seg005",
    )
    print(
        f"\n  All7 vs v3_4 SegStack(0.005) -> delta={res_all7_vs_v3['delta']:+.6f} ± {res_all7_vs_v3['se']:.6f} (t={res_all7_vs_v3['t_stat']:+.2f}), pos_rep={res_all7_vs_v3['pos_repeats']}/3 | PASS={res_all7_vs_v3['passed']}",
        flush=True,
    )

    tabm_oof_path = CACHE_DIR / "p2d_TabM_oof_logits.npy"
    tabm_accepted = False
    tabm_suite = None
    if tabm_oof_path.exists():
        tabm_oof = np.load(tabm_oof_path)
        tabm_te = np.load(CACHE_DIR / "p2d_TabM_test_logits.npy")
        tabm_suite = evaluate_stack_suite(
            "v3_4 Base + TabM_k32",
            v3_names + ["TabM_k32"],
            np.concatenate([Z_v3_oof, tabm_oof[..., None]], axis=-1),
            np.concatenate([Z_v3_te, tabm_te[..., None]], axis=-1),
            y,
            seg_tr,
            seg_te,
            splits,
        )
        res_add_eq = paired_comparison(
            expit(tabm_suite["EqualWeight"][0]),
            expit(base_suite["EqualWeight"][0]),
            y,
            splits,
            "Eq+TabM",
            "EqBase",
        )
        res_add_seg = paired_comparison(
            expit(tabm_suite["SegStack_lam0.005"][0]),
            expit(base_suite["SegStack_lam0.005"][0]),
            y,
            splits,
            "Seg+TabM",
            "SegBase",
        )
        print(
            f"\n  TabM Gate vs Base EqWeight -> delta={res_add_eq['delta']:+.6f} ± {res_add_eq['se']:.6f} (t={res_add_eq['t_stat']:+.2f}), pos_rep={res_add_eq['pos_repeats']}/3 | PASS={res_add_eq['passed']}",
            flush=True,
        )
        print(
            f"  TabM Gate vs Base SegStack -> delta={res_add_seg['delta']:+.6f} ± {res_add_seg['se']:.6f} (t={res_add_seg['t_stat']:+.2f}), pos_rep={res_add_seg['pos_repeats']}/3 | PASS={res_add_seg['passed']}",
            flush=True,
        )
        tabm_accepted = bool(res_add_eq["passed"] or res_add_seg["passed"])

        # Also check All7 + TabM as reference comparison
        all7_tabm_suite = evaluate_stack_suite(
            "All7 + TabM_k32",
            all7_names + ["TabM_k32"],
            np.concatenate([Z_all7_oof, tabm_oof[..., None]], axis=-1),
            np.concatenate([Z_all7_te, tabm_te[..., None]], axis=-1),
            y,
            seg_tr,
            seg_te,
            splits,
        )
        res_a7t = paired_comparison(
            expit(all7_tabm_suite["SegStack_lam0.005"][0]),
            expit(base_suite["SegStack_lam0.005"][0]),
            y,
            splits,
            "All7+TabM",
            "v3_4_Seg005",
        )
        print(
            f"  All7+TabM vs v3_4 SegStack -> delta={res_a7t['delta']:+.6f} ± {res_a7t['se']:.6f} (t={res_a7t['t_stat']:+.2f}), pos_rep={res_a7t['pos_repeats']}/3 | PASS={res_a7t['passed']}",
            flush=True,
        )

    # Pick winning base pool (only upgrade from v3_4 if strict paired gate passed)
    if tabm_accepted and res_all7_vs_v3["passed"]:
        # check All7+TabM vs All7 and v3_4+TabM
        best_a7t = all7_tabm_suite["SegStack_lam0.005"][3]["bag_score"]
        best_v3t = tabm_suite["SegStack_lam0.005"][3]["bag_score"]
        chosen_suite, chosen_label = (all7_tabm_suite, "All7+TabM") if best_a7t > best_v3t else (tabm_suite, "v3_4+TabM")
    elif tabm_accepted:
        chosen_suite, chosen_label = tabm_suite, "v3_4+TabM"
    elif res_all7_vs_v3["passed"]:
        chosen_suite, chosen_label = all7_suite, "All7"
    else:
        chosen_suite, chosen_label = base_suite, "v3_4_base"

    # Decide between EqualWeight and Constrained_SegStack (ship EqualWeight unless SegStack beats by > 2 SE)
    seg005_oof, seg005_te, _, res_005 = chosen_suite["SegStack_lam0.005"]
    seg010_oof, seg010_te, _, res_010 = chosen_suite["SegStack_lam0.01"]
    eq_oof, eq_te, _, _ = chosen_suite["EqualWeight"]

    candidates = [("EqualWeight", eq_oof, eq_te, 0.0)]
    if res_005["t_stat"] > 2.0:
        candidates.append(("SegStack_lam0.005", seg005_oof, seg005_te, res_005["bag_score"]))
    if res_010["t_stat"] > 2.0:
        candidates.append(("SegStack_lam0.01", seg010_oof, seg010_te, res_010["bag_score"]))

    if len(candidates) == 1:
        best_name, best_oof, best_te = "EqualWeight", eq_oof, eq_te
        print(f"\n=== PHASE 2e VERDICT ({chosen_label}): EqualWeight selected (SegStack did not beat by >2 SE) ===", flush=True)
    else:
        best_name, best_oof, best_te, _ = max(candidates[1:], key=lambda x: x[3])
        print(f"\n=== PHASE 2e VERDICT ({chosen_label}): {best_name} selected (>2 SE over EqualWeight) ===", flush=True)

    np.save(CACHE_DIR / "p2e_eq_oof_logits.npy", eq_oof)
    np.save(CACHE_DIR / "p2e_eq_test_logits.npy", eq_te)
    np.save(CACHE_DIR / "p2e_seg005_oof_logits.npy", seg005_oof)
    np.save(CACHE_DIR / "p2e_seg005_test_logits.npy", seg005_te)
    np.save(CACHE_DIR / "p2e_seg010_oof_logits.npy", seg010_oof)
    np.save(CACHE_DIR / "p2e_seg010_test_logits.npy", seg010_te)
    np.save(CACHE_DIR / "p2e_best_oof_logits.npy", best_oof)
    np.save(CACHE_DIR / "p2e_best_test_logits.npy", best_te)

    prior_best = test_prior_shift(f"{chosen_label}_{best_name}", best_oof, best_te, y, splits)
    prior_eq = test_prior_shift(f"{chosen_label}_EqualWeight", eq_oof, eq_te, y, splits)
    prior_seg005 = test_prior_shift(f"{chosen_label}_SegStack_lam0.005", seg005_oof, seg005_te, y, splits)

    summary = {
        "tabm_accepted": tabm_accepted,
        "chosen_label": chosen_label,
        "best_stack_name": best_name,
        "prior_best": prior_best,
        "prior_eq": prior_eq,
        "prior_seg005": prior_seg005,
    }
    with open(CACHE_DIR / "p2e_f_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Phase 2e/2f outputs to v5/cache/.", flush=True)


if __name__ == "__main__":
    main()
