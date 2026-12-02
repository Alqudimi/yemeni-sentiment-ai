"""Phase 9: Ensemble & Voting System (Hard, Soft, Weighted Soft, Calibrated Temperature-Scaled).

STRICT LEAKAGE RULE:
All temperatures and ensemble weights are optimized EXCLUSIVELY on Validation logits/labels.
Test logits are NEVER inspected until final evaluation of the locked ensemble configuration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score

from src.constants import CANONICAL_LABELS
from src.evaluate import apply_temperature, compute_all_metrics, fit_temperature

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_METRICS_DIR = PROJECT_ROOT / "experiments" / "metrics"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def hard_voting_probs(probs_list: list[np.ndarray]) -> np.ndarray:
    """Majority vote across models (tie-broken by mean probability)."""
    n, c = probs_list[0].shape
    votes = np.zeros((n, c), dtype=np.float64)
    for p in probs_list:
        preds = np.argmax(p, axis=1)
        votes[np.arange(n), preds] += 1.0
    # Add tiny tie-breaker from mean probabilities so argmax is deterministic
    mean_p = np.mean(probs_list, axis=0)
    combined = votes / len(probs_list) + 1e-4 * mean_p
    return combined / combined.sum(axis=1, keepdims=True)


def weighted_probability_blend(probs_list: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w = w / w.sum()
    out = np.zeros_like(probs_list[0], dtype=np.float64)
    for wi, p in zip(w, probs_list):
        out += wi * p
    return out


def optimize_ensemble_weights_on_val(
    val_probs_list: list[np.ndarray],
    val_labels: np.ndarray,
    n_random_restarts: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Optimize convex ensemble weights strictly on Validation Macro F1 (with NLL tie-breaker)."""
    m = len(val_probs_list)
    if m == 1:
        p = val_probs_list[0]
        return np.array([1.0]), float(f1_score(val_labels, p.argmax(axis=1), average="macro"))

    rng = np.random.default_rng(seed)

    # Start with uniform + single-model corners + Dirichlet grid search (smooth & immune to non-smooth F1 local minima)
    candidates = [np.ones(m) / m]
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        candidates.append(e)
    for _ in range(n_random_restarts):
        candidates.append(rng.dirichlet(np.ones(m) * 1.5))

    best_w = candidates[0]
    best_score = -1.0
    for w in candidates:
        blend = weighted_probability_blend(val_probs_list, w)
        mf1 = float(f1_score(val_labels, blend.argmax(axis=1), average="macro", zero_division=0))
        if mf1 > best_score:
            best_score = mf1
            best_w = w

    # Fine-grained local coordinate refinement around best_w on Validation only
    step = 0.08
    for _ in range(4):
        improved = False
        for i in range(m):
            for delta in (-step, step):
                cand = best_w.copy()
                cand[i] = max(0.0, cand[i] + delta)
                if cand.sum() <= 0:
                    continue
                cand = cand / cand.sum()
                blend = weighted_probability_blend(val_probs_list, cand)
                mf1 = float(f1_score(val_labels, blend.argmax(axis=1), average="macro", zero_division=0))
                if mf1 > best_score + 1e-6:
                    best_score = mf1
                    best_w = cand
                    improved = True
        if not improved:
            step *= 0.5

    return best_w / best_w.sum(), best_score


def optimize_nll_weights_on_val(val_probs_list: list[np.ndarray], val_labels: np.ndarray) -> np.ndarray:
    """Convex NLL-minimizing probability blending weights on Validation (smooth & well-generalizing)."""
    m = len(val_probs_list)

    def obj(raw_w: np.ndarray) -> float:
        w = softmax(raw_w)
        blend = weighted_probability_blend(val_probs_list, w)
        p = np.clip(blend[np.arange(len(val_labels)), val_labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    res = minimize(obj, x0=np.zeros(m), method="BFGS")
    return softmax(res.x)


def evaluate_ensemble_suite(
    run_names: list[str],
    eval_test: bool = True,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Hard Voting, Soft Voting, Weighted Soft Voting (F1 & NLL), and Calibrated Weighted Voting."""
    val_df = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet") if eval_test else None
    val_y = val_df["label_id"].to_numpy()
    test_y = test_df["label_id"].to_numpy() if test_df is not None else None

    val_logits_list = []
    test_logits_list = []
    temperatures = []
    val_probs_raw_list = []
    val_probs_cal_list = []
    test_probs_raw_list = []
    test_probs_cal_list = []

    single_val_scores = {}
    single_test_scores = {}

    for rn in run_names:
        rdir = EXP_METRICS_DIR / rn
        vl = np.load(rdir / "val_logits.npy")
        t = fit_temperature(vl, val_y)
        temperatures.append(t)
        val_logits_list.append(vl)
        vpr = softmax(vl, axis=1)
        vpc = apply_temperature(vl, t)
        val_probs_raw_list.append(vpr)
        val_probs_cal_list.append(vpc)

        vm = compute_all_metrics(val_y, vpc, label_2_arr=val_df["label_2"].to_numpy(), label_3_arr=val_df["label_3"].to_numpy())
        single_val_scores[rn] = {
            "macro_f1": round(vm["macro_f1"], 4),
            "weighted_f1": round(vm["weighted_f1"], 4),
            "accuracy": round(vm["accuracy"], 4),
            "ece_cal": round(vm["ece"], 4),
            "temperature": round(t, 4),
        }

        if eval_test and (rdir / "test_logits.npy").exists():
            tl = np.load(rdir / "test_logits.npy")
            test_logits_list.append(tl)
            tpr = softmax(tl, axis=1)
            tpc = apply_temperature(tl, t)
            test_probs_raw_list.append(tpr)
            test_probs_cal_list.append(tpc)
            tm = compute_all_metrics(test_y, tpc, label_2_arr=test_df["label_2"].to_numpy(), label_3_arr=test_df["label_3"].to_numpy())
            single_test_scores[rn] = {
                "macro_f1": round(tm["macro_f1"], 4),
                "weighted_f1": round(tm["weighted_f1"], 4),
                "accuracy": round(tm["accuracy"], 4),
                "mcc": round(tm["mcc"], 4),
                "ece_cal": round(tm["ece"], 4),
            }

    # Optimize weights STRICTLY on Validation + 5-fold Out-of-Fold (OOF) nested CV on Validation
    w_f1_raw, _ = optimize_ensemble_weights_on_val(val_probs_raw_list, val_y)
    w_f1_cal, _ = optimize_ensemble_weights_on_val(val_probs_cal_list, val_y)
    w_nll_cal = optimize_nll_weights_on_val(val_probs_cal_list, val_y)

    # 5-fold OOF nested cross-validated ensemble weights on Validation (prevents even val-split weight overfitting)
    from sklearn.model_selection import StratifiedKFold
    skf_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_val_probs = np.zeros_like(val_probs_cal_list[0], dtype=np.float64)
    oof_fold_weights = []
    for tr_i, va_i in skf_oof.split(np.zeros(len(val_y)), val_y):
        wf = optimize_nll_weights_on_val([p[tr_i] for p in val_probs_cal_list], val_y[tr_i])
        oof_fold_weights.append(wf)
        oof_val_probs[va_i] = weighted_probability_blend([p[va_i] for p in val_probs_cal_list], wf)
    w_oof_mean = np.mean(oof_fold_weights, axis=0)
    w_oof_mean = w_oof_mean / w_oof_mean.sum()

    methods_val = {
        "hard_voting": (hard_voting_probs(val_probs_cal_list), np.ones(len(run_names)) / len(run_names)),
        "soft_voting_uncalibrated": (weighted_probability_blend(val_probs_raw_list, np.ones(len(run_names))), np.ones(len(run_names)) / len(run_names)),
        "probability_averaging_calibrated": (weighted_probability_blend(val_probs_cal_list, np.ones(len(run_names))), np.ones(len(run_names)) / len(run_names)),
        "weighted_soft_f1_uncalibrated": (weighted_probability_blend(val_probs_raw_list, w_f1_raw), w_f1_raw),
        "weighted_soft_f1_calibrated": (weighted_probability_blend(val_probs_cal_list, w_f1_cal), w_f1_cal),
        "weighted_soft_nll_calibrated": (weighted_probability_blend(val_probs_cal_list, w_nll_cal), w_nll_cal),
        "oof_cv_weighted_calibrated": (oof_val_probs, w_oof_mean),
    }

    methods_test = {}
    if eval_test and len(test_logits_list) == len(run_names):
        methods_test = {
            "hard_voting": hard_voting_probs(test_probs_cal_list),
            "soft_voting_uncalibrated": weighted_probability_blend(test_probs_raw_list, np.ones(len(run_names))),
            "probability_averaging_calibrated": weighted_probability_blend(test_probs_cal_list, np.ones(len(run_names))),
            "weighted_soft_f1_uncalibrated": weighted_probability_blend(test_probs_raw_list, w_f1_raw),
            "weighted_soft_f1_calibrated": weighted_probability_blend(test_probs_cal_list, w_f1_cal),
            "weighted_soft_nll_calibrated": weighted_probability_blend(test_probs_cal_list, w_nll_cal),
            "oof_cv_weighted_calibrated": weighted_probability_blend(test_probs_cal_list, w_oof_mean),
        }

    results: dict[str, Any] = {
        "member_runs": run_names,
        "member_temperatures": {rn: round(float(t), 4) for rn, t in zip(run_names, temperatures)},
        "single_val_scores": single_val_scores,
        "single_test_scores": single_test_scores,
        "ensemble_methods": {},
    }

    best_val_method = None
    best_val_mf1 = -1.0

    for mname, (vp, weights) in methods_val.items():
        vm = compute_all_metrics(val_y, vp, label_2_arr=val_df["label_2"].to_numpy(), label_3_arr=val_df["label_3"].to_numpy())
        entry: dict[str, Any] = {
            "weights": {rn: round(float(w), 4) for rn, w in zip(run_names, weights)},
            "val_metrics": {k: v for k, v in vm.items() if k not in ("confusion_matrix", "per_class")},
        }
        if vm["macro_f1"] > best_val_mf1:
            best_val_mf1 = vm["macro_f1"]
            best_val_method = mname
        if mname in methods_test:
            tp = methods_test[mname]
            tm = compute_all_metrics(test_y, tp, label_2_arr=test_df["label_2"].to_numpy(), label_3_arr=test_df["label_3"].to_numpy())
            entry["test_metrics"] = tm
        results["ensemble_methods"][mname] = entry

    results["selected_ensemble_method_by_val"] = best_val_method
    results["selected_ensemble_val_macro_f1"] = round(float(best_val_mf1), 4)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ensemble_evaluation.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if best_val_method in methods_test:
            np.save(out_dir / "best_ensemble_test_probs.npy", methods_test[best_val_method].astype(np.float32))
            np.save(out_dir / "best_ensemble_val_probs.npy", methods_val[best_val_method][0].astype(np.float32))

    return results
