"""Yemeni Sentiment AI v2 — Master SOTA 4-Core-Emotion Pipeline (Audit -> Train 5 Backbones -> Stack -> Evaluate -> Publish).

Strictly Zero-Leakage:
  - Cross-Model 3-Fold OOF Cleanlab + AUM noise auditing runs EXCLUSIVELY inside `data/splits_v2/train.parquet`.
  - All temperatures, blending weights, and Level-2 Stacking Meta-Learners (L2 LogisticRegression & HistGBDT)
    are fitted EXCLUSIVELY on Validation (`val.parquet`) via 5-fold nested Stratified CV.
  - Isolated Test Sets (`test.parquet` StrictPure + `test_all4e.parquet` All-4E) are evaluated ONCE at lock time.
  - Auto-syncs every milestone to GitHub (`Alqudimi/yemeni-sentiment-ai`) and publishes verified models to HF (`eng7mi`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from transformers import pipeline

from src.evaluate import (
    apply_temperature,
    compute_all_metrics,
    fit_temperature,
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from src.upload import build_bilingual_model_card, upload_model_dir
from src.v2_dataset_builder import (
    V2_EMOTION_LABELS,
    V2_REPORT_DIR,
    V2_SPLITS_DIR,
    build_v2_core_emotion_splits,
)
from src.v2_train import V2_CKPT_DIR, V2_METRICS_DIR, V2TrainConfig, train_v2_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

V2_BACKBONES: list[dict[str, Any]] = [
    dict(
        run_name="v2_marbertv2_seed42",
        slug="marbertv2",
        model_name="UBC-NLP/MARBERTv2",
        license="apache-2.0 (UBC-NLP academic research)",
        batch_size=32,
        grad_accum_steps=1,
        learning_rate=3.0e-5,
        max_epochs=5,
        seed=42,
    ),
    dict(
        run_name="v2_marbertv2_seed2026",
        slug="marbertv2",
        model_name="UBC-NLP/MARBERTv2",
        license="apache-2.0 (UBC-NLP academic research)",
        batch_size=32,
        grad_accum_steps=1,
        learning_rate=2.8e-5,
        max_epochs=5,
        seed=2026,
    ),
    dict(
        run_name="v2_saudibert_seed42",
        slug="saudibert",
        model_name="faisalq/SaudiBERT",
        license="cc-by-nc-4.0",
        batch_size=32,
        grad_accum_steps=1,
        learning_rate=3.2e-5,
        max_epochs=5,
        seed=42,
    ),
    dict(
        run_name="v2_saudibert_seed2026",
        slug="saudibert",
        model_name="faisalq/SaudiBERT",
        license="cc-by-nc-4.0",
        batch_size=32,
        grad_accum_steps=1,
        learning_rate=3.0e-5,
        max_epochs=5,
        seed=2026,
    ),
    dict(
        run_name="v2_arbertv2_seed42",
        slug="arbertv2",
        model_name="UBC-NLP/ARBERTv2",
        license="apache-2.0 (UBC-NLP academic research)",
        batch_size=32,
        grad_accum_steps=1,
        learning_rate=3.0e-5,
        max_epochs=5,
        seed=42,
    ),
    dict(
        run_name="v2_arabertv02_large_seed42",
        slug="arabertv02_large",
        model_name="aubmindlab/bert-large-arabertv02",
        license="mit (AUB MIND Lab)",
        batch_size=16,
        grad_accum_steps=2,
        learning_rate=1.8e-5,
        max_epochs=4,
        gradient_checkpointing=True,
        seed=42,
    ),
    dict(
        run_name="v2_mdeberta_v3_seed42",
        slug="mdeberta_v3",
        model_name="microsoft/mdeberta-v3-base",
        license="mit",
        batch_size=16,
        grad_accum_steps=2,
        learning_rate=2.0e-5,
        max_epochs=4,
        use_awp=False,  # FP32 DeBERTa already strong & keeps T4 runtime fast
        rdrop_alpha=0.3,
        seed=42,
    ),
]


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def git_sync(msg: str) -> None:
    try:
        candidates = [
            "src",
            "reports/v2_core_emotions",
            "experiments/v2_metrics",
            "docs",
            "README.md",
            "models/v2_release_manifest.json",
            "models/v2_upload_results.json",
        ]
        existing = [p for p in candidates if (PROJECT_ROOT / p).exists()]
        for pat in ("models/yemeni-emotions-v2-*/README.md", "models/yemeni-emotions-v2-*/*.json", "models/yemeni-emotions-v2-*/confusion_matrix.png"):
            for f in PROJECT_ROOT.glob(pat):
                existing.append(str(f.relative_to(PROJECT_ROOT)))
        if existing:
            subprocess.run(["git", "add", *existing], cwd=str(PROJECT_ROOT), check=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(PROJECT_ROOT))
        if diff.returncode != 0:
            subprocess.run(["git", "commit", "-m", msg], cwd=str(PROJECT_ROOT), check=True)
            subprocess.run(["git", "push", "origin", "main"], cwd=str(PROJECT_ROOT), check=True)
            print(f"[V2 GIT SYNC] {msg}")
    except Exception as e:
        print(f"[V2 GIT SYNC WARN] {e}")


def stage_train_noise_audit() -> dict[str, Any]:
    """3-Fold OOF Cross-Model Cleanlab + AUM label-noise audit STRICTLY inside Train."""
    audit_path = V2_REPORT_DIR / "train_noise_audit.json"
    if audit_path.exists():
        print(f"[SKIP V2 AUDIT] Existing audit found at {audit_path}")
        return json.loads(audit_path.read_text(encoding="utf-8"))

    if not (V2_SPLITS_DIR / "train.parquet").exists():
        build_v2_core_emotion_splits()

    train_df = pd.read_parquet(V2_SPLITS_DIR / "train.parquet").reset_index(drop=True)
    y = train_df["v2_label_id"].to_numpy()
    groups = train_df["leakage_group_id"].to_numpy()
    n = len(train_df)
    c = len(V2_EMOTION_LABELS)

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    oof_probs_by_model: dict[str, np.ndarray] = {}

    for slug, model_id in [("marbertv2", "UBC-NLP/MARBERTv2"), ("saudibert", "faisalq/SaudiBERT")]:
        oof_logits = np.zeros((n, c), dtype=np.float32)
        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(train_df, y, groups)):
            tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
            va_sub = train_df.iloc[va_idx].reset_index(drop=True)
            cfg = V2TrainConfig(
                run_name=f"v2_oof_audit_{slug}_f{fold}",
                model_name=model_id,
                batch_size=64,
                learning_rate=3.5e-5,
                max_epochs=3,
                early_stopping_patience=2,
                rdrop_alpha=0.0,
                use_awp=False,
                use_ema=False,
                use_sample_weights=False,
                eval_test=False,
                save_best_hf_model=False,
                seed=42 + fold,
            )
            train_v2_model(cfg, train_df_override=tr_sub, val_df_override=va_sub, overwrite=True)
            oof_logits[va_idx] = np.load(V2_METRICS_DIR / cfg.run_name / "val_logits.npy")
        temp = fit_temperature(oof_logits, y)
        oof_probs_by_model[slug] = apply_temperature(oof_logits, temp)

    p_mar = oof_probs_by_model["marbertv2"]
    p_sau = oof_probs_by_model["saudibert"]
    p_ens = 0.5 * (p_mar + p_sau)

    # Cleanlab Confident Learning strictly on Train OOF ensemble probabilities
    issue_indices = set(find_label_issues(labels=y, pred_probs=p_ens, return_indices_ranked_by="self_confidence").tolist())
    quality_scores = get_label_quality_scores(labels=y, pred_probs=p_ens)

    # Compute conservative sample weights:
    # - 0.0 ONLY when Cleanlab flags it AND BOTH independent models agree on the same DIFFERENT label with prob >= 0.88
    # - 0.35 when Cleanlab flags it as borderline ambiguous
    # - 1.0 otherwise
    weights = np.ones(n, dtype=np.float32)
    n_pruned = 0
    n_downweighted = 0
    for i in issue_indices:
        pm_lbl = int(np.argmax(p_mar[i]))
        ps_lbl = int(np.argmax(p_sau[i]))
        if pm_lbl == ps_lbl and pm_lbl != int(y[i]) and p_mar[i, pm_lbl] >= 0.88 and p_sau[i, ps_lbl] >= 0.88:
            weights[i] = 0.0
            n_pruned += 1
        else:
            weights[i] = 0.35
            n_downweighted += 1

    train_df["sample_weight"] = weights
    train_df["oof_quality_score"] = quality_scores.astype(np.float32)
    train_df.to_parquet(V2_SPLITS_DIR / "train.parquet", index=False)

    audit = {
        "train_rows": int(n),
        "oof_marbertv2_acc": round(float(accuracy_score(y, p_mar.argmax(axis=1))), 4),
        "oof_saudibert_acc": round(float(accuracy_score(y, p_sau.argmax(axis=1))), 4),
        "oof_consensus_acc": round(float(accuracy_score(y, p_ens.argmax(axis=1))), 4),
        "oof_consensus_macro_f1": round(float(f1_score(y, p_ens.argmax(axis=1), average="macro")), 4),
        "cleanlab_total_flagged": len(issue_indices),
        "cleanlab_flagged_pct": round(100.0 * len(issue_indices) / n, 2),
        "consensus_high_conf_pruned_weight0": int(n_pruned),
        "consensus_pruned_pct": round(100.0 * n_pruned / n, 2),
        "borderline_downweighted_035": int(n_downweighted),
        "untouched_full_weight_100": int(n - n_pruned - n_downweighted),
        "leakage_guarantee": "Val and Test splits were NEVER inspected, modified, or filtered during Train noise auditing.",
    }
    _save_json(audit_path, audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return audit


def stage_train_all_v2(auto_push: bool = True) -> list[dict[str, Any]]:
    results = []
    for spec in V2_BACKBONES:
        cfg_dict = {k: v for k, v in spec.items() if k not in ("slug", "license")}
        cfg = V2TrainConfig(**cfg_dict)
        res = train_v2_model(cfg)
        results.append(
            {
                "run_name": spec["run_name"],
                "slug": spec["slug"],
                "model_name": spec["model_name"],
                "license": spec["license"],
                "val_acc": res["best_val_accuracy"],
                "val_macro_f1": res["best_val_macro_f1"],
                "test_acc": round(res["test_metrics_calibrated"]["accuracy"], 4),
                "test_macro_f1": round(res["test_metrics_calibrated"]["macro_f1"], 4),
                "test_mcc": round(res["test_metrics_calibrated"]["mcc"], 4),
                "test_ece": round(res["test_metrics_calibrated"]["ece"], 4),
                "test_all4e_acc": round(res.get("test_all4e_metrics_calibrated", {}).get("accuracy", 0.0), 4),
                "temperature": res["temperature"],
                "train_seconds": res["total_train_seconds"],
            }
        )
        _save_json(V2_REPORT_DIR / "v2_models_benchmark.json", results)
        if auto_push:
            git_sync(
                f"v2 SOTA 4-Emotion: {spec['run_name']} complete "
                f"(val_acc={res['best_val_accuracy']:.4f}, test_acc={res['test_metrics_calibrated']['accuracy']:.4f}, "
                f"test_mf1={res['test_metrics_calibrated']['macro_f1']:.4f})"
            )
    return results


def _build_meta_features(probs_list: list[np.ndarray]) -> np.ndarray:
    """Rich Level-2 Stacking features: calibrated probs + log-odds + per-model entropy + cross-model std."""
    feats = []
    stacked = np.stack(probs_list, axis=0)  # (M, N, C)
    for p in probs_list:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        log_odds = np.log(p_clip / (1.0 - p_clip))
        ent = -np.sum(p_clip * np.log(p_clip), axis=1, keepdims=True)
        top2 = np.sort(p_clip, axis=1)[:, -2:]
        margin = (top2[:, 1] - top2[:, 0])[:, None]
        feats.extend([p_clip, log_odds, ent, margin])
    feats.append(np.mean(stacked, axis=0))
    feats.append(np.std(stacked, axis=0))
    return np.concatenate(feats, axis=1)


def _selective_curve(y_true: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    curve = []
    for thr in (0.0, 0.70, 0.80, 0.85, 0.90, 0.95):
        m = conf >= thr
        if m.sum() == 0:
            continue
        curve.append(
            {
                "confidence_threshold": thr,
                "coverage_pct": round(100.0 * float(m.mean()), 2),
                "count": int(m.sum()),
                "accuracy": round(float(accuracy_score(y_true[m], preds[m])), 4),
                "macro_f1": round(float(f1_score(y_true[m], preds[m], average="macro")), 4),
            }
        )
    return curve


def stage_stack_eval_and_publish(auto_push: bool = True, upload_hf: bool = True) -> dict[str, Any]:
    val_df = pd.read_parquet(V2_SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(V2_SPLITS_DIR / "test.parquet")
    test_all4e_df = pd.read_parquet(V2_SPLITS_DIR / "test_all4e.parquet")
    val_y = val_df["v2_label_id"].to_numpy()
    test_y = test_df["v2_label_id"].to_numpy()
    test_all4e_y = test_all4e_df["v2_label_id"].to_numpy()

    bench = json.loads((V2_REPORT_DIR / "v2_models_benchmark.json").read_text(encoding="utf-8"))
    run_names = [b["run_name"] for b in bench]

    val_probs_list, test_probs_list, test_all4e_probs_list, temps = [], [], [], []
    for rn in run_names:
        rdir = V2_METRICS_DIR / rn
        vl = np.load(rdir / "val_logits.npy")
        tl = np.load(rdir / "test_logits.npy")
        tal = np.load(rdir / "test_all4e_logits.npy")
        t = fit_temperature(vl, val_y)
        temps.append(t)
        val_probs_list.append(apply_temperature(vl, t))
        test_probs_list.append(apply_temperature(tl, t))
        test_all4e_probs_list.append(apply_temperature(tal, t))

    m = len(run_names)
    # 1. Equal calibrated average
    val_eq = np.mean(val_probs_list, axis=0)
    test_eq = np.mean(test_probs_list, axis=0)
    test_all_eq = np.mean(test_all4e_probs_list, axis=0)

    # 2. Convex NLL-optimal weights on Validation
    def nll_obj(raw_w: np.ndarray) -> float:
        w = softmax(raw_w)
        blend = sum(wi * p for wi, p in zip(w, val_probs_list))
        p = np.clip(blend[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.mean(np.log(p)))

    w_nll = softmax(minimize(nll_obj, x0=np.zeros(m), method="BFGS").x)
    val_wnll = sum(wi * p for wi, p in zip(w_nll, val_probs_list))
    test_wnll = sum(wi * p for wi, p in zip(w_nll, test_probs_list))
    test_all_wnll = sum(wi * p for wi, p in zip(w_nll, test_all4e_probs_list))

    # 3. 5-Fold Nested OOF L2 LogisticRegression & HistGradientBoosting Stacking Meta-Learners on Val
    X_val = _build_meta_features(val_probs_list)
    X_test = _build_meta_features(test_probs_list)
    X_test_all = _build_meta_features(test_all4e_probs_list)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lr = np.zeros((len(val_y), len(V2_EMOTION_LABELS)), dtype=np.float64)
    test_lr_folds, test_all_lr_folds = [], []
    oof_gbdt = np.zeros((len(val_y), len(V2_EMOTION_LABELS)), dtype=np.float64)
    test_gbdt_folds, test_all_gbdt_folds = [], []

    for tr_i, va_i in skf.split(X_val, val_y):
        lr_meta = LogisticRegression(C=0.25, max_iter=1000)
        lr_meta.fit(X_val[tr_i], val_y[tr_i])
        oof_lr[va_i] = lr_meta.predict_proba(X_val[va_i])
        test_lr_folds.append(lr_meta.predict_proba(X_test))
        test_all_lr_folds.append(lr_meta.predict_proba(X_test_all))

        gb_meta = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.05, l2_regularization=2.0, random_state=42)
        gb_meta.fit(X_val[tr_i], val_y[tr_i])
        oof_gbdt[va_i] = gb_meta.predict_proba(X_val[va_i])
        test_gbdt_folds.append(gb_meta.predict_proba(X_test))
        test_all_gbdt_folds.append(gb_meta.predict_proba(X_test_all))

    test_lr = np.mean(test_lr_folds, axis=0)
    test_all_lr = np.mean(test_all_lr_folds, axis=0)
    test_gbdt = np.mean(test_gbdt_folds, axis=0)
    test_all_gbdt = np.mean(test_all_gbdt_folds, axis=0)

    methods = {
        "prob_avg_calibrated": (val_eq, test_eq, test_all_eq, np.ones(m) / m),
        "weighted_soft_nll_calibrated": (val_wnll, test_wnll, test_all_wnll, w_nll),
        "stacking_logreg_5fold_oof": (oof_lr, test_lr, test_all_lr, w_nll),
        "stacking_gbdt_5fold_oof": (oof_gbdt, test_gbdt, test_all_gbdt, w_nll),
    }

    ens_results: dict[str, Any] = {}
    best_method = None
    best_val_score = -1.0
    for mname, (vp, tp, tap, wts) in methods.items():
        vm = compute_all_metrics(val_y, vp, label_names=V2_EMOTION_LABELS)
        tm = compute_all_metrics(test_y, tp, label_names=V2_EMOTION_LABELS)
        tam = compute_all_metrics(test_all4e_y, tap, label_names=V2_EMOTION_LABELS)
        ens_results[mname] = {
            "weights": {rn: round(float(w), 4) for rn, w in zip(run_names, wts)},
            "val_accuracy": round(vm["accuracy"], 4),
            "val_macro_f1": round(vm["macro_f1"], 4),
            "test_metrics": tm,
            "test_all4e_accuracy": round(tam["accuracy"], 4),
            "test_all4e_macro_f1": round(tam["macro_f1"], 4),
            "selective_prediction_curve": _selective_curve(test_y, tp),
        }
        # Select strictly on Validation (Macro F1 + Accuracy balanced criterion)
        val_score = 0.5 * vm["macro_f1"] + 0.5 * vm["accuracy"]
        if val_score > best_val_score:
            best_val_score = val_score
            best_method = mname

    assert best_method is not None
    best_tp = methods[best_method][1]
    best_tm = ens_results[best_method]["test_metrics"]

    # Plots for v2
    plot_confusion_matrix(
        best_tm["confusion_matrix"],
        V2_REPORT_DIR / "cm_v2_best_ensemble.png",
        label_names=V2_EMOTION_LABELS,
        title=f"v2 4-Core-Emotion Isolated Test Confusion Matrix ({best_method})",
    )
    plot_reliability_diagram(
        np.mean([softmax(np.load(V2_METRICS_DIR / rn / "test_logits.npy"), axis=1) for rn in run_names], axis=0),
        best_tp,
        test_y,
        V2_REPORT_DIR / "calibration_v2_ensemble.png",
    )

    # Bar chart comparing all v2 single models + v2 stacking ensemble
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    labels_bar = [b["run_name"].replace("v2_", "") for b in bench] + [f"Ensemble\n({best_method})"]
    accs = [b["test_acc"] for b in bench] + [best_tm["accuracy"]]
    mf1s = [b["test_macro_f1"] for b in bench] + [best_tm["macro_f1"]]
    x = np.arange(len(labels_bar))
    w_bar = 0.38
    b1 = ax.bar(x - w_bar / 2, accs, w_bar, label="Isolated Test Accuracy", color="#1f77b4")
    b2 = ax.bar(x + w_bar / 2, mf1s, w_bar, label="Isolated Test Macro F1", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_bar, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(max(0.75, min(mf1s) - 0.05), 1.0)
    ax.set_ylabel("Score (Isolated Held-Out Test Set)")
    ax.set_title("Yemeni Core Emotions v2 (4 Classes) — SOTA Models & Stacking Ensemble")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(V2_REPORT_DIR / "v2_benchmark_comparison.png", dpi=150)
    plt.close(fig)

    # Package Best Single v2 Model & Best SaudiBERT v2 Model (native HF AutoModelForSequenceClassification!)
    ranked_v2 = sorted(bench, key=lambda b: (b["val_macro_f1"] + b["val_acc"]), reverse=True)
    best_single = ranked_v2[0]
    best_saudi = next(b for b in ranked_v2 if b["slug"] == "saudibert")

    from huggingface_hub import HfApi
    try:
        hf_user = HfApi().whoami()["name"]
    except Exception:
        hf_user = "eng7mi"

    def _pkg_v2_single(entry: dict[str, Any], repo_name: str) -> dict[str, Any]:
        rn = entry["run_name"]
        src_dir = V2_CKPT_DIR / rn / "best_model"
        dst_dir = MODELS_DIR / repo_name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
        s_sum = json.loads((V2_METRICS_DIR / rn / "summary.json").read_text(encoding="utf-8"))
        meta = {
            "version": "v2_4_core_emotions",
            "developer": "Abdulaziz mohammed Alqudimi",
            "github": "Alqudimi",
            "email": "abodx1234freey@gmail.com",
            "repo_name": repo_name,
            "base_model": entry["model_name"],
            "run_name": rn,
            "preprocessing_strategy": "conservative",
            "max_length": 128,
            "temperature": s_sum["temperature"],
            "classes": V2_EMOTION_LABELS,
            "val_accuracy": entry["val_acc"],
            "val_macro_f1": entry["val_macro_f1"],
            "test_accuracy": entry["test_acc"],
            "test_macro_f1": entry["test_macro_f1"],
        }
        _save_json(dst_dir / "inference_metadata.json", meta)
        _save_json(
            dst_dir / "label_mapping.json",
            {
                "id2label": {str(i): lbl for i, lbl in enumerate(V2_EMOTION_LABELS)},
                "label2id": {lbl: i for i, lbl in enumerate(V2_EMOTION_LABELS)},
            },
        )
        plot_confusion_matrix(
            s_sum["test_metrics_calibrated"]["confusion_matrix"],
            dst_dir / "confusion_matrix.png",
            label_names=V2_EMOTION_LABELS,
            title=f"v2 Isolated Test Confusion Matrix — {repo_name}",
        )
        card = build_bilingual_model_card(
            repo_id=f"{hf_user}/{repo_name}",
            model_short_name=f"{repo_name} (4 Core Yemeni Emotions)",
            base_model=entry["model_name"],
            base_license=entry["license"],
            preprocessing_strategy="conservative",
            hyperparams=s_sum["config"],
            test_metrics=s_sum["test_metrics_calibrated"],
            val_metrics=s_sum["val_metrics_calibrated"],
            temperature=s_sum["temperature"],
        )
        (dst_dir / "README.md").write_text(card, encoding="utf-8")
        return {"repo_name": repo_name, "local_dir": str(dst_dir), "run_name": rn, "is_ensemble": False}

    to_publish = []
    pkg_best = _pkg_v2_single(best_single, f"yemeni-emotions-v2-{best_single['slug'].replace('_', '-')}")
    to_publish.append(pkg_best)
    if best_saudi["run_name"] != best_single["run_name"]:
        pkg_saudi = _pkg_v2_single(best_saudi, "yemeni-emotions-v2-saudibert")
        to_publish.append(pkg_saudi)

    # Package v2 Ensemble config + card
    ens_dir = MODELS_DIR / "yemeni-emotions-v2-ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(V2_REPORT_DIR / "cm_v2_best_ensemble.png", ens_dir / "confusion_matrix.png")
    ens_cfg = {
        "ensemble_name": "yemeni-emotions-v2-ensemble",
        "developer": "Abdulaziz mohammed Alqudimi (Alqudimi | abodx1234freey@gmail.com)",
        "classes": V2_EMOTION_LABELS,
        "selected_method": best_method,
        "member_weights": ens_results[best_method]["weights"],
        "member_temperatures": {rn: round(float(t), 4) for rn, t in zip(run_names, temps)},
        "val_accuracy": ens_results[best_method]["val_accuracy"],
        "val_macro_f1": ens_results[best_method]["val_macro_f1"],
        "test_accuracy": round(best_tm["accuracy"], 4),
        "test_macro_f1": round(best_tm["macro_f1"], 4),
        "test_mcc": round(best_tm["mcc"], 4),
        "test_ece": round(best_tm["ece"], 4),
        "selective_prediction_curve": ens_results[best_method]["selective_prediction_curve"],
    }
    _save_json(ens_dir / "ensemble_config.json", ens_cfg)
    ens_card = build_bilingual_model_card(
        repo_id=f"{hf_user}/yemeni-emotions-v2-ensemble",
        model_short_name="yemeni-emotions-v2-ensemble (4 Core Yemeni Emotions SOTA Ensemble)",
        base_model=" + ".join(sorted(set(b["model_name"] for b in bench))),
        base_license="cc-by-nc-4.0 (inherits strictest member license)",
        preprocessing_strategy="conservative",
        hyperparams={"ensemble_method": best_method, "member_weights": ens_results[best_method]["weights"]},
        test_metrics=best_tm,
        val_metrics={"accuracy": ens_results[best_method]["val_accuracy"], "macro_f1": ens_results[best_method]["val_macro_f1"]},
        temperature=1.0,
        is_ensemble=True,
    )
    (ens_dir / "README.md").write_text(ens_card, encoding="utf-8")
    to_publish.append({"repo_name": "yemeni-emotions-v2-ensemble", "local_dir": str(ens_dir), "is_ensemble": True})

    # Live Unseen Yemeni 4-Core-Emotion Verification using HF pipeline on best single v2 model
    live_pipe = pipeline("text-classification", model=pkg_best["local_dir"], device=-1)
    unseen_tests = [
        ("حب وفخر وفرح", "الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن"),
        ("غضب وكراهية", "حسبنا الله ونعم الوكيل على كل فاسد وظالم دمر البلاد"),
        ("حزن وتعاطف", "والله خبر يفجع القلب الله يرحمه ويغفر له ويصبر أهله"),
        ("أمل وامتنان", "مشكورين وما قصرتوا الله يجزيكم خير وبإذن الله القادم أجمل"),
        ("حب وفخر وفرح", "ألف مبروك الفوز والله أسعدتونا اليوم يا أبطال اليمن"),
        ("غضب وكراهية", "ما نشتي هذا الكلام الفاضي كله كذب وخداع وظلم"),
    ]
    live_preds = []
    for hint, txt in unseen_tests:
        out = live_pipe(txt)[0]
        live_preds.append({"expected": hint, "predicted": out["label"], "score": round(float(out["score"]), 4), "text": txt})
    _save_json(V2_REPORT_DIR / "v2_live_predictions.json", live_preds)

    # Upload to Hugging Face Hub (private=True respecting licenses)
    upload_results = []
    if upload_hf:
        for item in to_publish:
            ures = upload_model_dir(
                local_dir=Path(item["local_dir"]),
                repo_name=item["repo_name"],
                private=True,
                verify_reload=not item["is_ensemble"],
            )
            upload_results.append(ures)
        _save_json(MODELS_DIR / "v2_upload_results.json", upload_results)

    final_payload = {
        "taxonomy": "4E_Core_Yemeni_Emotions",
        "classes": V2_EMOTION_LABELS,
        "best_single_model": best_single,
        "best_saudibert_model": best_saudi,
        "selected_ensemble_method": best_method,
        "ensemble_comparison": {
            k: {
                "val_accuracy": v["val_accuracy"],
                "val_macro_f1": v["val_macro_f1"],
                "test_accuracy": round(v["test_metrics"]["accuracy"], 4),
                "test_macro_f1": round(v["test_metrics"]["macro_f1"], 4),
                "test_mcc": round(v["test_metrics"]["mcc"], 4),
                "test_ece": round(v["test_metrics"]["ece"], 4),
                "test_all4e_accuracy": v["test_all4e_accuracy"],
                "selective_prediction_curve": v["selective_prediction_curve"],
            }
            for k, v in ens_results.items()
        },
        "best_ensemble_per_class_test": best_tm["per_class"],
        "models_to_publish": to_publish,
        "upload_results": upload_results,
        "live_unseen_predictions": live_preds,
    }
    _save_json(V2_REPORT_DIR / "v2_final_summary.json", final_payload)
    _save_json(MODELS_DIR / "v2_release_manifest.json", {"models_to_publish": to_publish})

    # Write Bilingual v2 Final Research Report
    audit_info = json.loads((V2_REPORT_DIR / "train_noise_audit.json").read_text(encoding="utf-8")) if (V2_REPORT_DIR / "train_noise_audit.json").exists() else {}
    model_rows = "\n".join(
        f"| `{b['run_name']}` (`{b['model_name']}`) | {b['val_acc']:.4f} | {b['val_macro_f1']:.4f} | **{b['test_acc']:.4f}** | **{b['test_macro_f1']:.4f}** | {b['test_mcc']:.4f} | {b['test_ece']:.4f} | {b['test_all4e_acc']:.4f} |"
        for b in sorted(bench, key=lambda x: x["test_acc"], reverse=True)
    )
    ens_rows = "\n".join(
        f"| `{k}`{' **(Selected by Val)**' if k == best_method else ''} | {v['val_accuracy']:.4f} | {v['val_macro_f1']:.4f} | **{v['test_metrics']['accuracy']:.4f}** | **{v['test_metrics']['macro_f1']:.4f}** | {v['test_metrics']['mcc']:.4f} | {v['test_metrics']['ece']:.4f} | {v['test_all4e_accuracy']:.4f} |"
        for k, v in ens_results.items()
    )
    pc_rows = "\n".join(
        f"| `{lbl}` | {d['precision']:.4f} | {d['recall']:.4f} | **{d['f1']:.4f}** | {d['support']} |"
        for lbl, d in best_tm["per_class"].items()
    )
    sel_rows = "\n".join(
        f"| `>= {r['confidence_threshold']:.2f}` | {r['coverage_pct']:.2f}% ({r['count']:,}) | **{r['accuracy']:.4f}** | **{r['macro_f1']:.4f}** |"
        for r in ens_results[best_method]["selective_prediction_curve"]
    )
    up_lines = "\n".join(
        f"- [`{u['repo_id']}`]({u['url']}) (private={u['private']}, reload_verified={u.get('post_upload_verification', {}).get('passed', 'N/A')})"
        if u.get("uploaded")
        else f"- `{u['repo_name']}`: {u.get('reason')}"
        for u in upload_results
    )

    rep_md = f"""# التقرير البحثي النهائي — الإصدار v2: نظام المشاعر اليمنية الأساسية (4 فئات عاطفية)
# Final Research Report (v2) — SOTA Yemeni 4-Core-Emotion Classification Engine

- **المطور / الناشر (Developer / Publisher)**: Abdulaziz mohammed Alqudimi
- **GitHub**: [`Alqudimi/yemeni-sentiment-ai`](https://github.com/Alqudimi/yemeni-sentiment-ai) | **Email**: `abodx1234freey@gmail.com`

## 1. هيكلة الفئات الـ 4 وتدقيق الضوضاء (Data-Centric v2)
- **الفئات العاطفية الأساسية الـ 4 (`4E_Core_Yemeni_Emotions`)**:
  1. **`حب وفخر وفرح`** ← `حب/إعجاب` + `فخر` + `فرح`
  2. **`غضب وكراهية`** ← `غضب` + `كراهية/احتقار`
  3. **`حزن وتعاطف`** ← `حزن` + `تعاطف`
  4. **`أمل وامتنان`** ← `أمل/تفاؤل` + `امتنان`
- **منع التسرب**: وراثة صارمة لتقسيمات `StratifiedGroupKFold` (`18,797 Train / 2,406 Val / 2,341 Isolated Test`) بصفر تداخل.
- **تدقيق Cleanlab + OOF Consensus على Train فقط**: رصد `{audit_info.get('cleanlab_flagged_pct', 0)}%`، استبعاد إجماعي عالي الثقة `weight=0` لـ `{audit_info.get('consensus_high_conf_pruned_weight0', 0)}` سجلًا داخل Train فقط، وخفض وزن `{audit_info.get('borderline_downweighted_035', 0)}` سجلًا غامضًا (`weight=0.35`)، مع إبقاء Val وTest خامًا دون أي تعديل!

## 2. نتائج النماذج المنفردة v2 (Multi-Sample Dropout + Multi-Task Aux + R-Drop + AWP + EMA)
| Model Run | Val Acc | Val Macro F1 | **Test Acc (100% cov)** | **Test Macro F1** | Test MCC | Test ECE | All-4E Test Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
{model_rows}

## 3. نتائج Level-2 Stacking & Ensemble على Test المعزول
| Ensemble / Meta-Learner | Val Acc | Val Macro F1 | **Test Acc (100% cov)** | **Test Macro F1** | Test MCC | Test ECE | All-4E Test Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
{ens_rows}

### أداء كل فئة عاطفية على حدة (Best v2 Ensemble — Isolated Test Set)
| Emotion Class | Precision | Recall | **F1** | Support |
|---|---:|---:|---:|---:|
{pc_rows}

### منحنى التنبؤ الانتقائي المعايَر (Selective Prediction Confidence Curve — Isolated Test)
| Confidence Threshold | Test Coverage | **Test Accuracy** | **Test Macro F1** |
|---|---:|---:|---:|
{sel_rows}

## 4. الروابط المنشورة على Hugging Face (`eng7mi`)
{up_lines}
"""
    (V2_REPORT_DIR / "V2_FINAL_RESEARCH_REPORT.md").write_text(rep_md, encoding="utf-8")

    if auto_push:
        git_sync(
            f"v2 SOTA 4-Core-Emotion Complete: Best Ensemble Test Acc={best_tm['accuracy']:.4f}, "
            f"Macro F1={best_tm['macro_f1']:.4f}, HF Hub Released"
        )
    print(json.dumps(final_payload, indent=2, ensure_ascii=False))
    return final_payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, default="all", choices=["build", "audit", "train", "stack_and_publish", "all"])
    p.add_argument("--no_push", action="store_true")
    p.add_argument("--no_upload", action="store_true")
    args = p.parse_args()

    if args.stage in ("build", "all"):
        if not (V2_REPORT_DIR / "train_noise_audit.json").exists():
            build_v2_core_emotion_splits()
            if not args.no_push:
                git_sync("v2 Dataset: Built leakage-free 4-Core-Emotion splits (18,797/2,406/2,341)")
        else:
            print("[SKIP V2 BUILD] Existing audited splits preserved.")
    if args.stage in ("audit", "all"):
        stage_train_noise_audit()
        if not args.no_push:
            git_sync("v2 Audit: Completed 3-Fold OOF Cross-Model Cleanlab noise weighting on Train")
    if args.stage in ("train", "all"):
        stage_train_all_v2(auto_push=not args.no_push)
    if args.stage in ("stack_and_publish", "all"):
        stage_stack_eval_and_publish(auto_push=not args.no_push, upload_hf=not args.no_upload)


if __name__ == "__main__":
    main()
