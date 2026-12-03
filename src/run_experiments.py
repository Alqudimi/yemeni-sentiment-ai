"""Master Scientific Experiment Suite for Phases 6-13.

Stages (each fully resumable & idempotent):
  1. prep_ablation     : Preprocessing (raw/conservative/moderate/broad) & max_length (96/128/256) ablations on SaudiBERT (Val only)
  2. hpo               : Optuna TPE Hyperparameter Optimization on SaudiBERT (Val Macro F1 only)
  3. advanced_ft       : Loss/imbalance ablations, LoRA vs Full FT vs Gradual Unfreezing vs Freeze-Bottom-6, & Train-only DAPT-MLM
  4. benchmark         : Fair 4-model benchmark x 3 seeds (SaudiBERT, MARBERTv2, CAMeLBERT-Mix, AraBERTv02) + isolated Test evaluation
  5. ensemble_and_eval : Ensemble/Voting suite, multi-seed CI stats, Confusion Matrices, Calibration plots, Error Analysis & Model Packaging
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.special import softmax

from src.constants import CANONICAL_LABELS
from src.domain_adapt import run_dapt_mlm
from src.ensemble import evaluate_ensemble_suite
from src.evaluate import (
    apply_temperature,
    compute_all_metrics,
    generate_error_analysis,
    plot_confusion_matrix,
    plot_reliability_diagram,
)
from src.optimize import run_optuna_hpo
from src.train import TrainConfig, train_and_evaluate
from src.upload import build_bilingual_model_card

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
EXP_METRICS_DIR = PROJECT_ROOT / "experiments" / "metrics"
EXP_CKPT_DIR = PROJECT_ROOT / "experiments" / "checkpoints"
TRAIN_REPORT_DIR = PROJECT_ROOT / "reports" / "training"
FINAL_REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_LICENSES = {
    "faisalq/SaudiBERT": "cc-by-nc-4.0",
    "UBC-NLP/MARBERTv2": "apache-2.0 (UBC-NLP academic research)",
    "aubmindlab/bert-base-arabertv02": "mit (AUB MIND Lab)",
    "CAMeL-Lab/bert-base-arabic-camelbert-mix": "apache-2.0",
}


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _get_hf_username() -> str:
    try:
        return HfApi().whoami().get("name", "YOUR_HF_USERNAME")
    except Exception:
        return "YOUR_HF_USERNAME"


def git_commit_and_push(message: str) -> None:
    """Safely refresh docs/, commit existing lightweight artifacts, and push to origin main."""
    try:
        from src.update_docs import update_all_docs
        update_all_docs()
        candidates = [
            "docs",
            "reports",
            "experiments/metrics",
            "models/release_manifest.json",
            "models/upload_results.json",
            "README.md",
        ]
        existing = [p for p in candidates if (PROJECT_ROOT / p).exists()]
        for pat in ("models/*/README.md", "models/*/*.json", "models/*/confusion_matrix.png"):
            for f in PROJECT_ROOT.glob(pat):
                existing.append(str(f.relative_to(PROJECT_ROOT)))
        if existing:
            subprocess.run(["git", "add", *existing], cwd=str(PROJECT_ROOT), check=True)
        diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(PROJECT_ROOT))
        if diff.returncode != 0:
            subprocess.run(["git", "commit", "-m", message], cwd=str(PROJECT_ROOT), check=True)
            subprocess.run(["git", "push", "origin", "main"], cwd=str(PROJECT_ROOT), check=True)
            print(f"[GIT SYNC] Committed & pushed: {message}")
    except Exception as e:
        print(f"[GIT SYNC WARN] {e}")


def stage_prep_ablation() -> dict[str, Any]:
    """Phase 6.1 & 6.2: Controlled Preprocessing Strategy & Sequence Length Ablations (Val only)."""
    TRAIN_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Preprocessing strategy comparison (4 variants, identical SaudiBERT hyperparameters & seed=42)
    prep_results = {}
    for strat in ("raw", "conservative", "moderate", "broad"):
        col = f"text_{strat}"
        cfg = TrainConfig(
            run_name=f"ablation_prep_saudibert_{strat}",
            model_name="faisalq/SaudiBERT",
            text_col=col,
            max_length=128,
            batch_size=64,
            learning_rate=4.0e-5,
            head_lr_mult=3.0,
            llrd_decay=0.95,
            weight_decay=0.01,
            warmup_ratio=0.1,
            max_epochs=4,
            early_stopping_patience=2,
            loss_type="cross_entropy",
            seed=42,
            eval_test=False,
            save_best_hf_model=False,
            save_resume_ckpt=False,
        )
        res = train_and_evaluate(cfg)
        prep_results[strat] = {
            "text_col": col,
            "val_macro_f1": round(res["best_val_macro_f1"], 4),
            "val_weighted_f1": round(res["val_metrics_raw"]["weighted_f1"], 4),
            "val_accuracy": round(res["val_metrics_raw"]["accuracy"], 4),
            "val_mcc": round(res["val_metrics_raw"]["mcc"], 4),
            "val_ece_cal": round(res["val_metrics_calibrated"]["ece"], 4),
            "best_epoch": res["best_epoch"],
            "train_seconds": res["total_train_seconds"],
        }

    best_prep = max(prep_results.items(), key=lambda kv: kv[1]["val_macro_f1"])[0]
    best_text_col = f"text_{best_prep}"
    print(f"[Phase 6.2] Winning preprocessing strategy on Validation Macro F1: `{best_prep}` ({prep_results[best_prep]['val_macro_f1']:.4f})")

    # 2. Sequence length ablation (96 vs 128 vs 256) on winning preprocessing
    len_results = {}
    for maxlen in (96, 128, 256):
        if maxlen == 128:
            len_results["128"] = prep_results[best_prep]
            continue
        cfg = TrainConfig(
            run_name=f"ablation_len_saudibert_{best_prep}_{maxlen}",
            model_name="faisalq/SaudiBERT",
            text_col=best_text_col,
            max_length=maxlen,
            batch_size=64 if maxlen <= 128 else 32,
            grad_accum_steps=1 if maxlen <= 128 else 2,
            learning_rate=4.0e-5,
            head_lr_mult=3.0,
            llrd_decay=0.95,
            weight_decay=0.01,
            warmup_ratio=0.1,
            max_epochs=4,
            early_stopping_patience=2,
            loss_type="cross_entropy",
            seed=42,
            eval_test=False,
            save_best_hf_model=False,
            save_resume_ckpt=False,
        )
        res = train_and_evaluate(cfg)
        len_results[str(maxlen)] = {
            "max_length": maxlen,
            "val_macro_f1": round(res["best_val_macro_f1"], 4),
            "val_weighted_f1": round(res["val_metrics_raw"]["weighted_f1"], 4),
            "val_accuracy": round(res["val_metrics_raw"]["accuracy"], 4),
            "val_mcc": round(res["val_metrics_raw"]["mcc"], 4),
            "best_epoch": res["best_epoch"],
            "train_seconds": res["total_train_seconds"],
        }

    best_len = int(max(len_results.items(), key=lambda kv: kv[1]["val_macro_f1"])[0])
    # Prefer 128 if 256 gain is negligible (<0.002) for 2x efficiency, else adopt winning length
    if best_len == 256 and (len_results["256"]["val_macro_f1"] - len_results["128"]["val_macro_f1"]) < 0.002:
        selected_len = 128
        len_note = "Selected 128 for optimal speed/performance balance (256 delta < 0.002 Macro F1)."
    else:
        selected_len = best_len
        len_note = f"Selected {selected_len} based on highest Validation Macro F1."

    payload = {
        "preprocessing_ablation": prep_results,
        "selected_preprocessing": best_prep,
        "selected_text_col": best_text_col,
        "max_length_ablation": len_results,
        "selected_max_length": selected_len,
        "length_selection_note": len_note,
    }
    _save_json(TRAIN_REPORT_DIR / "phase6_prep_and_len_ablation.json", payload)
    return payload


def stage_hpo(n_trials: int = 8) -> dict[str, Any]:
    """Phase 6.3: Optuna TPE Hyperparameter Optimization on SaudiBERT (Val Macro F1 only)."""
    ablation = _load_json(TRAIN_REPORT_DIR / "phase6_prep_and_len_ablation.json")
    return run_optuna_hpo(
        model_name="faisalq/SaudiBERT",
        text_col=ablation["selected_text_col"],
        max_length=ablation["selected_max_length"],
        n_trials=n_trials,
        study_name="saudibert_yemeni_hpo",
        seed=42,
    )


def _get_best_hparams() -> dict[str, Any]:
    ablation = _load_json(TRAIN_REPORT_DIR / "phase6_prep_and_len_ablation.json")
    hpo_path = TRAIN_REPORT_DIR / "saudibert_yemeni_hpo_results.json"
    if hpo_path.exists():
        hpo = _load_json(hpo_path)
        bp = hpo["best_params"]
    else:
        bp = {
            "learning_rate": 3.0e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "dropout": 0.1,
            "llrd_decay": 0.95,
            "head_lr_mult": 3.0,
            "scheduler": "cosine",
            "batch_size": 32,
            "loss_type": "cross_entropy",
        }
    return {
        "text_col": ablation["selected_text_col"],
        "preprocessing": ablation["selected_preprocessing"],
        "max_length": int(ablation["selected_max_length"]),
        **bp,
    }


def stage_advanced_ft() -> dict[str, Any]:
    """Phase 8: Controlled Ablations — Loss Functions, Imbalance Handling, LoRA, Freezing, & Train-Only DAPT-MLM."""
    hp = _get_best_hparams()
    text_col = hp["text_col"]
    maxlen = hp["max_length"]
    lr = float(hp["learning_rate"])
    wd = float(hp["weight_decay"])
    warmup = float(hp["warmup_ratio"])
    dropout = float(hp["dropout"])
    llrd = float(hp["llrd_decay"])
    head_mult = float(hp["head_lr_mult"])
    sched = str(hp["scheduler"])
    bs_eff = int(hp["batch_size"])
    actual_bs = 64 if maxlen <= 128 else 32
    grad_accum = max(1, bs_eff // actual_bs)

    results: dict[str, Any] = {"loss_and_imbalance": {}, "ft_strategies": {}, "dapt_mlm": {}}

    # A. Loss functions & class imbalance ablation (strictly controlled on same HPO params)
    loss_configs = [
        ("cross_entropy", dict(loss_type="cross_entropy", use_weighted_sampler=False)),
        ("label_smoothing", dict(loss_type="label_smoothing", label_smoothing=0.05, use_weighted_sampler=False)),
        ("weighted_ce_sqrt", dict(loss_type="weighted_ce", class_weight_power=0.35, use_weighted_sampler=False)),
        ("focal_loss", dict(loss_type="focal", focal_gamma=2.0, class_weight_power=0.25, use_weighted_sampler=False)),
        ("weighted_sampler_ce", dict(loss_type="cross_entropy", class_weight_power=0.35, use_weighted_sampler=True)),
    ]
    for name, extra in loss_configs:
        cfg = TrainConfig(
            run_name=f"adv_loss_saudibert_{name}",
            model_name="faisalq/SaudiBERT",
            text_col=text_col,
            max_length=maxlen,
            batch_size=actual_bs,
            grad_accum_steps=grad_accum,
            learning_rate=lr,
            head_lr_mult=head_mult,
            llrd_decay=llrd,
            weight_decay=wd,
            warmup_ratio=warmup,
            scheduler=sched,
            max_epochs=4,
            early_stopping_patience=2,
            dropout=dropout,
            seed=42,
            eval_test=False,
            save_best_hf_model=False,
            save_resume_ckpt=False,
            **extra,
        )
        res = train_and_evaluate(cfg)
        results["loss_and_imbalance"][name] = {
            "val_macro_f1": round(res["best_val_macro_f1"], 4),
            "val_weighted_f1": round(res["val_metrics_raw"]["weighted_f1"], 4),
            "val_accuracy": round(res["val_metrics_raw"]["accuracy"], 4),
            "val_balanced_accuracy": round(res["val_metrics_raw"]["balanced_accuracy"], 4),
            "val_mcc": round(res["val_metrics_raw"]["mcc"], 4),
            "val_ece_cal": round(res["val_metrics_calibrated"]["ece"], 4),
            "best_epoch": res["best_epoch"],
            "train_seconds": res["total_train_seconds"],
        }

    best_loss_name = max(results["loss_and_imbalance"].items(), key=lambda kv: kv[1]["val_macro_f1"])[0]
    best_loss_extra = dict(dict(loss_configs)[best_loss_name])
    results["selected_loss_strategy"] = best_loss_name

    # B. Fine-Tuning strategies: Full FT vs LoRA vs Gradual Unfreezing vs Freeze Bottom 6
    results["ft_strategies"]["full_ft"] = {
        **results["loss_and_imbalance"][best_loss_name],
        "ft_mode": "full",
    }

    for mode_name, extra_mode in [
        ("lora_r16", dict(ft_mode="lora", lora_r=16, lora_alpha=32, learning_rate=2.0e-4, max_epochs=5)),
        ("gradual_unfreeze", dict(ft_mode="gradual_unfreeze", learning_rate=lr, max_epochs=5)),
        ("freeze_bottom_6", dict(ft_mode="freeze_bottom_6", learning_rate=lr, max_epochs=5)),
    ]:
        cfg = TrainConfig(
            run_name=f"adv_ft_saudibert_{mode_name}",
            model_name="faisalq/SaudiBERT",
            text_col=text_col,
            max_length=maxlen,
            batch_size=actual_bs,
            grad_accum_steps=grad_accum,
            head_lr_mult=head_mult,
            llrd_decay=llrd,
            weight_decay=wd,
            warmup_ratio=warmup,
            scheduler=sched,
            early_stopping_patience=2,
            dropout=dropout,
            seed=42,
            eval_test=False,
            save_best_hf_model=False,
            save_resume_ckpt=False,
            **best_loss_extra,
            **extra_mode,
        )
        res = train_and_evaluate(cfg)
        results["ft_strategies"][mode_name] = {
            "ft_mode": extra_mode["ft_mode"],
            "trainable_params": res["trainable_params"],
            "total_params": res["total_params"],
            "trainable_pct": round(100.0 * res["trainable_params"] / res["total_params"], 2),
            "val_macro_f1": round(res["best_val_macro_f1"], 4),
            "val_weighted_f1": round(res["val_metrics_raw"]["weighted_f1"], 4),
            "val_accuracy": round(res["val_metrics_raw"]["accuracy"], 4),
            "val_mcc": round(res["val_metrics_raw"]["mcc"], 4),
            "best_epoch": res["best_epoch"],
            "train_seconds": res["total_train_seconds"],
        }

    # C. Domain-Adaptive MLM (Train-only Yemeni texts, 2 epochs, micro-bs=32 x accum=4 = eff 128 + SDPA)
    dapt_dir = run_dapt_mlm(
        base_model="faisalq/SaudiBERT",
        text_col=text_col,
        max_length=maxlen,
        batch_size=32,
        grad_accum_steps=4,
        epochs=2,
        lr=5e-5,
        seed=42,
    )
    cfg_dapt = TrainConfig(
        run_name="adv_dapt_saudibert_ft",
        model_name=str(dapt_dir),
        text_col=text_col,
        max_length=maxlen,
        batch_size=actual_bs,
        grad_accum_steps=grad_accum,
        learning_rate=lr,
        head_lr_mult=head_mult,
        llrd_decay=llrd,
        weight_decay=wd,
        warmup_ratio=warmup,
        scheduler=sched,
        max_epochs=4,
        early_stopping_patience=2,
        dropout=dropout,
        seed=42,
        eval_test=False,
        save_best_hf_model=True,
        **best_loss_extra,
    )
    res_dapt = train_and_evaluate(cfg_dapt)
    vanilla_mf1 = results["loss_and_imbalance"][best_loss_name]["val_macro_f1"]
    dapt_mf1 = round(res_dapt["best_val_macro_f1"], 4)
    results["dapt_mlm"] = {
        "vanilla_saudibert_val_macro_f1": vanilla_mf1,
        "dapt_saudibert_val_macro_f1": dapt_mf1,
        "delta_macro_f1": round(dapt_mf1 - vanilla_mf1, 4),
        "dapt_helped": bool(dapt_mf1 > vanilla_mf1),
        "dapt_val_weighted_f1": round(res_dapt["val_metrics_raw"]["weighted_f1"], 4),
        "dapt_val_accuracy": round(res_dapt["val_metrics_raw"]["accuracy"], 4),
        "dapt_checkpoint_dir": str(dapt_dir),
    }

    _save_json(TRAIN_REPORT_DIR / "phase8_advanced_ft_ablations.json", results)
    return results


def stage_benchmark(seeds: list[int] = [42, 102, 2026], auto_push: bool = False) -> dict[str, Any]:
    """Phase 7 & Multi-Seed Reliability: Fair 4-Model Benchmark on Identical Splits & Tuned Protocol."""
    hp = _get_best_hparams()
    adv = _load_json(TRAIN_REPORT_DIR / "phase8_advanced_ft_ablations.json")
    best_loss_name = adv["selected_loss_strategy"]

    loss_map = {
        "cross_entropy": dict(loss_type="cross_entropy", use_weighted_sampler=False),
        "label_smoothing": dict(loss_type="label_smoothing", label_smoothing=0.05, use_weighted_sampler=False),
        "weighted_ce_sqrt": dict(loss_type="weighted_ce", class_weight_power=0.35, use_weighted_sampler=False),
        "focal_loss": dict(loss_type="focal", focal_gamma=2.0, class_weight_power=0.25, use_weighted_sampler=False),
        "weighted_sampler_ce": dict(loss_type="cross_entropy", class_weight_power=0.35, use_weighted_sampler=True),
    }
    loss_extra = loss_map[best_loss_name]

    text_col = hp["text_col"]
    maxlen = hp["max_length"]
    lr = float(hp["learning_rate"])
    wd = float(hp["weight_decay"])
    warmup = float(hp["warmup_ratio"])
    dropout = float(hp["dropout"])
    llrd = float(hp["llrd_decay"])
    head_mult = float(hp["head_lr_mult"])
    sched = str(hp["scheduler"])
    bs_eff = int(hp["batch_size"])
    actual_bs = 64 if maxlen <= 128 else 32
    grad_accum = max(1, bs_eff // actual_bs)

    models_spec = [
        ("saudibert", "faisalq/SaudiBERT"),
        ("marbertv2", "UBC-NLP/MARBERTv2"),
        ("camelbert_mix", "CAMeL-Lab/bert-base-arabic-camelbert-mix"),
        ("arabertv02", "aubmindlab/bert-base-arabertv02"),
    ]
    # Also benchmark SaudiBERT-DAPT across seeds if DAPT beat vanilla on Validation!
    if adv["dapt_mlm"]["dapt_helped"]:
        models_spec.append(("saudibert_dapt", adv["dapt_mlm"]["dapt_checkpoint_dir"]))

    benchmark_runs: dict[str, list[dict[str, Any]]] = {}
    for slug, model_id in models_spec:
        benchmark_runs[slug] = []
        for s in seeds:
            run_name = f"bench_{slug}_seed{s}"
            cfg = TrainConfig(
                run_name=run_name,
                model_name=model_id,
                text_col=text_col,
                max_length=maxlen,
                batch_size=actual_bs,
                grad_accum_steps=grad_accum,
                learning_rate=lr,
                head_lr_mult=head_mult,
                llrd_decay=llrd,
                weight_decay=wd,
                warmup_ratio=warmup,
                scheduler=sched,
                max_epochs=4,
                early_stopping_patience=2,
                dropout=dropout,
                seed=s,
                eval_test=True,  # Isolated test evaluation of locked best-val checkpoint
                save_best_hf_model=True,
                save_resume_ckpt=True,
                **loss_extra,
            )
            res = train_and_evaluate(cfg)
            benchmark_runs[slug].append(
                {
                    "run_name": run_name,
                    "model_id": model_id,
                    "seed": s,
                    "best_epoch": res["best_epoch"],
                    "temperature": res["temperature"],
                    "val_macro_f1": round(res["best_val_macro_f1"], 4),
                    "test_macro_f1": round(res["test_metrics_calibrated"]["macro_f1"], 4),
                    "test_weighted_f1": round(res["test_metrics_calibrated"]["weighted_f1"], 4),
                    "test_accuracy": round(res["test_metrics_calibrated"]["accuracy"], 4),
                    "test_balanced_accuracy": round(res["test_metrics_calibrated"]["balanced_accuracy"], 4),
                    "test_mcc": round(res["test_metrics_calibrated"]["mcc"], 4),
                    "test_any_label_accuracy": round(res["test_metrics_calibrated"].get("any_label_accuracy", 0.0), 4),
                    "test_roc_auc_macro": round(res["test_metrics_calibrated"].get("roc_auc_ovr_macro", 0.0), 4),
                    "test_pr_auc_macro": round(res["test_metrics_calibrated"].get("pr_auc_macro", 0.0), 4),
                    "test_ece_raw": round(res["test_metrics_raw"]["ece"], 4),
                    "test_ece_cal": round(res["test_metrics_calibrated"]["ece"], 4),
                    "test_samples_per_sec": res.get("test_samples_per_sec", 0.0),
                    "train_seconds": res["total_train_seconds"],
                }
            )
            if auto_push:
                git_commit_and_push(
                    f"Phase 7 benchmark: {run_name} complete "
                    f"(val_macro_f1={res['best_val_macro_f1']:.4f}, "
                    f"test_macro_f1={res['test_metrics_calibrated']['macro_f1']:.4f})"
                )

    # Aggregate mean, std, 95% CI per architecture
    agg: dict[str, Any] = {}
    for slug, runs in benchmark_runs.items():
        def _stats(key: str) -> dict[str, float]:
            vals = np.array([r[key] for r in runs], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = float(sp_stats.t.ppf(0.975, df=len(vals) - 1) * std / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4)}

        # Select best single seed by VALIDATION Macro F1 (never by Test!)
        best_seed_run = max(runs, key=lambda r: r["val_macro_f1"])
        agg[slug] = {
            "model_id": runs[0]["model_id"],
            "n_seeds": len(runs),
            "val_macro_f1": _stats("val_macro_f1"),
            "test_macro_f1": _stats("test_macro_f1"),
            "test_weighted_f1": _stats("test_weighted_f1"),
            "test_accuracy": _stats("test_accuracy"),
            "test_balanced_accuracy": _stats("test_balanced_accuracy"),
            "test_mcc": _stats("test_mcc"),
            "test_any_label_accuracy": _stats("test_any_label_accuracy"),
            "test_ece_raw": _stats("test_ece_raw"),
            "test_ece_cal": _stats("test_ece_cal"),
            "test_samples_per_sec_mean": round(float(np.mean([r["test_samples_per_sec"] for r in runs])), 1),
            "best_val_seed_run": best_seed_run["run_name"],
            "runs": runs,
        }

    payload = {
        "protocol": {"text_col": text_col, "max_length": maxlen, "loss_strategy": best_loss_name, "seeds": seeds},
        "models": agg,
    }
    _save_json(TRAIN_REPORT_DIR / "phase7_benchmark_results.json", payload)
    return payload


def stage_ensemble_and_final_eval() -> dict[str, Any]:
    """Phases 9, 11, 12 & 13: Ensemble Evaluation, Calibration & CM Plots, Error Analysis & Model Packaging."""
    FINAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    hp = _get_best_hparams()
    bench = _load_json(TRAIN_REPORT_DIR / "phase7_benchmark_results.json")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test_y = test_df["label_id"].to_numpy()

    # 1. Rank architectures strictly by VALIDATION Macro F1 mean
    ranked_slugs = sorted(
        bench["models"].keys(),
        key=lambda s: bench["models"][s]["val_macro_f1"]["mean"],
        reverse=True,
    )
    best_single_slug = ranked_slugs[0]
    best_single_run = bench["models"][best_single_slug]["best_val_seed_run"]

    # Also locate best SaudiBERT run (required primary model)
    saudi_slug = "saudibert_dapt" if "saudibert_dapt" in bench["models"] and bench["models"]["saudibert_dapt"]["val_macro_f1"]["mean"] > bench["models"]["saudibert"]["val_macro_f1"]["mean"] else "saudibert"
    best_saudi_run = bench["models"][saudi_slug]["best_val_seed_run"]

    # 2. Build Diverse Architecture Ensemble (best-val seed of each distinct model family)
    diverse_runs = [bench["models"][s]["best_val_seed_run"] for s in ranked_slugs]
    ens_diverse = evaluate_ensemble_suite(diverse_runs, eval_test=True, out_dir=FINAL_REPORT_DIR / "ensemble_diverse")

    # Also test Top-3 diverse models ensemble & Top-2 multi-seed ensemble on Validation
    top3_runs = diverse_runs[:3]
    ens_top3 = evaluate_ensemble_suite(top3_runs, eval_test=True, out_dir=FINAL_REPORT_DIR / "ensemble_top3")

    # Select best ensemble strictly by VALIDATION Macro F1
    if ens_diverse["selected_ensemble_val_macro_f1"] >= ens_top3["selected_ensemble_val_macro_f1"]:
        best_ens = ens_diverse
        best_ens_dir = FINAL_REPORT_DIR / "ensemble_diverse"
        best_ens_label = "diverse_all_architectures"
    else:
        best_ens = ens_top3
        best_ens_dir = FINAL_REPORT_DIR / "ensemble_top3"
        best_ens_label = "top3_diverse_architectures"

    best_ens_method = best_ens["selected_ensemble_method_by_val"]
    best_ens_entry = best_ens["ensemble_methods"][best_ens_method]

    # 3. Generate Plots & Error Analysis for Best Single Model, Best SaudiBERT, and Best Ensemble
    single_summary = _load_json(EXP_METRICS_DIR / best_single_run / "summary.json")
    single_test_logits = np.load(EXP_METRICS_DIR / best_single_run / "test_logits.npy")
    single_temp = single_summary["temperature"]
    single_probs_raw = softmax(single_test_logits, axis=1)
    single_probs_cal = apply_temperature(single_test_logits, single_temp)

    plot_confusion_matrix(
        single_summary["test_metrics_calibrated"]["confusion_matrix"],
        FINAL_REPORT_DIR / f"cm_{best_single_slug}.png",
        title=f"Normalized Test Confusion Matrix — {best_single_slug} ({best_single_run})",
    )
    plot_reliability_diagram(
        single_probs_raw,
        single_probs_cal,
        test_y,
        FINAL_REPORT_DIR / f"calibration_{best_single_slug}.png",
    )
    err_single = generate_error_analysis(
        test_df,
        single_probs_cal,
        FINAL_REPORT_DIR / f"error_analysis_{best_single_slug}",
        model_name=f"{best_single_slug} ({best_single_run})",
    )

    # Best Ensemble Confusion Matrix & Error Analysis
    ens_test_probs = np.load(best_ens_dir / "best_ensemble_test_probs.npy")
    plot_confusion_matrix(
        best_ens_entry["test_metrics"]["confusion_matrix"],
        FINAL_REPORT_DIR / "cm_best_ensemble.png",
        title=f"Normalized Test Confusion Matrix — Best Ensemble ({best_ens_method})",
    )
    err_ens = generate_error_analysis(
        test_df,
        ens_test_probs,
        FINAL_REPORT_DIR / "error_analysis_ensemble",
        model_name=f"Ensemble ({best_ens_label} / {best_ens_method})",
    )

    # Benchmark Comparison Bar Plot (Mean ± Std Macro F1 + Ensemble)
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    names = [s for s in ranked_slugs] + ["Ensemble"]
    means = [bench["models"][s]["test_macro_f1"]["mean"] for s in ranked_slugs] + [best_ens_entry["test_metrics"]["macro_f1"]]
    stds = [bench["models"][s]["test_macro_f1"]["std"] for s in ranked_slugs] + [0.0]
    colors = ["#2a7b9b"] * len(ranked_slugs) + ["#d95f02"]
    bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.88, edgecolor="black")
    ax.set_ylabel("Isolated Test Macro F1")
    ax.set_title("Yemeni Dialect 16-Class Sentiment — Multi-Seed Model Benchmark & Ensemble")
    ax.set_ylim(max(0.0, min(means) - 0.08), min(1.0, max(means) + 0.06))
    for bar, m, s in zip(bars, means, stds):
        lbl = f"{m:.4f}\n±{s:.4f}" if s > 0 else f"{m:.4f}"
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.006, lbl, ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(FINAL_REPORT_DIR / "model_benchmark_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Package Final Models into `models/` with Bilingual Model Cards & Inference Metadata
    def _package_single(slug: str, run_name: str, repo_name: str) -> dict[str, Any]:
        src_ckpt = EXP_CKPT_DIR / run_name / "best_model"
        dst_dir = MODELS_DIR / repo_name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_ckpt, dst_dir)

        s_sum = _load_json(EXP_METRICS_DIR / run_name / "summary.json")
        b_info = bench["models"][slug]
        base_id = "faisalq/SaudiBERT" if "saudibert" in slug else b_info["model_id"]
        base_lic = MODEL_LICENSES.get(base_id, "other")

        meta = {
            "repo_name": repo_name,
            "base_model": base_id,
            "run_name": run_name,
            "preprocessing_strategy": hp["preprocessing"],
            "max_length": hp["max_length"],
            "temperature": s_sum["temperature"],
            "id2label": {str(i): lbl for i, lbl in enumerate(CANONICAL_LABELS)},
            "label2id": {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)},
            "val_macro_f1": s_sum["best_val_macro_f1"],
            "test_macro_f1": s_sum["test_metrics_calibrated"]["macro_f1"],
            "test_weighted_f1": s_sum["test_metrics_calibrated"]["weighted_f1"],
            "test_accuracy": s_sum["test_metrics_calibrated"]["accuracy"],
        }
        _save_json(dst_dir / "inference_metadata.json", meta)
        _save_json(dst_dir / "label_mapping.json", {"id2label": meta["id2label"], "label2id": meta["label2id"]})
        _save_json(dst_dir / "evaluation_metrics.json", {
            "val_metrics_calibrated": s_sum["val_metrics_calibrated"],
            "test_metrics_calibrated": {k: v for k, v in s_sum["test_metrics_calibrated"].items() if k != "confusion_matrix"},
        })
        plot_confusion_matrix(
            s_sum["test_metrics_calibrated"]["confusion_matrix"],
            dst_dir / "confusion_matrix.png",
            title=f"Test Confusion Matrix — {repo_name}",
        )

        hf_user = _get_hf_username()
        card = build_bilingual_model_card(
            repo_id=f"{hf_user}/{repo_name}",
            model_short_name=repo_name,
            base_model=base_id,
            base_license=base_lic,
            preprocessing_strategy=hp["preprocessing"],
            hyperparams=s_sum["config"],
            test_metrics=s_sum["test_metrics_calibrated"],
            val_metrics=s_sum["val_metrics_calibrated"],
            temperature=s_sum["temperature"],
            multi_seed_stats={
                "n_seeds": b_info["n_seeds"],
                "macro_f1_mean": b_info["test_macro_f1"]["mean"],
                "macro_f1_std": b_info["test_macro_f1"]["std"],
                "weighted_f1_mean": b_info["test_weighted_f1"]["mean"],
                "weighted_f1_std": b_info["test_weighted_f1"]["std"],
                "accuracy_mean": b_info["test_accuracy"]["mean"],
                "accuracy_std": b_info["test_accuracy"]["std"],
            },
        )
        (dst_dir / "README.md").write_text(card, encoding="utf-8")
        return {"repo_name": repo_name, "local_dir": str(dst_dir), "slug": slug, "run_name": run_name, "is_ensemble": False}

    published_list = []
    # Package required SaudiBERT model
    saudi_pkg = _package_single(saudi_slug, best_saudi_run, "yemeni-sentiment-saudibert")
    published_list.append(saudi_pkg)

    # Package best overall single model (if different from SaudiBERT, e.g., MARBERTv2 or CAMeLBERT)
    if best_single_slug != saudi_slug:
        alt_repo = f"yemeni-sentiment-{best_single_slug.replace('_', '-')}"
        alt_pkg = _package_single(best_single_slug, best_single_run, alt_repo)
        published_list.append(alt_pkg)
        best_single_dst = Path(alt_pkg["local_dir"])
    else:
        best_single_dst = Path(saudi_pkg["local_dir"])

    # Also copy best single model into `models/best_single_model` for uniform local inference
    bsm_dir = MODELS_DIR / "best_single_model"
    if bsm_dir.exists():
        shutil.rmtree(bsm_dir)
    shutil.copytree(best_single_dst, bsm_dir)

    # Package Ensemble configuration (if ensemble beats best single model on Validation)
    ens_beats_single_val = best_ens["selected_ensemble_val_macro_f1"] > bench["models"][best_single_slug]["val_macro_f1"]["mean"]
    ens_beats_single_test = best_ens_entry["test_metrics"]["macro_f1"] > single_summary["test_metrics_calibrated"]["macro_f1"]

    ens_dir = MODELS_DIR / "yemeni-sentiment-ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    ens_members = []
    for rn, weight in best_ens_entry["weights"].items():
        if weight < 0.01:
            continue
        rsum = _load_json(EXP_METRICS_DIR / rn / "summary.json")
        ens_members.append(
            {
                "run_name": rn,
                "base_model": rsum["config"]["model_name"],
                "model_path": str((EXP_CKPT_DIR / rn / "best_model").resolve()),
                "weight": weight,
                "temperature": rsum["temperature"],
                "preprocessing_strategy": hp["preprocessing"],
                "max_length": hp["max_length"],
            }
        )
    ens_cfg_payload = {
        "ensemble_name": "yemeni-sentiment-ensemble",
        "selection_basis": "Validation Macro F1 only",
        "method": best_ens_method,
        "members": ens_members,
        "val_metrics": best_ens_entry["val_metrics"],
        "test_metrics": {k: v for k, v in best_ens_entry["test_metrics"].items() if k != "confusion_matrix"},
    }
    _save_json(ens_dir / "ensemble_config.json", ens_cfg_payload)
    shutil.copy2(FINAL_REPORT_DIR / "cm_best_ensemble.png", ens_dir / "confusion_matrix.png")
    hf_user = _get_hf_username()
    ens_card = build_bilingual_model_card(
        repo_id=f"{hf_user}/yemeni-sentiment-ensemble",
        model_short_name="yemeni-sentiment-ensemble",
        base_model=" + ".join([m["base_model"] for m in ens_members]),
        base_license="cc-by-nc-4.0 (inherits strictest member license)",
        preprocessing_strategy=hp["preprocessing"],
        hyperparams={"ensemble_method": best_ens_method, "member_weights": best_ens_entry["weights"]},
        test_metrics=best_ens_entry["test_metrics"],
        val_metrics=best_ens_entry["val_metrics"],
        temperature=1.0,
        is_ensemble=True,
    )
    (ens_dir / "README.md").write_text(ens_card, encoding="utf-8")
    if ens_beats_single_val and ens_beats_single_test:
        published_list.append(
            {"repo_name": "yemeni-sentiment-ensemble", "local_dir": str(ens_dir), "is_ensemble": True}
        )

    release_manifest = {
        "best_single_slug": best_single_slug,
        "best_single_run": best_single_run,
        "best_single_test_macro_f1": round(single_summary["test_metrics_calibrated"]["macro_f1"], 4),
        "best_saudibert_slug": saudi_slug,
        "best_saudibert_run": best_saudi_run,
        "best_ensemble_method": best_ens_method,
        "best_ensemble_val_macro_f1": best_ens["selected_ensemble_val_macro_f1"],
        "best_ensemble_test_macro_f1": round(best_ens_entry["test_metrics"]["macro_f1"], 4),
        "ensemble_beats_single_on_val": bool(ens_beats_single_val),
        "ensemble_beats_single_on_test": bool(ens_beats_single_test),
        "models_to_publish": published_list,
    }
    _save_json(MODELS_DIR / "release_manifest.json", release_manifest)
    _save_json(FINAL_REPORT_DIR / "final_selection_summary.json", release_manifest)
    print(json.dumps(release_manifest, indent=2, ensure_ascii=False))
    return release_manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["prep_ablation", "hpo", "advanced_ft", "benchmark", "ensemble_and_eval", "remaining", "all"],
    )
    p.add_argument("--hpo_trials", type=int, default=6)
    p.add_argument("--auto_push", action="store_true", help="Automatically commit & push after each stage")
    args = p.parse_args()

    if args.stage in ("prep_ablation", "all"):
        res = stage_prep_ablation()
        if args.auto_push:
            git_commit_and_push(
                f"Phase 6.1-6.2: Preprocessing & length ablations complete (winner={res['selected_preprocessing']}, maxlen={res['selected_max_length']})"
            )
    if args.stage in ("hpo", "remaining", "all"):
        res = stage_hpo(n_trials=args.hpo_trials)
        if args.auto_push:
            git_commit_and_push(
                f"Phase 6.3: Optuna HPO complete ({args.hpo_trials} trials, best_val_macro_f1={res['best_val_macro_f1']:.4f})"
            )
    if args.stage in ("advanced_ft", "remaining", "all"):
        res = stage_advanced_ft()
        if args.auto_push:
            git_commit_and_push(
                f"Phase 8: Advanced FT ablations (loss={res['selected_loss_strategy']}, LoRA/Freezing/DAPT-MLM) complete"
            )
    if args.stage in ("benchmark", "remaining", "all"):
        res = stage_benchmark(auto_push=args.auto_push)
        if args.auto_push:
            git_commit_and_push("Phase 7: Fair 4-model x 3-seed benchmark complete on isolated Test set")
    if args.stage in ("ensemble_and_eval", "remaining", "all"):
        res = stage_ensemble_and_final_eval()
        if args.auto_push:
            git_commit_and_push(
                f"Phases 9-13: Ensemble ({res['best_ensemble_test_macro_f1']:.4f}) vs Best Single ({res['best_single_test_macro_f1']:.4f}), Error Analysis & Model Packaging complete"
            )


if __name__ == "__main__":
    main()
