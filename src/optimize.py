"""Phase 6.3: Resumable Optuna Hyperparameter Optimization for SaudiBERT (Validation Macro F1 Only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import TPESampler

from src.train import TrainConfig, train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports" / "training"
EXP_DIR = PROJECT_ROOT / "experiments" / "metrics"


def run_optuna_hpo(
    model_name: str = "faisalq/SaudiBERT",
    text_col: str = "text_conservative",
    max_length: int = 128,
    n_trials: int = 8,
    study_name: str = "saudibert_yemeni_hpo",
    seed: int = 42,
) -> dict[str, Any]:
    """Run persistent Optuna TPE optimization strictly on Validation Macro F1 (never touching Test)."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    storage_url = f"sqlite:///{(EXP_DIR / f'{study_name}.db').resolve()}"
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("learning_rate", 1.5e-5, 5.5e-5, log=True)
        weight_decay = trial.suggest_float("weight_decay", 0.005, 0.08, log=True)
        warmup_ratio = trial.suggest_float("warmup_ratio", 0.05, 0.15)
        dropout = trial.suggest_categorical("dropout", [0.1, 0.15, 0.2])
        llrd_decay = trial.suggest_categorical("llrd_decay", [0.90, 0.95, 1.0])
        head_lr_mult = trial.suggest_categorical("head_lr_mult", [1.0, 3.0, 5.0])
        scheduler = trial.suggest_categorical("scheduler", ["cosine", "linear"])
        batch_size = trial.suggest_categorical("batch_size", [32, 64])
        loss_type = trial.suggest_categorical("loss_type", ["cross_entropy", "label_smoothing", "weighted_ce", "focal"])

        grad_accum = 1 if batch_size == 32 else 2
        actual_bs = 32  # Keep GPU memory constant at 32 per micro-batch; emulate 64 via grad_accum=2

        cfg = TrainConfig(
            run_name=f"{study_name}_trial_{trial.number:02d}",
            model_name=model_name,
            text_col=text_col,
            max_length=max_length,
            batch_size=actual_bs,
            grad_accum_steps=grad_accum,
            learning_rate=lr,
            head_lr_mult=head_lr_mult,
            llrd_decay=llrd_decay,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            scheduler=scheduler,
            max_epochs=4,
            early_stopping_patience=2,
            dropout=dropout,
            loss_type=loss_type,
            label_smoothing=0.05,
            focal_gamma=2.0,
            class_weight_power=0.35 if loss_type in ("weighted_ce", "focal") else 0.0,
            seed=seed,
            eval_test=False,  # STRICTLY NEVER touch Test during HPO!
            save_best_hf_model=False,
        )
        res = train_and_evaluate(cfg, overwrite=False)
        val_mf1 = float(res["best_val_macro_f1"])
        trial.set_user_attr("val_weighted_f1", res["val_metrics_raw"]["weighted_f1"])
        trial.set_user_attr("val_accuracy", res["val_metrics_raw"]["accuracy"])
        trial.set_user_attr("best_epoch", res["best_epoch"])
        return val_mf1

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, n_trials - completed)
    if remaining > 0:
        print(f"[Optuna] Running {remaining} trial(s) ({completed} already completed in {study_name})...")
        study.optimize(objective, n_trials=remaining)
    else:
        print(f"[Optuna] Study {study_name} already has {completed} completed trials.")

    trials_summary = []
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            trials_summary.append(
                {
                    "trial": t.number,
                    "val_macro_f1": round(float(t.value), 4),
                    "val_weighted_f1": round(float(t.user_attrs.get("val_weighted_f1", 0.0)), 4),
                    "val_accuracy": round(float(t.user_attrs.get("val_accuracy", 0.0)), 4),
                    "best_epoch": t.user_attrs.get("best_epoch"),
                    "params": t.params,
                }
            )
    trials_summary.sort(key=lambda x: x["val_macro_f1"], reverse=True)

    payload = {
        "study_name": study_name,
        "model_name": model_name,
        "text_col": text_col,
        "max_length": max_length,
        "best_trial": study.best_trial.number,
        "best_val_macro_f1": round(float(study.best_value), 4),
        "best_params": study.best_params,
        "all_trials_ranked": trials_summary,
    }
    out_json = REPORT_DIR / f"{study_name}_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="faisalq/SaudiBERT")
    p.add_argument("--text_col", type=str, default="text_conservative")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--n_trials", type=int, default=8)
    p.add_argument("--study_name", type=str, default="saudibert_yemeni_hpo")
    args = p.parse_args()
    res = run_optuna_hpo(
        model_name=args.model_name,
        text_col=args.text_col,
        max_length=args.max_length,
        n_trials=args.n_trials,
        study_name=args.study_name,
    )
    print(json.dumps({"best_val_macro_f1": res["best_val_macro_f1"], "best_params": res["best_params"]}, indent=2))


if __name__ == "__main__":
    main()
