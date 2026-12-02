"""Phase 10 Verification: Real Mid-Training Interruption & Automatic Checkpoint Resumption Test."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.train import EXPERIMENTS_DIR, TrainConfig, train_and_evaluate


def run_resume_verification() -> None:
    """Interrupt SaudiBERT training after Epoch 1, verify last_checkpoint.pt, and resume cleanly to Epoch 2."""
    run_name = "_verify_resume_smoke"
    ckpt_dir = EXPERIMENTS_DIR / "checkpoints" / run_name
    met_dir = EXPERIMENTS_DIR / "metrics" / run_name
    for d in (ckpt_dir, met_dir):
        if d.exists():
            shutil.rmtree(d)

    # Phase 1: Train 1 of 2 epochs and simulate crash/interruption
    cfg_interrupt = TrainConfig(
        run_name=run_name,
        model_name="faisalq/SaudiBERT",
        text_col="text_conservative",
        max_length=64,
        batch_size=32,
        max_epochs=2,
        early_stopping_patience=2,
        seed=42,
        eval_test=False,
        save_best_hf_model=True,
        train_subset_frac=0.02,
        stop_after_epoch=1,
    )
    res_int = train_and_evaluate(cfg_interrupt, overwrite=True)
    assert res_int["interrupted_at_epoch"] == 1
    assert (ckpt_dir / "last_checkpoint.pt").exists(), "last_checkpoint.pt missing after interrupt!"

    # Phase 2: Resume seamlessly from last_checkpoint.pt and complete epoch 2
    cfg_resume = TrainConfig(
        run_name=run_name,
        model_name="faisalq/SaudiBERT",
        text_col="text_conservative",
        max_length=64,
        batch_size=32,
        max_epochs=2,
        early_stopping_patience=2,
        seed=42,
        eval_test=False,
        save_best_hf_model=True,
        train_subset_frac=0.02,
        resume="last",
    )
    res_full = train_and_evaluate(cfg_resume, overwrite=False)
    assert len(res_full["history"]) == 2, f"Expected 2 total epochs after resume, got {len(res_full['history'])}"
    assert res_full["history"][0]["epoch"] == 1 and res_full["history"][1]["epoch"] == 2
    assert (ckpt_dir / "best_model" / "config.json").exists()
    print("[PASS] Automatic checkpoint resumption verified end-to-end (Epoch 1 -> Interrupt -> Resume -> Epoch 2)!")

    # Clean up smoke test artifacts
    for d in (ckpt_dir, met_dir):
        if d.exists():
            shutil.rmtree(d)


if __name__ == "__main__":
    run_resume_verification()
