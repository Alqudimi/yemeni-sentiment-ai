"""Master Reproducible End-to-End Orchestrator for Yemeni Sentiment AI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'='*70}\n[PIPELINE] {title}\n{'='*70}")
    env_cmd = [sys.executable, *cmd]
    res = subprocess.run(env_cmd, cwd=str(PROJECT_ROOT), check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed: {title}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run Yemeni Sentiment AI Pipeline")
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["download", "audit", "build", "experiments", "test", "upload", "all"],
    )
    args = p.parse_args()

    if args.stage in ("download", "all"):
        run_step(["src/data_download.py"], "Phase 1: Dataset Discovery & Download")
    if args.stage in ("audit", "all"):
        run_step(["src/data_audit.py"], "Phase 2: Deep Data Quality, Cleanlab & Semantic Audit")
    if args.stage in ("build", "all"):
        run_step(["-m", "src.dataset_builder"], "Phases 3-5: Cleaning, Deduplication & Leakage-Free Splitting")
    if args.stage in ("experiments", "all"):
        run_step(["-m", "src.run_experiments"], "Phases 6-12: Full Research Experiments, HPO, Benchmarks, Ensemble & Error Analysis")
    if args.stage in ("test", "all"):
        run_step(["-m", "pytest", "-v", "tests/test_pipeline.py"], "Phase 15: Automated Test Suite")
    if args.stage == "upload":
        run_step(["-m", "src.upload"], "Phase 13: Publish Eligible Models to Hugging Face Hub")


if __name__ == "__main__":
    main()
