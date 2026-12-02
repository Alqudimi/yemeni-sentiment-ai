#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /content/yemeni-sentiment-ai

WAIT_PID="${1:-}"
if [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; then
  echo "[AUTOPILOT] Waiting seamlessly for Phase 6.1-6.2 (PID $WAIT_PID) to finish..."
  tail --pid="$WAIT_PID" -f /dev/null
  echo "[AUTOPILOT] Phase 6.1-6.2 finished! Syncing results to GitHub immediately..."
fi

# Sync Phase 6.1-6.2 results
git add reports/ experiments/metrics/ || true
if ! git diff --cached --quiet; then
  git commit -m "Phase 6.1-6.2: Complete preprocessing (4x) and sequence-length (96/128/256) ablations on SaudiBERT"
  git push origin main
fi

# Run Phases 6.3 -> 8 -> 7 -> 9-13 continuously with automatic GitHub push after EVERY stage
PYTHONPATH=. python3 -m src.run_experiments --stage remaining --hpo_trials 6 --auto_push

# Run Live Yemeni Inference Verification (Single + Ensemble + HF Pipeline)
PYTHONPATH=. python3 -m src.verify_live_inference

# Run full automated pytest verification (all 8 tests including final packaged model inference)
PYTHONPATH=. pytest -v tests/test_pipeline.py

# Upload eligible final models to Hugging Face Hub (eng7mi, private by default respecting licenses) & verify reload
PYTHONPATH=. python3 -m src.upload

# Generate Final Comprehensive Research Report (18 questions) & Project README with real metrics & HF URLs
PYTHONPATH=. python3 -m src.generate_final_report
PYTHONPATH=. python3 -m src.update_docs

# Final GitHub sync
git add README.md docs/ reports/ experiments/metrics/ models/release_manifest.json models/upload_results.json models/*/README.md models/*/*.json || true
if ! git diff --cached --quiet; then
  git commit -m "Phases 13-17: Final research report, live Yemeni inference verification, full pytest pass, and Hugging Face Hub release"
  git push origin main
fi

echo "[AUTOPILOT] ALL PHASES 1-17 COMPLETED SUCCESSFULLY!"
