# 05 — سجل التنفيذ الزمني والمنهجي خطوة بخطوة (Execution Journal: How, How Long & What Result)

> آخر تحديث تلقائي: `2026-12-03 18:39 UTC` | إجمالي وقت التدريب المُقاس على GPU حتى الآن: **147.2 دقيقة (8832 ثانية)** عبر **24 تجربة مكتملة**.

## ملخص المراحل: كيف نُفّذت، كم استغرقت، وماذا كانت النتيجة؟

| المرحلة | كيف تم التنفيذ (السكربت والطريقة) | المدة الفعلية | النتيجة والقرار المُعتمد |
|---|---|---:|---|
| **Phase 1: التنزيل والاستكشاف** | `src/data_download.py` — فحص مستودع `eng7mi/yemeni-sentiment`، تنزيل `yemeni_sentiment_verified.csv`، تحقق SHA256، تدقيق تراخيص 4 نماذج | ~5 ثوانٍ | `64,200` سجل، `16` فئة (`228:1` توازن)، `label_2` على `34.84%`، بلا تقسيم مسبق |
| **Phase 2: تدقيق الجودة العميق** | `src/data_audit.py` — فحص 23 مؤشر نصي + 5-Fold TF-IDF + Cleanlab + تمثيلات MiniLM على GPU + K-Means + PCA + UMAP | ~11 دقيقة | TF-IDF Macro F1 = `0.4051`؛ رصد Cleanlab `24.27%` (`19.8%` تطابق `label_2`/`label_3`)؛ اكتشاف كتل محادثات `id` (`70.04%` متجاورة) |
| **Phases 3–5: التنظيف وأشباه التكرار والتقسيم** | `src/preprocessing.py` + `src/deduplication.py` + `src/dataset_builder.py` — Mean-Centered GPU Top-15 Semantic + char3 Jaccard >= 0.80 + `StratifiedGroupKFold` | ~45 ثانية | استبعاد `186` شبه تكرار متحقّق (`64,014` سجل نظيف)؛ تقسيم `51,093 / 6,624 / 6,297` بصفر تسرب مُثبت بـ `pytest` |
| **Phase 10: التحقق من استئناف Checkpoints** | `tests/test_checkpoint_resume.py` — إيقاف حقيقي بعد Epoch 1 واستعادة Model+Opt+Sched+Scaler+RNG | ~24 ثانية | اجتاز الاختبار `[PASS]` بعد إصلاح استعادة CPU ByteTensor للـ RNG |
| **Phase 6.1–6.2: مقارنة المعالجة والطول** | `src/run_experiments.py --stage prep_ablation` — 4 استراتيجيات نصية + 3 أطوال (`96/128/256`) على `SaudiBERT` (Val فقط) + تسريع 3.4× | 36.5 دقيقة (2193s) | فازت **`conservative` (`0.5609`)** على `raw` (`0.5365`) و`moderate` (`0.5362`) و`broad` (`0.5594`)؛ و**`max_length=128`** |
| **Phase 6.3: Optuna HPO** | `src/optimize.py` — 6 تجارب TPE عبر SQLite على `SaudiBERT` (Val Macro F1 فقط) | 31.8 دقيقة (1908s) | أفضل تجربة Trial #4: **`val_macro_f1 = 0.5741`** (`lr=4.60e-5`, `bs=64`, `dropout=0.2`, `head_mult=5`, `cosine`) |
| **Phase 8: تقنيات Fine-Tuning المتقدمة** | `src/run_experiments.py --stage advanced_ft` + `src/domain_adapt.py` — 5 دوال خسارة + LoRA + Gradual Unfreezing + Freeze-6 + Train-Only DAPT-MLM (`bs=32x4`) | 54.3 دقيقة (3260s) | فازت **`focal_loss` (`0.5663`, BalAcc `0.5907`)**؛ `gradual_unfreeze=0.5679`, `freeze_bottom_6=0.5670`, `LoRA(1.84%)=0.5602`؛ DAPT-MLM (`-0.0010` Macro F1، `+0.0023` WF1) |
| **Phase 7: Benchmark النماذج الـ 4 × 3 بذور** | `src/run_experiments.py --stage benchmark` — `SaudiBERT`, `MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02` × (`42, 102, 2026`) على Test المعزول | 24.5 دقيقة (1472s) | جارٍ التنفيذ الآن على Tesla T4 GPU... |
| **Phases 9–17: Ensemble + Error Analysis + HF Hub** | `src/ensemble.py` + `src/evaluate.py` + `src/verify_live_inference.py` + `src/upload.py` + `src/generate_final_report.py` | مجدول تلقائيًا | مجدول تلقائيًا فور انتهاء Benchmark |

## سجل التزامات GitHub (Full Traceability Log)

| Commit | Timestamp | Description |
|---|---|---|
| `29116d8` | 2026-12-03 18:30 | Phase 7 benchmark: bench_saudibert_seed102 complete (val_macro_f1=0.5662, test_macro_f1=0.5243) |
| `21f1bf7` | 2026-12-03 18:22 | Phase 7 benchmark: bench_saudibert_seed42 complete (val_macro_f1=0.5625, test_macro_f1=0.5278) |
| `662edfe` | 2026-12-03 18:13 | Update copyright holder in LICENSE to Abdulaziz mohammed Alqudimi |
| `57fb401` | 2026-12-03 18:13 | Set developer and publisher metadata to Abdulaziz mohammed Alqudimi (Alqudimi) |
| `7cda089` | 2026-12-03 18:11 | Make Phase 7 benchmark artifact-aware resumable and sync to GitHub after every model/seed run |
| `610df4a` | 2026-12-02 22:53 | docs: add professional bilingual documentation set, CI workflows, and community templates |
| `34b8d0c` | 2026-12-02 21:08 | Sync SaudiBERT Phase 7 benchmark seeds 42 & 102 (Test Macro F1: 0.5285 & 0.5279) and update docs/ |
| `787000d` | 2026-12-02 20:49 | Add auto-generated docs/05_EXECUTION_JOURNAL.md tracking how each phase ran, exact duration, results, and Git commit trace |
| `09927b4` | 2026-12-02 20:45 | Phase 8: Advanced FT ablations (loss=focal_loss, LoRA/Freezing/DAPT-MLM) complete |
| `98d5d1d` | 2026-12-02 20:33 | Sync freeze_bottom_6 result (val_macro_f1=0.5670) and use grad_accum=4 (bs=32x4) for OOM-safe 75k-vocab DAPT-MLM |
| `df0b355` | 2026-12-02 20:28 | Fix unescaped f-string braces caught by uvx ruff in generate_final_report.py, optimize uv CI, and sync gradual_unfreeze result |
| `094ffed` | 2026-12-02 20:26 | Configure uv environment management (pyproject.toml, uv.lock, .python-version, uv CI) and sync LoRA result (val_macro_f1=0.5600) |
| `cc4f6d1` | 2026-12-02 20:13 | Sync Phase 8 loss/imbalance ablations (all 5 completed, focal_loss winner=0.5663) after resolving peft/torchao mismatch |
| `15fcedc` | 2026-12-02 20:09 | Polish GitHub repo (README, LICENSE, GitHub Actions CI, topics) and sync latest Phase 8 metrics |
| `f9b9702` | 2026-12-02 19:43 | Phase 6.3 Optuna HPO complete (best_val_macro_f1=0.5741) + max-speed GPU engine (SDPA, FastTensorCollator, RAM token cache, megabatch=200, eval_bs=512) |
| `0343807` | 2026-12-02 19:37 | Add complete persistent docs/ (mission, architecture, live roadmap, auto-generated experiment ledger) and docs auto-updater |
| `12aff64` | 2026-12-02 19:34 | Save full PROJECT_SPEC.md compliance checklist, add OOF-CV ensemble method, embed Confusion Matrix in HF Model Cards, and add save/reload parity test |
| `521cf54` | 2026-12-02 19:05 | Phase 6.1-6.2: Complete preprocessing (4x) and sequence-length (96/128/256) ablations on SaudiBERT |
| `6c2ea52` | 2026-12-02 19:02 | Add zero-idle end-to-end autopilot script chaining Phases 6.3-17 with per-stage GitHub push and HF Hub upload |
| `15624e7` | 2026-12-02 18:33 | Add continuous autopilot stage chaining with auto GitHub push, live HF username injection, and unseen Yemeni inference verifier |
| `b05a3fa` | 2026-12-02 18:28 | GPU/RAM optimization: CUDA fused AdamW, batch_size=64, length-sorted eval (bs=256), persistent workers, zero per-step GPU sync |
| `4be1396` | 2026-12-02 18:22 | Add LengthGroupedBatchSampler (4x dynamic padding speedup on T4) and save SaudiBERT raw baseline (val_macro_f1=0.5514) |
| `6a4d31d` | 2026-12-02 17:52 | Fix CPU ByteTensor restoration in checkpoint RNG state recovery (verified end-to-end) |
| `be1ba5e` | 2026-12-02 17:50 | Phases 2-5: Complete Data Quality Audit (Cleanlab+UMAP), Deduplication, and Verified Zero-Leakage Splits (51,093/6,624/6,297) |
| `fa12895` | 2026-12-02 17:44 | Include newly-initialized pooler in differential head LR group and add end-to-end checkpoint resume verification test |
