# 03 — خطة العمل الحية: ما تم إنجازه وما تبقى (Live Progress & Roadmap)

> آخر تحديث تلقائي: `2026-12-02 19:37 UTC` | إجمالي التجارب المكتملة والمحفوظة حتى الآن: **11** تجربة.

## لوحة حالة المراحل (Phases 0–17)

| الحالة | المرحلة | ما تم / الحالة الحالية | المخرجات الموثّقة |
|---|---|---|---|
| [x] | **Phase 0**: البيئة + GitHub + HF | Tesla T4 (15.6 GB), PyTorch 2.14, GitHub (`Alqudimi/yemeni-sentiment-ai`) & HF (`eng7mi`) مفعّلان | `requirements.txt`, `configs/*.yaml` |
| [x] | **Phase 1**: تنزيل وفحص البيانات | 64,200 سجل، 16 فئة + `label_2`/`label_3`، نسخة خام محمية + SHA256 + تدقيق تراخيص النماذج | `data/raw/download_manifest.json`, `reports/data_analysis/phase1_initial_report.md` |
| [x] | **Phase 2**: تدقيق الجودة العميق | فحص النصوص + 5-fold Cleanlab (`24.27%` مرصود، `19.8%` منها تطابق `label_2`/`label_3`) + MiniLM + UMAP | `reports/data_analysis/phase2_data_quality_audit.md` + 4 رسوم |
| [x] | **Phase 3–4**: التنظيف وأشباه التكرار | 4 استراتيجيات (`raw/conservative/moderate/broad`) + كشف أشباه تكرار مع Mean-Centering (استبعاد 186 متحقّقًا منها -> 64,014 سجلًا) | `src/preprocessing.py`, `reports/preprocessing/deduplication_report.md` |
| [x] | **Phase 5**: التقسيم ومنع التسرب | `StratifiedGroupKFold` (51,093 Train / 6,624 Val / 6,297 Test معزول) بصفر تداخل مثبَت عبر `pytest` | `reports/preprocessing/dataset_build_report.md` |
| [x] | **Phase 6.1–6.2**: مقارنة المعالجة والطول | فازت **`conservative` (`0.5609`)** و**`max_length=128`** + تسريع GPU 3.4× (`84s/ep`) | `reports/training/phase6_prep_and_len_ablation.json` |
| [/] | **Phase 6.3**: Optuna HPO (6 تجارب) | جارٍ الآن على GPU ضمن Autopilot (تجاوز `0.5721` مع Focal Loss!) | `reports/training/saudibert_yemeni_hpo_results.json` |
| [ ] | **Phase 8**: تقنيات Fine-Tuning المتقدمة | مجدول تلقائيًا فور Optuna: 5 Losses + LoRA + Gradual Unfreeze + Freeze-6 + Train-Only DAPT-MLM | `reports/training/phase8_advanced_ft_ablations.json` |
| [ ] | **Phase 7**: Benchmark النماذج الـ 4 × 3 بذور | مجدول تلقائيًا: `SaudiBERT`, `MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02` × (`42, 102, 2026`) | `reports/training/phase7_benchmark_results.json` |
| [x] | **Phase 10**: استئناف Checkpoints | مُثبَت عمليًا عبر انقطاع حقيقي واستئناف كامل (`Model+Opt+Sched+Scaler+RNG`) `[PASS]` | `tests/test_checkpoint_resume.py` |
| [ ] | **Phases 9, 11, 12**: Ensemble + Calibration + Error Analysis | مجدول تلقائيًا: Hard/Soft/Weighted/ProbAvg/OOF-CV + Temperature Scaling + CM + Error Analysis | `reports/final_evaluation/` |
| [ ] | **Phases 14–15**: الاستدلال والاختبارات | `inference.py` و`tests/test_pipeline.py` جاهزان؛ التحقق النهائي على النموذج المعبّأ يعمل تلقائيًا بعد Packaging | `src/inference.py`, `reports/final_evaluation/live_yemeni_predictions.json` |
| [ ] | **Phase 13**: النشر على Hugging Face (`eng7mi`) | الحساب `eng7mi` مصادق عليه وجاهز؛ الرفع التلقائي مجدول فور اكتمال Packaging | `models/upload_results.json`, `models/*/README.md` |
| [ ] | **Phase 17**: التقرير النهائي (18 سؤالًا) | يتولّد تلقائيًا فور النشر مع كل الأرقام والروابط الفعلية | `reports/final_evaluation/FINAL_RESEARCH_REPORT.md` |
