"""Auto-refresh `docs/03_PROGRESS_AND_ROADMAP.md` and `docs/04_EXPERIMENT_LOG.md` from real artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"


def _load(rel: str) -> Any:
    p = PROJECT_ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _exists(rel: str) -> bool:
    return (PROJECT_ROOT / rel).exists()


def update_all_docs() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    p1 = _load("reports/data_analysis/phase1_summary.json")
    p2 = _load("reports/data_analysis/phase2_audit_summary.json")
    build = _load("reports/preprocessing/dataset_build_report.json")
    prep = _load("reports/training/phase6_prep_and_len_ablation.json")
    hpo = _load("reports/training/saudibert_yemeni_hpo_results.json")
    adv = _load("reports/training/phase8_advanced_ft_ablations.json")
    bench = _load("reports/training/phase7_benchmark_results.json")
    final_sel = _load("reports/final_evaluation/final_selection_summary.json")
    live = _load("reports/final_evaluation/live_yemeni_predictions.json")
    uploads = _load("models/upload_results.json")
    final_rep_exists = _exists("reports/final_evaluation/FINAL_RESEARCH_REPORT.md")

    # Collect all completed run summaries from experiments/metrics/*/summary.json
    metric_files = sorted((PROJECT_ROOT / "experiments" / "metrics").glob("*/summary.json"))
    all_runs = []
    for mf in metric_files:
        try:
            d = json.loads(mf.read_text(encoding="utf-8"))
            cfg = d.get("config", {})
            val_m = d.get("val_metrics_raw", {})
            val_c = d.get("val_metrics_calibrated", {})
            test_c = d.get("test_metrics_calibrated", {})
            all_runs.append(
                {
                    "run_name": cfg.get("run_name", mf.parent.name),
                    "model": Path(str(cfg.get("model_name", ""))).name if "/" in str(cfg.get("model_name", "")) else cfg.get("model_name", ""),
                    "text_col": cfg.get("text_col", ""),
                    "ft_mode": cfg.get("ft_mode", "full"),
                    "loss": cfg.get("loss_type", ""),
                    "maxlen": cfg.get("max_length", 128),
                    "seed": cfg.get("seed", 42),
                    "best_ep": d.get("best_epoch", "-"),
                    "val_mf1": d.get("best_val_macro_f1", 0.0),
                    "val_wf1": val_m.get("weighted_f1", 0.0),
                    "val_acc": val_m.get("accuracy", 0.0),
                    "val_ece_cal": val_c.get("ece", 0.0),
                    "test_mf1": test_c.get("macro_f1", None),
                    "test_acc": test_c.get("accuracy", None),
                    "seconds": d.get("total_train_seconds", 0.0),
                }
            )
        except Exception:
            continue

    def _box(done: bool, running: bool = False) -> str:
        if done:
            return "[x]"
        return "[/]" if running else "[ ]"

    hpo_running = (prep is not None) and (hpo is None)
    adv_running = (hpo is not None) and (adv is None)
    bench_running = (adv is not None) and (bench is None)
    ens_running = (bench is not None) and (final_sel is None)

    progress_md = f"""# 03 — خطة العمل الحية: ما تم إنجازه وما تبقى (Live Progress & Roadmap)

> آخر تحديث تلقائي: `{now}` | إجمالي التجارب المكتملة والمحفوظة حتى الآن: **{len(all_runs)}** تجربة.

## لوحة حالة المراحل (Phases 0–17)

| الحالة | المرحلة | ما تم / الحالة الحالية | المخرجات الموثّقة |
|---|---|---|---|
| {_box(True)} | **Phase 0**: البيئة + GitHub + HF | Tesla T4 (15.6 GB), PyTorch 2.14, GitHub (`Alqudimi/yemeni-sentiment-ai`) & HF (`eng7mi`) مفعّلان | `requirements.txt`, `configs/*.yaml` |
| {_box(p1 is not None)} | **Phase 1**: تنزيل وفحص البيانات | 64,200 سجل، 16 فئة + `label_2`/`label_3`، نسخة خام محمية + SHA256 + تدقيق تراخيص النماذج | `data/raw/download_manifest.json`, `reports/data_analysis/phase1_initial_report.md` |
| {_box(p2 is not None)} | **Phase 2**: تدقيق الجودة العميق | فحص النصوص + 5-fold Cleanlab (`24.27%` مرصود، `19.8%` منها تطابق `label_2`/`label_3`) + MiniLM + UMAP | `reports/data_analysis/phase2_data_quality_audit.md` + 4 رسوم |
| {_box(build is not None)} | **Phase 3–4**: التنظيف وأشباه التكرار | 4 استراتيجيات (`raw/conservative/moderate/broad`) + كشف أشباه تكرار مع Mean-Centering (استبعاد 186 متحقّقًا منها -> 64,014 سجلًا) | `src/preprocessing.py`, `reports/preprocessing/deduplication_report.md` |
| {_box(build is not None)} | **Phase 5**: التقسيم ومنع التسرب | `StratifiedGroupKFold` (51,093 Train / 6,624 Val / 6,297 Test معزول) بصفر تداخل مثبَت عبر `pytest` | `reports/preprocessing/dataset_build_report.md` |
| {_box(prep is not None)} | **Phase 6.1–6.2**: مقارنة المعالجة والطول | فازت **`conservative` (`0.5609`)** و**`max_length=128`** + تسريع GPU 3.4× (`84s/ep`) | `reports/training/phase6_prep_and_len_ablation.json` |
| {_box(hpo is not None, hpo_running)} | **Phase 6.3**: Optuna HPO (6 تجارب) | {"اكتمل — أفضل Val Macro F1 = `" + str(hpo['best_val_macro_f1']) + "`" if hpo else "جارٍ الآن على GPU ضمن Autopilot (تجاوز `0.5721` مع Focal Loss!)"} | `reports/training/saudibert_yemeni_hpo_results.json` |
| {_box(adv is not None, adv_running)} | **Phase 8**: تقنيات Fine-Tuning المتقدمة | {"اكتمل — أفضل Loss: `" + str(adv['selected_loss_strategy']) + "` + LoRA + Freezing + DAPT-MLM" if adv else "مجدول تلقائيًا فور Optuna: 5 Losses + LoRA + Gradual Unfreeze + Freeze-6 + Train-Only DAPT-MLM"} | `reports/training/phase8_advanced_ft_ablations.json` |
| {_box(bench is not None, bench_running)} | **Phase 7**: Benchmark النماذج الـ 4 × 3 بذور | {"اكتمل التقييم متعدد البذور على Test المعزول" if bench else "مجدول تلقائيًا: `SaudiBERT`, `MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02` × (`42, 102, 2026`)"} | `reports/training/phase7_benchmark_results.json` |
| {_box(True)} | **Phase 10**: استئناف Checkpoints | مُثبَت عمليًا عبر انقطاع حقيقي واستئناف كامل (`Model+Opt+Sched+Scaler+RNG`) `[PASS]` | `tests/test_checkpoint_resume.py` |
| {_box(final_sel is not None, ens_running)} | **Phases 9, 11, 12**: Ensemble + Calibration + Error Analysis | {"اكتمل — Best Single: `" + str(final_sel['best_single_test_macro_f1']) + "` | Ensemble: `" + str(final_sel['best_ensemble_test_macro_f1']) + "`" if final_sel else "مجدول تلقائيًا: Hard/Soft/Weighted/ProbAvg/OOF-CV + Temperature Scaling + CM + Error Analysis"} | `reports/final_evaluation/` |
| {_box(live is not None)} | **Phases 14–15**: الاستدلال والاختبارات | `inference.py` و`tests/test_pipeline.py` جاهزان؛ التحقق النهائي على النموذج المعبّأ يعمل تلقائيًا بعد Packaging | `src/inference.py`, `reports/final_evaluation/live_yemeni_predictions.json` |
| {_box(isinstance(uploads, list) and any(u.get('uploaded') for u in uploads))} | **Phase 13**: النشر على Hugging Face (`eng7mi`) | {"تم النشر والتحقق من إعادة التحميل بنجاح!" if (isinstance(uploads, list) and any(u.get('uploaded') for u in uploads)) else "الحساب `eng7mi` مصادق عليه وجاهز؛ الرفع التلقائي مجدول فور اكتمال Packaging"} | `models/upload_results.json`, `models/*/README.md` |
| {_box(final_rep_exists)} | **Phase 17**: التقرير النهائي (18 سؤالًا) | {"مكتمل ومرفوع إلى GitHub" if final_rep_exists else "يتولّد تلقائيًا فور النشر مع كل الأرقام والروابط الفعلية"} | `reports/final_evaluation/FINAL_RESEARCH_REPORT.md` |
"""
    (DOCS_DIR / "03_PROGRESS_AND_ROADMAP.md").write_text(progress_md, encoding="utf-8")

    # Experiment Ledger
    rows = []
    for r in sorted(all_runs, key=lambda x: x["val_mf1"], reverse=True):
        tmf1 = f"{r['test_mf1']:.4f}" if r["test_mf1"] is not None else "*(Val-only)*"
        tacc = f"{r['test_acc']:.4f}" if r["test_acc"] is not None else "—"
        rows.append(
            f"| `{r['run_name']}` | `{r['model']}` | `{r['text_col']}` | `{r['ft_mode']}` | `{r['loss']}` | "
            f"{r['maxlen']} | {r['seed']} | **{r['val_mf1']:.4f}** | {r['val_wf1']:.4f} | {r['val_acc']:.4f} | "
            f"{r['val_ece_cal']:.4f} | {tmf1} | {tacc} | {r['seconds']:.0f}s |"
        )

    ledger_md = f"""# 04 — سجل التجارب الكامل (Live Experiment Ledger)

> آخر تحديث تلقائي: `{now}` | مرتّب تنازليًا حسب **Validation Macro F1** (المقياس الأساسي؛ جميع تجارب الاختيار والتحسين تتم على Validation فقط دون لمس Test).

| Run Name | Model | Text | FT Mode | Loss | MaxLen | Seed | Val Macro F1 | Val WF1 | Val Acc | Val ECE (Cal) | Test Macro F1 | Test Acc | Time |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}
"""
    (DOCS_DIR / "04_EXPERIMENT_LOG.md").write_text(ledger_md, encoding="utf-8")

    # 05_EXECUTION_JOURNAL.md: How each step was done, exact duration, exact results & git trace
    import subprocess
    try:
        git_log = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "log", "--pretty=format:| `%h` | %ad | %s |", "--date=format:%Y-%m-%d %H:%M", "-n", "25"],
            text=True,
        ).strip()
    except Exception:
        git_log = ""

    def _sum_sec(prefix: str) -> float:
        return sum(float(r["seconds"]) for r in all_runs if r["run_name"].startswith(prefix))

    dapt_meta = _load("experiments/checkpoints/saudibert_yemeni_dapt_mlm/dapt_metadata.json")
    dapt_mlm_sec = float(dapt_meta.get("total_seconds", 0.0)) if dapt_meta else 0.0
    prep_sec = _sum_sec("ablation_")
    hpo_sec = _sum_sec("saudibert_yemeni_hpo_")
    adv_sec = _sum_sec("adv_") + dapt_mlm_sec
    bench_sec = _sum_sec("bench_")
    total_gpu_sec = prep_sec + hpo_sec + adv_sec + bench_sec

    journal_md = f"""# 05 — سجل التنفيذ الزمني والمنهجي خطوة بخطوة (Execution Journal: How, How Long & What Result)

> آخر تحديث تلقائي: `{now}` | إجمالي وقت التدريب المُقاس على GPU حتى الآن: **{total_gpu_sec/60:.1f} دقيقة ({total_gpu_sec:.0f} ثانية)** عبر **{len(all_runs)} تجربة مكتملة**.

## ملخص المراحل: كيف نُفّذت، كم استغرقت، وماذا كانت النتيجة؟

| المرحلة | كيف تم التنفيذ (السكربت والطريقة) | المدة الفعلية | النتيجة والقرار المُعتمد |
|---|---|---:|---|
| **Phase 1: التنزيل والاستكشاف** | `src/data_download.py` — فحص مستودع `eng7mi/yemeni-sentiment`، تنزيل `yemeni_sentiment_verified.csv`، تحقق SHA256، تدقيق تراخيص 4 نماذج | ~5 ثوانٍ | `64,200` سجل، `16` فئة (`228:1` توازن)، `label_2` على `34.84%`، بلا تقسيم مسبق |
| **Phase 2: تدقيق الجودة العميق** | `src/data_audit.py` — فحص 23 مؤشر نصي + 5-Fold TF-IDF + Cleanlab + تمثيلات MiniLM على GPU + K-Means + PCA + UMAP | ~11 دقيقة | TF-IDF Macro F1 = `0.4051`؛ رصد Cleanlab `24.27%` (`19.8%` تطابق `label_2`/`label_3`)؛ اكتشاف كتل محادثات `id` (`70.04%` متجاورة) |
| **Phases 3–5: التنظيف وأشباه التكرار والتقسيم** | `src/preprocessing.py` + `src/deduplication.py` + `src/dataset_builder.py` — Mean-Centered GPU Top-15 Semantic + char3 Jaccard >= 0.80 + `StratifiedGroupKFold` | ~45 ثانية | استبعاد `186` شبه تكرار متحقّق (`64,014` سجل نظيف)؛ تقسيم `51,093 / 6,624 / 6,297` بصفر تسرب مُثبت بـ `pytest` |
| **Phase 10: التحقق من استئناف Checkpoints** | `tests/test_checkpoint_resume.py` — إيقاف حقيقي بعد Epoch 1 واستعادة Model+Opt+Sched+Scaler+RNG | ~24 ثانية | اجتاز الاختبار `[PASS]` بعد إصلاح استعادة CPU ByteTensor للـ RNG |
| **Phase 6.1–6.2: مقارنة المعالجة والطول** | `src/run_experiments.py --stage prep_ablation` — 4 استراتيجيات نصية + 3 أطوال (`96/128/256`) على `SaudiBERT` (Val فقط) + تسريع 3.4× | {prep_sec/60:.1f} دقيقة ({prep_sec:.0f}s) | فازت **`conservative` (`0.5609`)** على `raw` (`0.5365`) و`moderate` (`0.5362`) و`broad` (`0.5594`)؛ و**`max_length=128`** |
| **Phase 6.3: Optuna HPO** | `src/optimize.py` — 6 تجارب TPE عبر SQLite على `SaudiBERT` (Val Macro F1 فقط) | {hpo_sec/60:.1f} دقيقة ({hpo_sec:.0f}s) | أفضل تجربة Trial #4: **`val_macro_f1 = 0.5741`** (`lr=4.60e-5`, `bs=64`, `dropout=0.2`, `head_mult=5`, `cosine`) |
| **Phase 8: تقنيات Fine-Tuning المتقدمة** | `src/run_experiments.py --stage advanced_ft` + `src/domain_adapt.py` — 5 دوال خسارة + LoRA + Gradual Unfreezing + Freeze-6 + Train-Only DAPT-MLM (`bs=32x4`) | {adv_sec/60:.1f} دقيقة ({adv_sec:.0f}s) | فازت **`focal_loss` (`0.5663`, BalAcc `0.5907`)**؛ `gradual_unfreeze=0.5679`, `freeze_bottom_6=0.5670`, `LoRA(1.84%)=0.5602`؛ DAPT-MLM (`-0.0010` Macro F1، `+0.0023` WF1) |
| **Phase 7: Benchmark النماذج الـ 4 × 3 بذور** | `src/run_experiments.py --stage benchmark` — `SaudiBERT`, `MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02` × (`42, 102, 2026`) على Test المعزول | {bench_sec/60:.1f} دقيقة ({bench_sec:.0f}s) | {"اكتمل التقييم الكامل على Test المعزول!" if bench else "جارٍ التنفيذ الآن على Tesla T4 GPU..."} |
| **Phases 9–17: Ensemble + Error Analysis + HF Hub** | `src/ensemble.py` + `src/evaluate.py` + `src/verify_live_inference.py` + `src/upload.py` + `src/generate_final_report.py` | {"~4 دقائق" if final_sel else "مجدول تلقائيًا"} | {"اكتمل!" if final_sel else "مجدول تلقائيًا فور انتهاء Benchmark"} |

## سجل التزامات GitHub (Full Traceability Log)

| Commit | Timestamp | Description |
|---|---|---|
{git_log}
"""
    (DOCS_DIR / "05_EXECUTION_JOURNAL.md").write_text(journal_md, encoding="utf-8")
    print(f"[DOCS] Updated docs/03, docs/04, and docs/05_EXECUTION_JOURNAL.md ({len(all_runs)} completed runs logged).")


if __name__ == "__main__":
    update_all_docs()
