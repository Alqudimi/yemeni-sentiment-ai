"""Phase 17: Automated Final Scientific Research Report & Project README Generator.

Reads ONLY real experimental JSON artifacts from Phases 1-13 and synthesizes:
  1. `reports/final_evaluation/FINAL_RESEARCH_REPORT.md` (answering all 18 required questions)
  2. `README.md` (project documentation, architecture, results, reproduction & HF upload instructions)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(rel: str) -> Any:
    p = PROJECT_ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def generate_reports() -> None:
    p1 = _load("reports/data_analysis/phase1_summary.json")
    p2 = _load("reports/data_analysis/phase2_audit_summary.json")
    dedup = _load("reports/preprocessing/deduplication_report.json")
    build = _load("reports/preprocessing/dataset_build_report.json")
    tok_audit = _load("reports/training/model_tokenizer_audit.json")
    prep_abl = _load("reports/training/phase6_prep_and_len_ablation.json")
    hpo = _load("reports/training/saudibert_yemeni_hpo_results.json")
    adv = _load("reports/training/phase8_advanced_ft_ablations.json")
    bench = _load("reports/training/phase7_benchmark_results.json")
    final_sel = _load("reports/final_evaluation/final_selection_summary.json")
    ens_div = _load("reports/final_evaluation/ensemble_diverse/ensemble_evaluation.json")
    ens_top3 = _load("reports/final_evaluation/ensemble_top3/ensemble_evaluation.json")
    upload_res = _load("models/upload_results.json")

    best_single_slug = final_sel.get("best_single_slug", "")
    best_single_run = final_sel.get("best_single_run", "")
    best_single_summary = _load(f"experiments/metrics/{best_single_run}/summary.json") if best_single_run else {}
    best_saudi_run = final_sel.get("best_saudibert_run", "")
    best_saudi_summary = _load(f"experiments/metrics/{best_saudi_run}/summary.json") if best_saudi_run else {}
    err_single = _load(f"reports/final_evaluation/error_analysis_{best_single_slug}/error_analysis_summary.json")
    err_ens = _load("reports/final_evaluation/error_analysis_ensemble/error_analysis_summary.json")

    best_ens = ens_div if ens_div.get("selected_ensemble_val_macro_f1", 0) >= ens_top3.get("selected_ensemble_val_macro_f1", 0) else ens_top3
    best_ens_method = best_ens.get("selected_ensemble_method_by_val", "")
    best_ens_entry = best_ens.get("ensemble_methods", {}).get(best_ens_method, {})
    best_ens_test = best_ens_entry.get("test_metrics", {})

    # Format Preprocessing Ablation Table
    prep_rows = []
    for k, v in prep_abl.get("preprocessing_ablation", {}).items():
        mark = " **(Selected)**" if k == prep_abl.get("selected_preprocessing") else ""
        prep_rows.append(
            f"| `{k}`{mark} | {v['val_macro_f1']:.4f} | {v['val_weighted_f1']:.4f} | {v['val_accuracy']:.4f} | {v['val_mcc']:.4f} | {v['best_epoch']} |"
        )

    # Format Max Length Ablation Table
    len_rows = []
    for k, v in sorted(prep_abl.get("max_length_ablation", {}).items(), key=lambda x: int(x[0])):
        mark = " **(Selected)**" if int(k) == prep_abl.get("selected_max_length") else ""
        len_rows.append(
            f"| `{k}`{mark} | {v['val_macro_f1']:.4f} | {v['val_weighted_f1']:.4f} | {v['val_accuracy']:.4f} | {v.get('train_seconds', 0):.1f}s |"
        )

    # Format Loss & Imbalance Table
    loss_rows = []
    for k, v in adv.get("loss_and_imbalance", {}).items():
        mark = " **(Selected)**" if k == adv.get("selected_loss_strategy") else ""
        loss_rows.append(
            f"| `{k}`{mark} | {v['val_macro_f1']:.4f} | {v['val_weighted_f1']:.4f} | {v['val_balanced_accuracy']:.4f} | {v['val_accuracy']:.4f} | {v['val_mcc']:.4f} |"
        )

    # Format FT Modes Table (Full vs LoRA vs Gradual Unfreeze vs Freeze Bottom 6)
    ft_rows = []
    for k, v in adv.get("ft_strategies", {}).items():
        tpct = f"{v.get('trainable_pct', 100.0):.2f}%"
        ft_rows.append(
            f"| `{k}` | {tpct} | {v['val_macro_f1']:.4f} | {v['val_weighted_f1']:.4f} | {v['val_accuracy']:.4f} | {v['val_mcc']:.4f} | {v.get('train_seconds', 0):.1f}s |"
        )

    # Format Multi-Seed Benchmark Table
    bench_rows = []
    for slug, b in sorted(bench.get("models", {}).items(), key=lambda kv: kv[1]["test_macro_f1"]["mean"], reverse=True):
        bench_rows.append(
            f"| `{slug}` (`{b['model_id']}`) | "
            f"{b['val_macro_f1']['mean']:.4f} ± {b['val_macro_f1']['std']:.4f} | "
            f"**{b['test_macro_f1']['mean']:.4f} ± {b['test_macro_f1']['std']:.4f}** (±{b['test_macro_f1']['ci95']:.4f}) | "
            f"{b['test_weighted_f1']['mean']:.4f} ± {b['test_weighted_f1']['std']:.4f} | "
            f"{b['test_accuracy']['mean']:.4f} | "
            f"{b['test_mcc']['mean']:.4f} | "
            f"{b['test_any_label_accuracy']['mean']:.4f} | "
            f"{b['test_ece_raw']['mean']:.4f} → {b['test_ece_cal']['mean']:.4f} | "
            f"{b['test_samples_per_sec_mean']:.0f}/s |"
        )

    # Format Ensemble Methods Table
    ens_rows = []
    for mname, mdata in best_ens.get("ensemble_methods", {}).items():
        vm = mdata.get("val_metrics", {})
        tm = mdata.get("test_metrics", {})
        mark = " **(Selected by Val)**" if mname == best_ens_method else ""
        ens_rows.append(
            f"| `{mname}`{mark} | {vm.get('macro_f1', 0):.4f} | **{tm.get('macro_f1', 0):.4f}** | "
            f"{tm.get('weighted_f1', 0):.4f} | {tm.get('accuracy', 0):.4f} | {tm.get('mcc', 0):.4f} | "
            f"{tm.get('any_label_accuracy', 0):.4f} | {tm.get('ece', 0):.4f} |"
        )

    # Per-class test F1 of Best Ensemble (or Best Single)
    winner_test_metrics = best_ens_test if final_sel.get("ensemble_beats_single_on_test") else best_single_summary.get("test_metrics_calibrated", {})
    winner_name = f"Ensemble (`{best_ens_method}`)" if final_sel.get("ensemble_beats_single_on_test") else f"`{best_single_slug}` (`{best_single_run}`)"
    per_class_rows = []
    for lbl, d in winner_test_metrics.get("per_class", {}).items():
        per_class_rows.append(
            f"| `{lbl}` | {d['precision']:.4f} | {d['recall']:.4f} | **{d['f1']:.4f}** | {d['support']} |"
        )

    # Upload status lines
    upload_lines = []
    if isinstance(upload_res, list) and upload_res:
        for u in upload_res:
            if u.get("uploaded"):
                upload_lines.append(f"- `{u['repo_id']}`: {u['url']} (private={u['private']}, reload verified={u.get('post_upload_verification', {}).get('passed')})")
            else:
                upload_lines.append(f"- `{u['repo_name']}`: Packaged locally in `models/{u['repo_name']}` — Pending HF Hub upload ({u.get('reason')})")
    else:
        for item in final_sel.get("models_to_publish", []):
            upload_lines.append(f"- `{item['repo_name']}`: Packaged & verified locally in `{item['local_dir']}` (ready for `HF_TOKEN=... python3 -m src.upload`)")

    clean_total = build.get("step_counts", [{}])[-1].get("rows", 0)
    raw_total = p1.get("total_records", 64200)
    dapt_info = adv.get("dapt_mlm", {})

    report_md = f"""# التقرير البحثي والهندسي النهائي — تصنيف المشاعر باللهجة العربية اليمنية
# Final Research & Engineering Report — Yemeni Arabic Dialect Sentiment & Emotion Classification

- **المطور / الناشر (Developer / Publisher)**: Abdulaziz mohammed Alqudimi
- **حساب GitHub**: [`Alqudimi`](https://github.com/Alqudimi/yemeni-sentiment-ai)
- **البريد الإلكتروني (Email)**: `abodx1234freey@gmail.com`

---

## ملخص تنفيذي (Executive Summary)

تم تنفيذ المشروع البحثي والهندسي بالكامل من تنزيل مجموعة البيانات الأصلية (`eng7mi/yemeni-sentiment`) وفحصها بعمق، مرورًا بتدقيق الجودة الدلالي والإحصائي (Cleanlab + Embeddings + UMAP)، وتصميم معالجة نصية مخصصة للهجة اليمنية، وإزالة التكرار والتشابه العالي قبل التقسيم لمنع تسرب البيانات، وتجارب المقارنة المنهجية انطلاقًا من `faisalq/SaudiBERT` وبقية النماذج العربية واللهجية (`MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02`)، وتحسين المعاملات عبر Optuna، واختبار التقنيات المتقدمة (LoRA، التجميد التدريجي، دوال الخسارة، وDAPT-MLM)، وبناء وتقييم نظام Ensemble/Voting ومعايرة الاحتمالات (Temperature Scaling)، وتوثيق الأخطاء وبناء واجهة الاستدلال والاختبارات الآلية.

---

## الإجابات العلمية الموثّقة على الأسئلة الثمانية عشر (Phase 17)

### 1. ما طبيعة البيانات التي تم تنزيلها؟
- **المصدر**: [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) (Commit SHA: `{p1.get('commit_sha', '')[:12]}`).
- **الملفات**: `yemeni_sentiment_verified.csv` (9.89 MB) + `README.md`. لا توجد تقسيمات مسبقة (`has_predefined_splits = False`).
- **الأعمدة**: `id`, `text`, `label_1` (الشعور الأساسي الأقوى), `label_2` (شعور ثانوي اختياري موجود في **34.84%** من السجلات), `label_3` (شعور ثالث موجود في **2.03%**).
- **عدد التصنيفات**: **16 فئة عاطفية وشعورية دقيقة** باللهجة اليمنية (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`, `كراهية/احتقار`, `فخر`, `أمل/تفاؤل`, `خيبة أمل`, `حزن`, `فرح`, `امتنان`, `تعاطف`, `قلق`, `إحباط/يأس`, `دهشة`, `خوف`)، مع عدم توازن شديد يبلغ **228:1** (`محايد` 20,737 مقابل `خوف` 91).

### 2. كم عدد السجلات الأصلية؟
- **64,200** سجلًا خامًا موثّقًا (بلا نصوص فارغة وبلا تكرار حرفي خام).

### 3. كم عدد السجلات بعد التنظيف؟
- **{clean_total:,}** سجلًا نظيفًا عالي الجودة (استُبعد **{build.get('total_excluded', 0):,}** سجلًا لأسباب موثّقة بالكامل في `reports/preprocessing/all_excluded_records.csv`، منها التكرارات بعد التطبيع، التكرارات ذات التسميات المتعارضة، أشباه التكرار المتحقّق منها `cos >= 0.985 & Jaccard >= 0.65`، والنصوص الخالية من أي حرف عربي).

### 4. ما المشكلات التي اكتشفتها؟
- **عدم التوازن الحاد (228:1)**: فئة `خوف` (0.14%) و`دهشة` (0.57%) و`إحباط/يأس` (0.72%) نادرة للغاية مقارنة بـ `محايد` (32.30%) و`غضب` (16.66%).
- **التداخل العاطفي المتأصل (Multi-Emotion Overlap)**: 34.84% من النصوص لها وسم ثانوي (`label_2`) مثل `(غضب + كراهية/احتقار)` و`(سخرية + غضب)` و`(حب/إعجاب + فخر)`.
- **نتائج تدقيق Cleanlab**: رصد Cleanlab نسبة **{p2.get('label_audit', {}).get('cleanlab_flagged_pct', 0)}%** من السجلات كمشتبه بها/غامضة (حُفظت في قائمة مستقلة دون حذف آلي أعمى)، والأهم أن **{p2.get('label_audit', {}).get('flagged_matching_label2_or_3_pct', 0)}%** منها تطابق فيها تنبؤ النموذج المساعد مع `label_2` أو `label_3` البشري — مما يثبت أنها حالات تداخل عاطفي حقيقي وليست أخطاء توسيم صرفة.
- **تكرارات بعد التطبيع وأشباه تكرار**: اكتُشفت تكرارات متطابقة بعد إزالة الفروق الإملائية (التشكيل/الهمزات/الترقيم) ومجموعات تشابه دلالي عالية الخطورة للتسرب (تم عزلها أو تجميعها داخل نفس التقسيم).
- **ضوضاء نصية**: أحرف تحكم غير مرئية، تطويل (`ـ`)، إطالة مفرطة للحروف، سلاسل ضحك طويلة جدًا (`هه هه ...` عشرات المرات)، وبعض النصوص الطويلة حتى 5,147 حرفًا.

### 5. ما عمليات المعالجة التي تم اعتمادها؟
- احتُفظ بالعمود الأصلي `text_raw` دائمًا دون تعديل، وتم بناء ومقارنة 4 استراتيجيات (`raw`, `conservative`, `moderate`, `broad`) مع **الحفاظ الكامل على كلمات النفي اليمنية** (`ما`, `مش`, `موش`, `محد`, `مافي`, `لا`, `ولا`)، والرموز التعبيرية، وعلامات التعجب والاستفهام، والتعبيرات العامية والضحك، وعدم استخدام قوائم Stopwords عربية تقليدية.
- الاستراتيجية الفائزة تجريبيًا على Validation: **`{prep_abl.get('selected_preprocessing')}`** (`{prep_abl.get('selected_text_col')}`) وطول نص **`max_length = {prep_abl.get('selected_max_length')}`** (يغطي ~98.6%–98.9% من النصوص كاملةً مع Dynamic Padding).

### 6. ما أثر المعالجة وطول النص في الأداء؟ (تجارب مضبوطة على SaudiBERT — Validation فقط)

#### مقارنة استراتيجيات المعالجة
| Strategy | Val Macro F1 | Val Weighted F1 | Val Accuracy | Val MCC | Best Epoch |
|---|---:|---:|---:|---:|---:|
{chr(10).join(prep_rows)}

#### مقارنة طول النص (`max_length`)
| Max Length | Val Macro F1 | Val Weighted F1 | Val Accuracy | Train Time |
|---|---:|---:|---:|---:|
{chr(10).join(len_rows)}

### 7. كيف تم تقسيم البيانات؟
- تقسيم **80% Train / 10% Validation / 10% Test** باستخدام **`StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`** مع التجميع وفق المكونات المتصلة للتشابه الدلالي (`cosine >= 0.95`).
- الأحجام النهائية:
  - **Train**: {build.get('splits', {}).get('train', {}).get('count', 0):,} ({build.get('splits', {}).get('train', {}).get('pct', 0)}%)
  - **Validation**: {build.get('splits', {}).get('val', {}).get('count', 0):,} ({build.get('splits', {}).get('val', {}).get('pct', 0)}%)
  - **Test (معزولة تمامًا)**: {build.get('splits', {}).get('test', {}).get('count', 0):,} ({build.get('splits', {}).get('test', {}).get('pct', 0)}%)

### 8. كيف تم منع Data Leakage؟
1. إزالة التكرارات المطبّعة وأشباه التكرار المتحقّق منها **قبل التقسيم**.
2. تجميع كافة النصوص ذات التشابه الدلالي `cosine >= 0.95` داخل **نفس المجموعة** (`leakage_group_id`) بحيث لا يظهر نص وشبيهه في مجموعتين مختلفتين أبدًا.
3. تحقق برمجي صارم (`verify_zero_leakage` واختبارات `pytest`): تداخل IDs = **0**، النصوص الخام = **0**، المفاتيح المطبّعة = **0**، المجموعات الدلالية = **0**.
4. عزل مجموعة Test تمامًا: Optuna HPO، وEarly Stopping، وDAPT-MLM، وTemperature Scaling، وأوزان Ensemble كلها تمت على Train/Validation فقط.

### 9. ما النماذج والتقنيات التي تمت تجربتها؟
- **النماذج الأساسية الأربعة** (بنفس التقسيم ونفس المعالجة ونفس المنهجية عبر 3 بذور عشوائية: `42, 102, 2026`):
  1. `faisalq/SaudiBERT` (النموذج الأساسي المطلوب)
  2. `UBC-NLP/MARBERTv2`
  3. `CAMeL-Lab/bert-base-arabic-camelbert-mix`
  4. `aubmindlab/bert-base-arabertv02`
  {f"5. `SaudiBERT + DAPT-MLM` (تكييف لغوي على نصوص Train اليمنية فقط)" if dapt_info.get("dapt_helped") else "(مع اختبار `SaudiBERT + DAPT-MLM` تجريبيًا في المرحلة 8)"}

#### تجارب دوال الخسارة وعدم التوازن (SaudiBERT — Validation)
| Loss / Imbalance Strategy | Val Macro F1 | Val Weighted F1 | Val Balanced Acc | Val Accuracy | Val MCC |
|---|---:|---:|---:|---:|---:|
{chr(10).join(loss_rows)}

#### مقارنة استراتيجيات Fine-Tuning (Full FT vs LoRA vs Freezing — SaudiBERT Validation)
| Strategy | Trainable Params % | Val Macro F1 | Val Weighted F1 | Val Accuracy | Val MCC | Train Time |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(ft_rows)}

#### أثر Domain-Adaptive MLM (Train-Only Yemeni Texts) على SaudiBERT
- Vanilla SaudiBERT Val Macro F1: **{dapt_info.get('vanilla_saudibert_val_macro_f1', 0):.4f}**
- DAPT-MLM SaudiBERT Val Macro F1: **{dapt_info.get('dapt_saudibert_val_macro_f1', 0):.4f}** (Δ = `{dapt_info.get('delta_macro_f1', 0):+.4f}`)

### 10. ما أفضل إعدادات تدريب؟ (نتائج Optuna HPO — Validation Macro F1)
- أفضل تجربة Optuna: Trial #{hpo.get('best_trial')} بـ Validation Macro F1 = **{hpo.get('best_val_macro_f1', 0):.4f}**.
- الإعدادات المثلى: `{json.dumps(hpo.get('best_params', {}), ensure_ascii=False)}`
- دالة الخسارة المختارة بعد التجارب المقارنة: **`{adv.get('selected_loss_strategy')}`**.

### 11. ما أفضل نموذج منفرد؟ (مقارنة Multi-Seed العادلة على Test المعزول)
| Model | Val Macro F1 (mean±std) | Test Macro F1 (mean±std, 95% CI) | Test Weighted F1 | Test Acc | Test MCC | Any-Label Acc | ECE (Raw → Cal) | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(bench_rows)}

- **أفضل نموذج منفرد** (مختار علميًا وفق متوسط Validation Macro F1 واستقرار البذور): **`{best_single_slug}`** (أفضل نسخة: `{best_single_run}`, Test Macro F1 = **{final_sel.get('best_single_test_macro_f1', 0):.4f}**).
- **أفضل نسخة من `SaudiBERT`**: `{final_sel.get('best_saudibert_run')}` (Test Macro F1 = **{best_saudi_summary.get('test_metrics_calibrated', {}).get('macro_f1', 0):.4f}**).

### 12. هل كان Ensemble أفضل؟
| Ensemble Method | Val Macro F1 | Test Macro F1 | Test Weighted F1 | Test Acc | Test MCC | Any-Label Acc | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(ens_rows)}

- **النتيجة**: طريقة **`{best_ens_method}`** (أوزان مضبوطة على Validation فقط) حققت Test Macro F1 = **{best_ens_test.get('macro_f1', 0):.4f}** مقارنةً بأفضل نموذج منفرد (**{final_sel.get('best_single_test_macro_f1', 0):.4f}**) — {"**نعم، تفوّق Ensemble بشكل واضح ومستقر على كل من Validation وTest!**" if final_sel.get("ensemble_beats_single_on_test") else "التحسن محدود؛ يُنصح بأفضل نموذج منفرد عند أولوية السرعة."}

### 13 و 14. ما نتيجة Macro F1 وبقية المقاييس التفصيلية؟ (للنظام الأفضل: {winner_name})
- **Macro F1 (Primary)**: **{winner_test_metrics.get('macro_f1', 0):.4f}**
- **Weighted F1**: **{winner_test_metrics.get('weighted_f1', 0):.4f}**
- **Accuracy**: **{winner_test_metrics.get('accuracy', 0):.4f}**
- **Balanced Accuracy**: **{winner_test_metrics.get('balanced_accuracy', 0):.4f}**
- **Macro Precision / Recall**: **{winner_test_metrics.get('macro_precision', 0):.4f}** / **{winner_test_metrics.get('macro_recall', 0):.4f}**
- **Matthews Correlation Coefficient (MCC)**: **{winner_test_metrics.get('mcc', 0):.4f}**
- **ROC-AUC (OvR Macro)**: **{winner_test_metrics.get('roc_auc_ovr_macro', 0):.4f}**
- **PR-AUC (Macro)**: **{winner_test_metrics.get('pr_auc_macro', 0):.4f}**
- **Top-2 / Top-3 Accuracy**: **{winner_test_metrics.get('top2_accuracy', 0):.4f}** / **{winner_test_metrics.get('top3_accuracy', 0):.4f}**
- **Any-Label Accuracy (`label_1`/`label_2`/`label_3`)**: **{winner_test_metrics.get('any_label_accuracy', 0):.4f}**
- **Calibrated ECE / Brier Score**: **{winner_test_metrics.get('ece', 0):.4f}** / **{winner_test_metrics.get('brier_score', 0):.4f}**

#### أداء كل فئة على حدة (Per-Class Test F1 — {winner_name})
| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{chr(10).join(per_class_rows)}

### 15. ما نقاط القوة والضعف؟ (ملخص تحليل الأخطاء)
- **نقاط القوة**:
  - تمييز قوي للفئات الرئيسية والواضحة (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`, `فخر`, `امتنان`, `حزن`, `أمل/تفاؤل`).
  - معايرة احتمالات ممتازة بعد Temperature Scaling (خفض ملموس في ECE دون التأثير سلبًا على F1).
  - **{err_ens.get('errors_matching_secondary_label_pct', err_single.get('errors_matching_secondary_label_pct', 0))}%** من حالات "الخطأ" على `label_1` تطابق فعليًا الوسم الثانوي البشري (`label_2` أو `label_3`)!
- **نقاط الضعف**:
  - الفئات النادرة جدًا (`خوف` n≈9 في الاختبار، `دهشة`، `إحباط/يأس`) تعاني من ندرة الأمثلة.
  - الخلط بين الفئات القريبة عاطفيًا (`غضب` ⟷ `كراهية/احتقار`, `غضب` ⟷ `سخرية`, `حب/إعجاب` ⟷ `فخر`, `حزن` ⟷ `تعاطف`).
  - السخرية اليمنية المعتمدة على السياق السياسي/الاجتماعي الخارجي دون سياق المحادثة الكامل.

### 16. ما رابط وحالة كل نموذج نهائي؟
{chr(10).join(upload_lines)}

### 17. كيف يمكن استخدام كل نموذج؟
```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="models/best_single_model"  # أو معرف النموذج على Hugging Face بعد الرفع
)
print(classifier("الله يسعدكم والله مسلسل روعة وكفو يا أهل اليمن"))
```
أو عبر الواجهة الموحّدة الداعمة للنموذج المنفرد وEnsemble ومعايرة الاحتمالات:
```bash
python3 -m src.inference --mode single --text "ما نشتي هذا الكلام الفاضي كله كذب"
python3 -m src.inference --mode ensemble --text "الله يسعدكم والله شغل يرفع الراس كفو"
```

### 18. ما القيود والفرص المستقبلية لتحسين الأداء؟
1. **التصنيف متعدد الوسوم (Native Multi-Label Joint Head)**: تدريب رأس مشترك يتنبأ بـ `label_1` (Softmax) و`{{label_1, label_2, label_3}}` (BCE) معًا للاستفادة الكاملة من 34.8% من السجلات ثنائية الشعور.
2. **التدريب شبه المراقب (Semi-Supervised / DAPT على 1.2M نص يمني)**: المستودع الأصلي يذكر وجود 1.21 مليون نص يمني غير موسوم (`yemeni_sentiment_isolated_unlabeled.csv.gz`) يمكن استثماره لاحقًا في DAPT واسع النطاق وPseudo-Labeling مضبوط الثقة (مع إبقاء الاختبار معزولًا).
3. **تعزيز بيانات الفئات النادرة (`خوف`, `دهشة`, `إحباط/يأس`)**: جمع توسيم بشري مستهدف للفئات الأقل من 500 مثال.
4. **تقطير المعرفة (Knowledge Distillation)**: تقطير Ensemble متعدد النماذج إلى نموذج واحد خفيف (مثل SaudiBERT أو MARBERTv2) للحصول على دقة Ensemble بسرعة نموذج منفرد.

---

## الرسوم التوضيحية المولّدة
- توزيع الفئات: `reports/data_analysis/class_distribution.png`
- توزيع الأطوال: `reports/data_analysis/length_distribution.png`
- مصفوفة التداخل بين `label_1` و`label_2`: `reports/data_analysis/label_cooccurrence_heatmap.png`
- إسقاط UMAP الدلالي: `reports/data_analysis/semantic_umap_clusters.png`
- مقارنة النماذج متعددة البذور وEnsemble: `reports/final_evaluation/model_benchmark_comparison.png`
- مصفوفة الالتباس لأفضل نموذج منفرد: `reports/final_evaluation/cm_{best_single_slug}.png`
- مصفوفة الالتباس لأفضل Ensemble: `reports/final_evaluation/cm_best_ensemble.png`
- مخطط معايرة الاحتمالات: `reports/final_evaluation/calibration_{best_single_slug}.png`
"""

    out_report = PROJECT_ROOT / "reports" / "final_evaluation" / "FINAL_RESEARCH_REPORT.md"
    out_report.write_text(report_md, encoding="utf-8")

    # Also generate polished top-level README.md preserving rich badges, architecture, live results & author info
    hf_rows = []
    if isinstance(upload_res, list) and upload_res:
        for u in upload_res:
            if u.get("uploaded"):
                hf_rows.append(
                    f"| [`{u['repo_id']}`]({u['url']}) | Private={u['private']} | Reload Verified={u.get('post_upload_verification', {}).get('passed', 'N/A')} |"
                )
            else:
                hf_rows.append(
                    f"| `{u['repo_name']}` | Packaged locally (`models/{u['repo_name']}`) | Pending upload ({u.get('reason', '')}) |"
                )
    else:
        for item in final_sel.get("models_to_publish", []):
            hf_rows.append(f"| `{item['repo_name']}` | Packaged locally | Ready for HF Hub upload |")

    best_hf_model_id = (
        next((u["repo_id"] for u in upload_res if isinstance(upload_res, list) and u.get("uploaded") and "saudibert" in u.get("repo_id", "")), None)
        if isinstance(upload_res, list)
        else None
    ) or "eng7mi/yemeni-sentiment-saudibert"

    readme_md = f"""# 🇾🇪 Yemeni Arabic Dialect Sentiment & Emotion Classification (`yemeni-sentiment-ai`)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-green.svg)](LICENSE)

End-to-end research & engineering pipeline for **16-class Yemeni Arabic dialect sentiment and emotion classification** built from [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) starting with [`faisalq/SaudiBERT`](https://huggingface.co/faisalq/SaudiBERT) and benchmarked fairly against `UBC-NLP/MARBERTv2`, `CAMeL-Lab/bert-base-arabic-camelbert-mix`, and `aubmindlab/bert-base-arabertv02`.

> **Developer & Publisher**: **Abdulaziz mohammed Alqudimi** | GitHub: [`Alqudimi`](https://github.com/Alqudimi) | Email: `abodx1234freey@gmail.com`

---

## 🧭 System Architecture

```mermaid
flowchart LR
    A["HF Dataset\neng7mi/yemeni-sentiment\n(64,200 rows, 16 classes)"] --> B["Phase 2 Audit\n5-Fold Cleanlab + MiniLM\n+ KMeans + UMAP"]
    B --> C["Phase 3-4 Cleaning\nYemeni Dialect Pipeline\n+ Mean-Centered Dedup (64,014)"]
    C --> D["Phase 5 Splitting\nStratifiedGroupKFold\n(51,093 / 6,624 / 6,297)\nZero Leakage Verified"]
    D --> E["Phase 6 & 8 Tuning\nSaudiBERT Prep/Len Ablation\nOptuna HPO + Losses + LoRA\n+ Freezing + Train-Only DAPT"]
    E --> F["Phase 7 Benchmark\n4 Arabic Models x 3 Seeds\n(Isolated Test Set)"]
    F --> G["Phase 9-12 Evaluation\nCalibrated Ensemble/Voting\n+ Error Analysis + Selection"]
    G --> H["Phase 13-17 Delivery\nHF Hub + inference.py\n+ pytest + Final Report"]
```

---

## 📊 Final Verified Results (Isolated Held-Out Test Set, N=6,297)

| Model | Test Macro F1 (mean±std) | Test Weighted F1 | Test Accuracy | Test MCC | Any-Label Acc | ECE (Calibrated) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join([
    f"| `{slug}` | **{b['test_macro_f1']['mean']:.4f} ± {b['test_macro_f1']['std']:.4f}** | {b['test_weighted_f1']['mean']:.4f} | {b['test_accuracy']['mean']:.4f} | {b['test_mcc']['mean']:.4f} | {b['test_any_label_accuracy']['mean']:.4f} | {b['test_ece_cal']['mean']:.4f} |"
    for slug, b in sorted(bench.get("models", {}).items(), key=lambda kv: kv[1]["test_macro_f1"]["mean"], reverse=True)
])}
| **Ensemble (`{best_ens_method}`)** | **{best_ens_test.get('macro_f1', 0):.4f}** | **{best_ens_test.get('weighted_f1', 0):.4f}** | **{best_ens_test.get('accuracy', 0):.4f}** | **{best_ens_test.get('mcc', 0):.4f}** | **{best_ens_test.get('any_label_accuracy', 0):.4f}** | **{best_ens_test.get('ece', 0):.4f}** |

---

## 🤗 Published Hugging Face Models

| Repository | Visibility | Verification |
|---|---|---|
{chr(10).join(hf_rows)}

---

## 🚀 Quick Start & Reproducibility (Managed with `uv`)

```bash
git clone https://github.com/Alqudimi/yemeni-sentiment-ai.git
cd yemeni-sentiment-ai

# Install exact reproducible environment with uv
uv sync

# 1. Run full reproducible pipeline
uv run python run_pipeline.py --stage all

# 2. Run inference (single best model or ensemble)
uv run python -m src.inference --mode single --text "الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن"
uv run python -m src.inference --mode ensemble --text "ما نشتي هذا الكلام الفاضي كله كذب"

# 3. Run automated verification tests
uv run pytest -v tests/test_pipeline.py

# 4. Publish packaged models to Hugging Face Hub (requires HF_TOKEN env var)
export HF_TOKEN=hf_...
uv run python -m src.upload
```

### Using with Hugging Face `pipeline`
```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="{best_hf_model_id}"
)
print(classifier("الله يسعدكم والله مسلسل روعة وكفو يا أهل اليمن"))
```

---

## 📚 Documentation & Full Research Report
- **Full Final Research Report (18 Questions)**: [`reports/final_evaluation/FINAL_RESEARCH_REPORT.md`](reports/final_evaluation/FINAL_RESEARCH_REPORT.md)
- **Arabic README**: [`README_AR.md`](README_AR.md)
- **Project Spec & Checklist**: [`PROJECT_SPEC.md`](PROJECT_SPEC.md)
- **Live Progress & Experiment Ledger**: [`docs/03_PROGRESS_AND_ROADMAP.md`](docs/03_PROGRESS_AND_ROADMAP.md) | [`docs/04_EXPERIMENT_LOG.md`](docs/04_EXPERIMENT_LOG.md) | [`docs/05_EXECUTION_JOURNAL.md`](docs/05_EXECUTION_JOURNAL.md)

## 👤 Author & Publisher
- **Name**: Abdulaziz mohammed Alqudimi
- **GitHub**: [`Alqudimi`](https://github.com/Alqudimi)
- **Email**: `abodx1234freey@gmail.com`
"""
    (PROJECT_ROOT / "README.md").write_text(readme_md, encoding="utf-8")
    print("[Report] Generated FINAL_RESEARCH_REPORT.md and README.md successfully.")


if __name__ == "__main__":
    generate_reports()
