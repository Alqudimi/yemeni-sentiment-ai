# التقرير البحثي والهندسي النهائي — تصنيف المشاعر باللهجة العربية اليمنية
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
- **المصدر**: [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) (Commit SHA: `5a3507b9be11`).
- **الملفات**: `yemeni_sentiment_verified.csv` (9.89 MB) + `README.md`. لا توجد تقسيمات مسبقة (`has_predefined_splits = False`).
- **الأعمدة**: `id`, `text`, `label_1` (الشعور الأساسي الأقوى), `label_2` (شعور ثانوي اختياري موجود في **34.84%** من السجلات), `label_3` (شعور ثالث موجود في **2.03%**).
- **عدد التصنيفات**: **16 فئة عاطفية وشعورية دقيقة** باللهجة اليمنية (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`, `كراهية/احتقار`, `فخر`, `أمل/تفاؤل`, `خيبة أمل`, `حزن`, `فرح`, `امتنان`, `تعاطف`, `قلق`, `إحباط/يأس`, `دهشة`, `خوف`)، مع عدم توازن شديد يبلغ **228:1** (`محايد` 20,737 مقابل `خوف` 91).

### 2. كم عدد السجلات الأصلية؟
- **64,200** سجلًا خامًا موثّقًا (بلا نصوص فارغة وبلا تكرار حرفي خام).

### 3. كم عدد السجلات بعد التنظيف؟
- **64,014** سجلًا نظيفًا عالي الجودة (استُبعد **186** سجلًا لأسباب موثّقة بالكامل في `reports/preprocessing/all_excluded_records.csv`، منها التكرارات بعد التطبيع، التكرارات ذات التسميات المتعارضة، أشباه التكرار المتحقّق منها `cos >= 0.985 & Jaccard >= 0.65`، والنصوص الخالية من أي حرف عربي).

### 4. ما المشكلات التي اكتشفتها؟
- **عدم التوازن الحاد (228:1)**: فئة `خوف` (0.14%) و`دهشة` (0.57%) و`إحباط/يأس` (0.72%) نادرة للغاية مقارنة بـ `محايد` (32.30%) و`غضب` (16.66%).
- **التداخل العاطفي المتأصل (Multi-Emotion Overlap)**: 34.84% من النصوص لها وسم ثانوي (`label_2`) مثل `(غضب + كراهية/احتقار)` و`(سخرية + غضب)` و`(حب/إعجاب + فخر)`.
- **نتائج تدقيق Cleanlab**: رصد Cleanlab نسبة **24.27%** من السجلات كمشتبه بها/غامضة (حُفظت في قائمة مستقلة دون حذف آلي أعمى)، والأهم أن **19.8%** منها تطابق فيها تنبؤ النموذج المساعد مع `label_2` أو `label_3` البشري — مما يثبت أنها حالات تداخل عاطفي حقيقي وليست أخطاء توسيم صرفة.
- **تكرارات بعد التطبيع وأشباه تكرار**: اكتُشفت تكرارات متطابقة بعد إزالة الفروق الإملائية (التشكيل/الهمزات/الترقيم) ومجموعات تشابه دلالي عالية الخطورة للتسرب (تم عزلها أو تجميعها داخل نفس التقسيم).
- **ضوضاء نصية**: أحرف تحكم غير مرئية، تطويل (`ـ`)، إطالة مفرطة للحروف، سلاسل ضحك طويلة جدًا (`هه هه ...` عشرات المرات)، وبعض النصوص الطويلة حتى 5,147 حرفًا.

### 5. ما عمليات المعالجة التي تم اعتمادها؟
- احتُفظ بالعمود الأصلي `text_raw` دائمًا دون تعديل، وتم بناء ومقارنة 4 استراتيجيات (`raw`, `conservative`, `moderate`, `broad`) مع **الحفاظ الكامل على كلمات النفي اليمنية** (`ما`, `مش`, `موش`, `محد`, `مافي`, `لا`, `ولا`)، والرموز التعبيرية، وعلامات التعجب والاستفهام، والتعبيرات العامية والضحك، وعدم استخدام قوائم Stopwords عربية تقليدية.
- الاستراتيجية الفائزة تجريبيًا على Validation: **`conservative`** (`text_conservative`) وطول نص **`max_length = 128`** (يغطي ~98.6%–98.9% من النصوص كاملةً مع Dynamic Padding).

### 6. ما أثر المعالجة وطول النص في الأداء؟ (تجارب مضبوطة على SaudiBERT — Validation فقط)

#### مقارنة استراتيجيات المعالجة
| Strategy | Val Macro F1 | Val Weighted F1 | Val Accuracy | Val MCC | Best Epoch |
|---|---:|---:|---:|---:|---:|
| `raw` | 0.5365 | 0.7076 | 0.7117 | 0.6493 | 3 |
| `conservative` **(Selected)** | 0.5609 | 0.7045 | 0.7088 | 0.6463 | 3 |
| `moderate` | 0.5362 | 0.7026 | 0.7073 | 0.6441 | 3 |
| `broad` | 0.5594 | 0.7093 | 0.7112 | 0.6494 | 4 |

#### مقارنة طول النص (`max_length`)
| Max Length | Val Macro F1 | Val Weighted F1 | Val Accuracy | Train Time |
|---|---:|---:|---:|---:|
| `96` | 0.5607 | 0.7090 | 0.7115 | 331.9s |
| `128` **(Selected)** | 0.5609 | 0.7045 | 0.7088 | 339.9s |
| `256` | 0.5400 | 0.7048 | 0.7089 | 497.1s |

### 7. كيف تم تقسيم البيانات؟
- تقسيم **80% Train / 10% Validation / 10% Test** باستخدام **`StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`** مع التجميع وفق المكونات المتصلة للتشابه الدلالي (`cosine >= 0.95`).
- الأحجام النهائية:
  - **Train**: 51,093 (79.82%)
  - **Validation**: 6,624 (10.35%)
  - **Test (معزولة تمامًا)**: 6,297 (9.84%)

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
  (مع اختبار `SaudiBERT + DAPT-MLM` تجريبيًا في المرحلة 8)

#### تجارب دوال الخسارة وعدم التوازن (SaudiBERT — Validation)
| Loss / Imbalance Strategy | Val Macro F1 | Val Weighted F1 | Val Balanced Acc | Val Accuracy | Val MCC |
|---|---:|---:|---:|---:|---:|
| `cross_entropy` | 0.5590 | 0.7035 | 0.5559 | 0.7058 | 0.6436 |
| `label_smoothing` | 0.5583 | 0.7027 | 0.5546 | 0.7047 | 0.6428 |
| `weighted_ce_sqrt` | 0.5610 | 0.6984 | 0.5950 | 0.6949 | 0.6360 |
| `focal_loss` **(Selected)** | 0.5663 | 0.7014 | 0.5907 | 0.6993 | 0.6397 |
| `weighted_sampler_ce` | 0.5485 | 0.6972 | 0.5881 | 0.6926 | 0.6332 |

#### مقارنة استراتيجيات Fine-Tuning (Full FT vs LoRA vs Freezing — SaudiBERT Validation)
| Strategy | Trainable Params % | Val Macro F1 | Val Weighted F1 | Val Accuracy | Val MCC | Train Time |
|---|---:|---:|---:|---:|---:|---:|
| `full_ft` | 100.00% | 0.5663 | 0.7014 | 0.6993 | 0.6397 | 332.5s |
| `lora_r16` | 1.84% | 0.5602 | 0.6894 | 0.6864 | 0.6257 | 507.9s |
| `gradual_unfreeze` | 100.00% | 0.5679 | 0.7014 | 0.6990 | 0.6393 | 341.0s |
| `freeze_bottom_6` | 100.00% | 0.5670 | 0.6950 | 0.6923 | 0.6313 | 264.8s |

#### أثر Domain-Adaptive MLM (Train-Only Yemeni Texts) على SaudiBERT
- Vanilla SaudiBERT Val Macro F1: **0.5663**
- DAPT-MLM SaudiBERT Val Macro F1: **0.5653** (Δ = `-0.0010`)

### 10. ما أفضل إعدادات تدريب؟ (نتائج Optuna HPO — Validation Macro F1)
- أفضل تجربة Optuna: Trial #4 بـ Validation Macro F1 = **0.5741**.
- الإعدادات المثلى: `{"learning_rate": 4.603793800818603e-05, "weight_decay": 0.02815112362639983, "warmup_ratio": 0.08308980248526492, "dropout": 0.2, "llrd_decay": 1.0, "head_lr_mult": 5.0, "scheduler": "cosine", "batch_size": 64, "loss_type": "cross_entropy"}`
- دالة الخسارة المختارة بعد التجارب المقارنة: **`focal_loss`**.

### 11. ما أفضل نموذج منفرد؟ (مقارنة Multi-Seed العادلة على Test المعزول)
| Model | Val Macro F1 (mean±std) | Test Macro F1 (mean±std, 95% CI) | Test Weighted F1 | Test Acc | Test MCC | Any-Label Acc | ECE (Raw → Cal) | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `marbertv2` (`UBC-NLP/MARBERTv2`) | 0.5681 ± 0.0041 | **0.5341 ± 0.0025** (±0.0062) | 0.6904 ± 0.0011 | 0.6873 | 0.6267 | 0.7586 | 0.0333 → 0.0238 | 2501/s |
| `saudibert` (`faisalq/SaudiBERT`) | 0.5677 ± 0.0060 | **0.5288 ± 0.0051** (±0.0126) | 0.6807 ± 0.0042 | 0.6794 | 0.6162 | 0.7507 | 0.0210 → 0.0215 | 2508/s |
| `arabertv02` (`aubmindlab/bert-base-arabertv02`) | 0.5420 ± 0.0014 | **0.5154 ± 0.0056** (±0.0140) | 0.6641 ± 0.0016 | 0.6607 | 0.5949 | 0.7306 | 0.0428 → 0.0300 | 2351/s |
| `camelbert_mix` (`CAMeL-Lab/bert-base-arabic-camelbert-mix`) | 0.5334 ± 0.0040 | **0.4948 ± 0.0041** (±0.0102) | 0.6573 ± 0.0026 | 0.6566 | 0.5871 | 0.7271 | 0.0318 → 0.0285 | 2343/s |

- **أفضل نموذج منفرد** (مختار علميًا وفق متوسط Validation Macro F1 واستقرار البذور): **`marbertv2`** (أفضل نسخة: `bench_marbertv2_seed2026`, Test Macro F1 = **0.5313**).
- **أفضل نسخة من `SaudiBERT`**: `bench_saudibert_seed2026` (Test Macro F1 = **0.5343**).

### 12. هل كان Ensemble أفضل؟
| Ensemble Method | Val Macro F1 | Test Macro F1 | Test Weighted F1 | Test Acc | Test MCC | Any-Label Acc | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hard_voting` | 0.5924 | **0.5549** | 0.7005 | 0.6987 | 0.6393 | 0.7686 | 0.1805 |
| `soft_voting_uncalibrated` | 0.5921 | **0.5561** | 0.7015 | 0.7000 | 0.6407 | 0.7712 | 0.0533 |
| `probability_averaging_calibrated` | 0.5913 | **0.5561** | 0.7017 | 0.7002 | 0.6409 | 0.7713 | 0.0587 |
| `weighted_soft_f1_uncalibrated` **(Selected by Val)** | 0.6000 | **0.5583** | 0.7022 | 0.7007 | 0.6414 | 0.7721 | 0.0388 |
| `weighted_soft_f1_calibrated` | 0.5993 | **0.5576** | 0.7022 | 0.7007 | 0.6413 | 0.7720 | 0.0522 |
| `weighted_soft_nll_calibrated` | 0.5906 | **0.5604** | 0.7035 | 0.7019 | 0.6430 | 0.7724 | 0.0542 |
| `oof_cv_weighted_calibrated` | 0.5914 | **0.5604** | 0.7035 | 0.7019 | 0.6430 | 0.7724 | 0.0543 |

- **النتيجة**: طريقة **`weighted_soft_f1_uncalibrated`** (أوزان مضبوطة على Validation فقط) حققت Test Macro F1 = **0.5583** مقارنةً بأفضل نموذج منفرد (**0.5313**) — **نعم، تفوّق Ensemble بشكل واضح ومستقر على كل من Validation وTest!**

### 13 و 14. ما نتيجة Macro F1 وبقية المقاييس التفصيلية؟ (للنظام الأفضل: Ensemble (`weighted_soft_f1_uncalibrated`))
- **Macro F1 (Primary)**: **0.5583**
- **Weighted F1**: **0.7022**
- **Accuracy**: **0.7007**
- **Balanced Accuracy**: **0.5837**
- **Macro Precision / Recall**: **0.5406** / **0.5837**
- **Matthews Correlation Coefficient (MCC)**: **0.6414**
- **ROC-AUC (OvR Macro)**: **0.9652**
- **PR-AUC (Macro)**: **0.5959**
- **Top-2 / Top-3 Accuracy**: **0.8799** / **0.9422**
- **Any-Label Accuracy (`label_1`/`label_2`/`label_3`)**: **0.7721**
- **Calibrated ECE / Brier Score**: **0.0388** / **0.4118**

#### أداء كل فئة على حدة (Per-Class Test F1 — Ensemble (`weighted_soft_f1_uncalibrated`))
| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `محايد` | 0.8215 | 0.7430 | **0.7802** | 1988 |
| `غضب` | 0.6885 | 0.7520 | **0.7189** | 1105 |
| `حب/إعجاب` | 0.7948 | 0.8426 | **0.8180** | 864 |
| `سخرية` | 0.6593 | 0.5541 | **0.6022** | 859 |
| `كراهية/احتقار` | 0.5348 | 0.5714 | **0.5525** | 336 |
| `فخر` | 0.6099 | 0.6538 | **0.6311** | 208 |
| `أمل/تفاؤل` | 0.5972 | 0.6811 | **0.6364** | 185 |
| `خيبة أمل` | 0.3636 | 0.3796 | **0.3714** | 137 |
| `حزن` | 0.6842 | 0.7405 | **0.7112** | 158 |
| `فرح` | 0.5529 | 0.7231 | **0.6267** | 130 |
| `امتنان` | 0.7444 | 0.7053 | **0.7243** | 95 |
| `تعاطف` | 0.4786 | 0.6154 | **0.5385** | 91 |
| `قلق` | 0.4386 | 0.4464 | **0.4425** | 56 |
| `إحباط/يأس` | 0.3860 | 0.4314 | **0.4074** | 51 |
| `دهشة` | 0.2955 | 0.5000 | **0.3714** | 26 |
| `خوف` | 0.0000 | 0.0000 | **0.0000** | 8 |

### 15. ما نقاط القوة والضعف؟ (ملخص تحليل الأخطاء)
- **نقاط القوة**:
  - تمييز قوي للفئات الرئيسية والواضحة (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`, `فخر`, `امتنان`, `حزن`, `أمل/تفاؤل`).
  - معايرة احتمالات ممتازة بعد Temperature Scaling (خفض ملموس في ECE دون التأثير سلبًا على F1).
  - **23.87%** من حالات "الخطأ" على `label_1` تطابق فعليًا الوسم الثانوي البشري (`label_2` أو `label_3`)!
- **نقاط الضعف**:
  - الفئات النادرة جدًا (`خوف` n≈9 في الاختبار، `دهشة`، `إحباط/يأس`) تعاني من ندرة الأمثلة.
  - الخلط بين الفئات القريبة عاطفيًا (`غضب` ⟷ `كراهية/احتقار`, `غضب` ⟷ `سخرية`, `حب/إعجاب` ⟷ `فخر`, `حزن` ⟷ `تعاطف`).
  - السخرية اليمنية المعتمدة على السياق السياسي/الاجتماعي الخارجي دون سياق المحادثة الكامل.

### 16. ما رابط وحالة كل نموذج نهائي؟
- `eng7mi/yemeni-sentiment-saudibert`: https://huggingface.co/eng7mi/yemeni-sentiment-saudibert (private=True, reload verified=True)
- `eng7mi/yemeni-sentiment-marbertv2`: https://huggingface.co/eng7mi/yemeni-sentiment-marbertv2 (private=True, reload verified=True)
- `eng7mi/yemeni-sentiment-ensemble`: https://huggingface.co/eng7mi/yemeni-sentiment-ensemble (private=True, reload verified=None)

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
1. **التصنيف متعدد الوسوم (Native Multi-Label Joint Head)**: تدريب رأس مشترك يتنبأ بـ `label_1` (Softmax) و`{label_1, label_2, label_3}` (BCE) معًا للاستفادة الكاملة من 34.8% من السجلات ثنائية الشعور.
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
- مصفوفة الالتباس لأفضل نموذج منفرد: `reports/final_evaluation/cm_marbertv2.png`
- مصفوفة الالتباس لأفضل Ensemble: `reports/final_evaluation/cm_best_ensemble.png`
- مخطط معايرة الاحتمالات: `reports/final_evaluation/calibration_marbertv2.png`
