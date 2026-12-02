# 02 — المعمارية والمنهجية والقرارات الهندسية (Architecture & How Everything Was Done)

## 1. هيكل المشروع
```text
yemeni-sentiment-ai/
├── docs/                           # التوثيق الحي (المهمة، المعمارية، التقدم، سجل التجارب)
├── configs/                        # إعدادات YAML للبيانات والمعالجة والتدريب والتقييم
├── data/
│   ├── raw/                        # النسخة الأصلية غير المعدلة + download_manifest.json (SHA256)
│   ├── interim/                    # نتائج Cleanlab + تمثيلات MiniLM الدلالية + فحوصات النص
│   ├── processed/                  # البيانات المنظفة (64,014) + label_mapping.json
│   └── splits/                     # train.parquet (51,093) / val.parquet (6,624) / test.parquet (6,297)
├── src/
│   ├── constants.py                # الفئات الـ 16 المعتمدة وlabel2id/id2label
│   ├── data_download.py            # المرحلة 1: تنزيل وتحقق SHA256 وتقرير أولي + فحص تراخيص النماذج
│   ├── data_audit.py               # المرحلة 2: فحص النصوص + 5-fold Cleanlab + MiniLM + KMeans/PCA/UMAP
│   ├── preprocessing.py            # المرحلة 3: 4 استراتيجيات (raw/conservative/moderate/broad) مخصصة لليمنية
│   ├── deduplication.py            # المرحلة 3.4: Mean-Centered GPU Top-15 Semantic + char3 Jaccard + نوافذ id
│   ├── dataset_builder.py          # المراحل 4-5: بناء النسخة المنظفة + StratifiedGroupKFold + تحقق صفر تسرب
│   ├── train.py                    # المراحل 6/8/10: محرك تدريب قابل للاستئناف (LLRD, LoRA, Freezing, Losses, FP16)
│   ├── optimize.py                 # المرحلة 6.3: Optuna TPE دائم عبر SQLite على Validation Macro F1 فقط
│   ├── domain_adapt.py             # المرحلة 8D: DAPT-MLM على نصوص Train اليمنية فقط
│   ├── evaluate.py                 # المرحلة 11: جميع المقاييس + Temperature Scaling + Reliability + CM + Error Analysis
│   ├── ensemble.py                 # المرحلة 9: Hard/Soft/Weighted/Probability-Avg/OOF-CV مضبوطة على Val فقط
│   ├── run_experiments.py          # المنسّق البحثي للمراحل 6–13 مع Auto Git Push بعد كل مرحلة
│   ├── inference.py                # المرحلة 14: واجهة استدلال موحّدة (Single + Ensemble) مع معالجة الأخطاء
│   ├── verify_live_inference.py    # التحقق الحي على 12 جملة يمنية جديدة غير مرئية
│   ├── upload.py                   # المرحلة 13: توليد بطاقات ثنائية اللغة + النشر إلى HF + التحقق بعد الرفع
│   ├── generate_final_report.py    # المرحلة 17: توليد التقرير النهائي الشامل (18 سؤالًا) وREADME
│   └── update_docs.py              # تحديث تلقائي لملفات docs/ من نتائج التجارب الفعلية
├── scripts/run_autopilot.sh        # تشغيل متصل 100% بلا توقف مع Push تلقائي بعد كل مرحلة
├── experiments/                    # السجلات وملفات summary.json وCheckpoints
├── reports/                        # التقارير والرسوم البيانية لكل مرحلة
├── models/                         # النماذج النهائية المعبّأة مع بطاقات Model Cards وConfusion Matrices
├── tests/                          # اختبارات pytest + اختبار استئناف Checkpoints الفعلي
└── run_pipeline.py                 # نقطة الدخول الموحّدة لإعادة إنتاج المشروع بالكامل
```

## 2. أهم القرارات العلمية والهندسية وسبب كل قرار
1. **التعامل الذكي مع البنية متعددة الوسوم (`label_1`, `label_2`, `label_3`)**:
   - اكتُشف أن 34.84% من النصوص لها وسم ثانوي (`label_2`) و2.03% لها وسم ثالث (`label_3`).
   - ندرّب النموذج الأساسي على التصنيف متعدد الفئات ذي الـ 16 فئة (`label_1`) لتوافق كامل مع `Macro F1`, `MCC`, `Confusion Matrix`, `Focal/Weighted Loss`, `Temperature Scaling`, و`pipeline("text-classification")`، ونضيف مقياس **`Any-Label Accuracy`** وتحليل أخطاء يفرّق بين الخطأ الحقيقي وبين التنبؤ بالوسم الثانوي البشري.
2. **تصحيح عدم توازن التمثيلات (Anisotropy Correction) في كشف أشباه التكرار**:
   - اكتُشف أن تمثيلات `paraphrase-multilingual-MiniLM-L12-v2` تعاني من anisotropy في العربية (99th percentile العشوائي = `0.9594`).
   - تطبيق **Mean-Centering** (Mu & Viswanath) خفض الوسيط العشوائي إلى `-0.0231` وسمح بكشف دقيق جدًا لأشباه التكرار مع التحقق بـ **Character 3-gram Jaccard >= 0.80** (استبعاد 186 شبه تكرار متحقّق منه بدقة 100% دون حذف أي نص مختلف المعنى).
3. **منع تسرب المحادثات (Thread/Source Leakage) قبل التقسيم**:
   - اكتُشف أن 70.04% من `id` متجاورة (`diff == 1`) وتمثّل تعليقات متتابعة من نفس الفيديو/المحادثة (معدل تطابق التسمية `0.3156` مقابل `0.1767` عشوائيًا).
   - تم تجميع كل أزواج التشابه الدلالي (`cos >= 0.94 & jacc >= 0.60`) مع نوافذ المحادثة المحلية (`id // 20`) داخل `StratifiedGroupKFold(n_splits=10)` للحصول على تقسيم متوازن `51,093 Train / 6,624 Val / 6,297 Test` مع **صفر تداخل** مُثبت باختبارات `pytest`.
4. **معالجة `pooler` غير المدرّب مسبقًا في `SaudiBERT`**:
   - أظهر تقرير تحميل `faisalq/SaudiBERT` أن طبقة `bert.pooler.dense` مُهيأة عشوائيًا (MLM-only pretraining)، لذا أُدرجت مع طبقة `classifier` بمعدل تعلم تفاضلي (`head_lr_mult`) بينما تخضع طبقات الـ Encoder لـ LLRD.
5. **تسريع GPU على Tesla T4 بمقدار 3.4× (`288.6s → 84s/Epoch`)**:
   - تطبيق `LengthGroupedBatchSampler` (تجميع النصوص المتقاربة في الطول مع Dynamic Padding)، و`AdamW(fused=True)` على CUDA، ورفع `batch_size=64` و`eval_batch_size=256` مع فرز التقييم حسب الطول وإعادة الترتيب الأصلي، وإزالة `loss.item()` من كل خطوة لمنع مزامنة CPU–GPU المتكررة، وتفعيل `persistent_workers=True` و`prefetch_factor=4`.
6. **التحقق الفعلي من استئناف Checkpoints**:
   - كشف اختبار الانقطاع الحقيقي (`tests/test_checkpoint_resume.py`) خطأً في استعادة `RNG ByteTensor` على GPU وأُصلح فورًا (`.cpu().to(torch.uint8)`) واجتاز الاختبار بنجاح `[PASS]`.
