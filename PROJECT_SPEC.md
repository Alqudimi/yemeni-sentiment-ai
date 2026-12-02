# المواصفات الكاملة للمشروع البحثي والهندسي — تصنيف المشاعر باللهجة العربية اليمنية

تم حفظ مواصفات الطلب الكاملة هنا كمرجع تحقق (Specification & Compliance Checklist) لضمان تنفيذ كل بند بنسبة 100% دون تخطٍّ أو نقص.

## 1. المصادر
- مجموعة البيانات: `https://huggingface.co/datasets/eng7mi/yemeni-sentiment/tree/main`
- النموذج الأساسي المطلوب: `faisalq/SaudiBERT` (`https://huggingface.co/faisalq/SaudiBERT`)
- النماذج المرجعية للمقارنة العادلة: `UBC-NLP/MARBERTv2`, `aubmindlab/bert-base-arabertv02`, `CAMeL-Lab/bert-base-arabic-camelbert-mix`

## 2. قائمة التحقق الشاملة للمراحل 1–17 ومعيار النجاح النهائي (20 بندًا)
1. تنزيل البيانات الأصلية بنجاح وحفظ نسخة غير معدلة + SHA256 + Commit SHA + README.
2. تحليل وفهم بنية البيانات بالكامل (تقرير أولي شامل + أمثلة متنوعة من كل فئة).
3. إنشاء تقرير جودة البيانات (نصوص، تصنيفات + Cleanlab دون حذف أعمى، تمثيلات دلالية + Clustering + PCA/UMAP).
4. تنظيف النصوص اليمنية دون فقد الإشارات العاطفية (الاحتفاظ بـ `text_raw` + مقارنة 4 استراتيجيات + إزالة التكرار وأشباه التكرار بعتبات مختبرة).
5. إنشاء مجموعة بيانات احترافية قابلة لإعادة البناء مع سجل أعداد واستبعادات كامل.
6. تقسيم البيانات بطريقة تمنع التسرب (`StratifiedGroupKFold` مع عزل Test تمامًا).
7. تدريب `SaudiBERT` بنجاح (تحليل أطوال Tokens، Dynamic Padding، LLRD، Differential LR، Mixed Precision).
8. تنفيذ Hyperparameter Optimization باستخدام Optuna على Validation Macro F1 فقط.
9. تنفيذ تقنيات Fine-Tuning المتقدمة: Full FT، LoRA (PEFT)، Layer Freezing / Gradual Unfreezing، Domain-Adaptive MLM (Train-only)، وAdvanced Loss Functions (CE, Weighted CE, Focal, Label Smoothing, Weighted Sampler).
10. تنفيذ تجارب مقارنة عادلة للنماذج البديلة (`SaudiBERT`, `MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02`) على نفس البيانات والتقسيم والمنهجية.
11. تقييم عدة Random Seeds (`42, 102, 2026`) وحساب المتوسط والانحراف المعياري وفواصل الثقة 95%.
12. اختبار نظام Ensemble / Voting (Hard, Soft, Weighted Soft, Probability Averaging, Calibrated Temperature Scaling) مضبوط على Validation/OOF فقط.
13. دعم استئناف التدريب من Checkpoints (Model + Optimizer + Scheduler + GradScaler + RNG) والتحقق العملي منه.
14. التقييم العلمي الكامل (Accuracy, Precision, Recall, Macro F1, Weighted F1, Per-class F1, Balanced Accuracy, Confusion Matrix, MCC, ROC-AUC, PR-AUC, ECE, Brier, Any-Label Acc) + تحليل الأخطاء التفصيلي (Error Analysis).
15. تحديد أفضل نموذج بناءً على معايير علمية شاملة + حفظ النماذج النهائية.
16. نشر النماذج المؤهلة إلى Hugging Face (`eng7mi`) مع احترام التراخيص وبدون تسريب أسرار.
17. اختبار تحميل النموذج بعد رفعه (`AutoTokenizer`, `AutoModelForSequenceClassification`, `pipeline`).
18. اختبار التنبؤ بنصوص يمنية جديدة عبر `inference.py` (نموذج منفرد + Ensemble + معالجة المدخلات الفارغة والطويلة).
19. إعداد README وModel Cards احترافية بالإنجليزية والعربية + اختبارات `pytest` شاملة.
20. إعداد التقرير النهائي الشامل المجيب على الأسئلة الـ 18 ورفع جميع الالتزامات أولًا بأول إلى GitHub (`Alqudimi/yemeni-sentiment-ai`).
