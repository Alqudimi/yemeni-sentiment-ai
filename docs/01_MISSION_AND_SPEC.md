# 01 — المهمة الكاملة والمواصفات المرجعية (Mission & Full Specification)

## 1. الهدف الرئيسي (Mission Statement)
بناء أقوى نموذج عملي ومعمّم لتصنيف المشاعر والعواطف الدقيقة (16 فئة) في النصوص المكتوبة **باللهجة العربية اليمنية**، انطلاقًا من مجموعة البيانات الموثّقة [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) والنموذج الأساسي المطلوب [`faisalq/SaudiBERT`](https://huggingface.co/faisalq/SaudiBERT)، مع مقارنة علمية عادلة مع النماذج العربية واللهجية الأخرى (`MARBERTv2`, `CAMeLBERT-Mix`, `AraBERTv02`)، وبناء نظام إنتاجي قابل للاستئناف وإعادة التشغيل، ومعايرة الاحتمالات، ونظام Ensemble/Voting، والنشر الاحترافي على Hugging Face (`eng7mi`) وتوثيق كل الالتزامات أولًا بأول على GitHub (`Alqudimi/yemeni-sentiment-ai`).

## 2. مصادر المشروع الموثّقة
- **Dataset**: `eng7mi/yemeni-sentiment` (Commit SHA: `5a3507b9be11a095a179541cca9eeece9b9cfeb1`, `yemeni_sentiment_verified.csv`, 64,200 صفًا، `license: other` — بحث وتطوير).
- **Primary Base Model**: `faisalq/SaudiBERT` (`license: cc-by-nc-4.0`, `AlbertTokenizer` vocab=75,000, BERT-base 12L/768H, 143.65M params).
- **Benchmark Models**:
  - `UBC-NLP/MARBERTv2` (vocab=100,000, Arabic social/dialectal BERT)
  - `CAMeL-Lab/bert-base-arabic-camelbert-mix` (`apache-2.0`, MSA+DA+CA mix)
  - `aubmindlab/bert-base-arabertv02` (AUB MIND Lab, vocab=64,000)
- **GitHub Repository**: https://github.com/Alqudimi/yemeni-sentiment-ai
- **Hugging Face Target Account**: `eng7mi`

## 3. القواعد الإلزامية غير القابلة للتنازل
1. التنفيذ الفعلي الكامل لجميع المراحل 1–17 دون الاكتفاء بالخطط.
2. عدم افتراض بنية البيانات أو صحتها مسبقًا — كل قرار مبني على تدقيق وأدلة تجريبية.
3. الاحتفاظ دائمًا بـ `text_raw` وعدم حذف الإشارات العاطفية (النفي اليمني، السخرية، الضحك، الترقيم، العامية، الشتائم العاطفية) وعدم استخدام Stopwords تقليدية.
4. منع **Data Leakage** بصرامة مطلقة (تنظيف وأشباه تكرار قبل التقسيم + `StratifiedGroupKFold` + عزل Test Set تمامًا عن HPO/Early Stopping/Calibration/Ensemble Weights).
5. اعتماد **Macro F1** كمقياس أساسي بسبب عدم التوازن الحاد (`228:1`)، مع عرض كامل المقاييس (Accuracy, Precision, Recall, Weighted F1, Per-class F1, Balanced Acc, MCC, ROC-AUC, PR-AUC, ECE, Brier, Any-Label Acc).
6. تقييم عدة بذور عشوائية (`42, 102, 2026`) وتقديم المتوسط والانحراف المعياري وفواصل الثقة 95%.
7. دعم الاستئناف التلقائي الكامل للتدريب (`Model + Optimizer + Scheduler + GradScaler + RNG`).
8. عدم رفع أي أسرار أو رموز وصول، واحترام تراخيص النماذج والبيانات (النشر على `eng7mi` بوضع `private=True` افتراضيًا احترامًا لترخيص البيانات والنماذج).
