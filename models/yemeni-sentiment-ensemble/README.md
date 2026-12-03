---
language:
  - ar
license: cc-by-nc-4.0
base_model:
  - UBC-NLP/MARBERTv2
  - faisalq/SaudiBERT
  - aubmindlab/bert-base-arabertv02
datasets:
  - eng7mi/yemeni-sentiment
tags:
  - arabic
  - yemeni-arabic
  - dialect
  - sentiment-analysis
  - emotion-classification
  - text-classification
  - transformers
metrics:
  - f1
  - accuracy
  - matthews_correlation
pipeline_tag: text-classification
---

# yemeni-sentiment-ensemble — Yemeni Arabic Dialect Sentiment & Emotion Classifier
# نموذج تصنيف المشاعر باللهجة العربية اليمنية (yemeni-sentiment-ensemble)

## Overview / نظرة عامة

**English**: Fine-tuned Arabic transformer model for 16-class fine-grained sentiment and emotion classification of **Yemeni Arabic dialect** user comments, trained on the verified dataset [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) using leakage-free semantic group-stratified splits and validated temperature scaling (`T=1.0000`).

**العربية**: نموذج لغوي مدرّب لتصنيف المشاعر والعواطف الدقيقة (16 فئة) في النصوص المكتوبة **باللهجة العربية اليمنية**، مبني انطلاقًا من `UBC-NLP/MARBERTv2 + faisalq/SaudiBERT + aubmindlab/bert-base-arabertv02` على مجموعة البيانات الموثّقة `eng7mi/yemeni-sentiment` وفق تقسيم علمي يمنع تسرب البيانات ومعايرة احتمالات (Temperature Scaling).

## Model Details / تفاصيل النموذج

- **Developer / المطور**: Abdulaziz mohammed Alqudimi (`Alqudimi` | `abodx1234freey@gmail.com`)
- **Base Model**: `UBC-NLP/MARBERTv2 + faisalq/SaudiBERT + aubmindlab/bert-base-arabertv02` (License: `cc-by-nc-4.0 (inherits strictest member license)`)
- **Task**: 16-class Sentiment & Emotion Classification (`label_1` primary emotion, with multi-label-aware evaluation against `label_2`/`label_3`)
- **Dataset**: `eng7mi/yemeni-sentiment` (`yemeni_sentiment_verified.csv`, 64,200 raw verified rows -> leakage-free deduplicated Train/Val/Test 80/10/10)
- **Preprocessing Strategy**: `conservative` (preserves Yemeni negation words, colloquial cues, laughter, punctuation, and emojis)
- **Calibration Temperature (fitted on Validation only)**: `1.0000`
- **License & Usage Notice**: Derived from `UBC-NLP/MARBERTv2 + faisalq/SaudiBERT + aubmindlab/bert-base-arabertv02` (`cc-by-nc-4.0 (inherits strictest member license)`) and `eng7mi/yemeni-sentiment` (`license: other`, research & development). Non-commercial research use only unless separate commercial rights are obtained for both the base model and dataset.

## Evaluation Results (Isolated Held-Out Test Set) / نتائج التقييم

| Metric | Test Score |
|---|---:|
| **Macro F1 (Primary)** | **0.5583** |
| Weighted F1 | 0.7022 |
| Accuracy | 0.7007 |
| Balanced Accuracy | 0.5837 |
| Matthews Correlation Coefficient (MCC) | 0.6414 |
| ROC-AUC (OvR Macro) | 0.9652 |
| PR-AUC (Macro) | 0.5959 |
| Any-Label Accuracy (matches `label_1`/`label_2`/`label_3`) | 0.7721 |
| Expected Calibration Error (ECE, calibrated) | 0.0388 |

### Per-Class Test Performance

| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `محايد` | 0.8215 | 0.7430 | 0.7802 | 1988 |
| `غضب` | 0.6885 | 0.7520 | 0.7189 | 1105 |
| `حب/إعجاب` | 0.7948 | 0.8426 | 0.8180 | 864 |
| `سخرية` | 0.6593 | 0.5541 | 0.6022 | 859 |
| `كراهية/احتقار` | 0.5348 | 0.5714 | 0.5525 | 336 |
| `فخر` | 0.6099 | 0.6538 | 0.6311 | 208 |
| `أمل/تفاؤل` | 0.5972 | 0.6811 | 0.6364 | 185 |
| `خيبة أمل` | 0.3636 | 0.3796 | 0.3714 | 137 |
| `حزن` | 0.6842 | 0.7405 | 0.7112 | 158 |
| `فرح` | 0.5529 | 0.7231 | 0.6267 | 130 |
| `امتنان` | 0.7444 | 0.7053 | 0.7243 | 95 |
| `تعاطف` | 0.4786 | 0.6154 | 0.5385 | 91 |
| `قلق` | 0.4386 | 0.4464 | 0.4425 | 56 |
| `إحباط/يأس` | 0.3860 | 0.4314 | 0.4074 | 51 |
| `دهشة` | 0.2955 | 0.5000 | 0.3714 | 26 |
| `خوف` | 0.0000 | 0.0000 | 0.0000 | 8 |

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## Training Hyperparameters / إعدادات التدريب

```json
{
  "ensemble_method": "weighted_soft_f1_uncalibrated",
  "member_weights": {
    "bench_marbertv2_seed2026": 0.3541,
    "bench_saudibert_seed2026": 0.4709,
    "bench_arabertv02_seed102": 0.175
  }
}
```

## Usage / طريقة الاستخدام

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="eng7mi/yemeni-sentiment-ensemble"
)

result = classifier("الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن")
print(result)
```

### Loading with `AutoTokenizer` & `AutoModelForSequenceClassification`

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "eng7mi/yemeni-sentiment-ensemble"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

text = "ما نشتي هذا الكلام الفاضي كله كذب"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits / 1.0000, dim=-1)[0]

top_idx = int(torch.argmax(probs))
print(model.config.id2label[top_idx], float(probs[top_idx]))
```

## Limitations & Bias / الحدود والقيود

- **Class Imbalance**: Rare classes such as `خوف` (0.14% of data) and `دهشة` (0.57%) have fewer training examples and lower per-class F1 than frequent classes (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`).
- **Multi-Emotion Ambiguity**: ~34.8% of Yemeni comments in the dataset carry a secondary human label (`label_2`); single-label argmax may predict a valid secondary emotion (e.g., `كراهية/احتقار` vs `غضب`).
- **Sarcasm & Context**: Context-dependent Yemeni political/social sarcasm remains challenging without conversation thread history.

## Citation / الاقتباس العلمي

Developed & published by **Abdulaziz mohammed Alqudimi** (GitHub: [`Alqudimi`](https://github.com/Alqudimi) | Email: `abodx1234freey@gmail.com`).

Please cite both the Yemeni Sentiment Dataset (`eng7mi/yemeni-sentiment`) and the base model (`UBC-NLP/MARBERTv2 + faisalq/SaudiBERT + aubmindlab/bert-base-arabertv02`) when using this model for research.
