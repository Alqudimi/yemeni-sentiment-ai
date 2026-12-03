---
language:
  - ar
license: cc-by-nc-4.0
base_model: faisalq/SaudiBERT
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

# yemeni-sentiment-saudibert — Yemeni Arabic Dialect Sentiment & Emotion Classifier
# نموذج تصنيف المشاعر باللهجة العربية اليمنية (yemeni-sentiment-saudibert)

## Overview / نظرة عامة

**English**: Fine-tuned Arabic transformer model for 16-class fine-grained sentiment and emotion classification of **Yemeni Arabic dialect** user comments, trained on the verified dataset [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) using leakage-free semantic group-stratified splits and validated temperature scaling (`T=1.0587`).

**العربية**: نموذج لغوي مدرّب لتصنيف المشاعر والعواطف الدقيقة (16 فئة) في النصوص المكتوبة **باللهجة العربية اليمنية**، مبني انطلاقًا من `faisalq/SaudiBERT` على مجموعة البيانات الموثّقة `eng7mi/yemeni-sentiment` وفق تقسيم علمي يمنع تسرب البيانات ومعايرة احتمالات (Temperature Scaling).

## Model Details / تفاصيل النموذج

- **Developer / المطور**: Abdulaziz mohammed Alqudimi (`Alqudimi` | `abodx1234freey@gmail.com`)
- **Base Model**: `faisalq/SaudiBERT` (License: `cc-by-nc-4.0`)
- **Task**: 16-class Sentiment & Emotion Classification (`label_1` primary emotion, with multi-label-aware evaluation against `label_2`/`label_3`)
- **Dataset**: `eng7mi/yemeni-sentiment` (`yemeni_sentiment_verified.csv`, 64,200 raw verified rows -> leakage-free deduplicated Train/Val/Test 80/10/10)
- **Preprocessing Strategy**: `conservative` (preserves Yemeni negation words, colloquial cues, laughter, punctuation, and emojis)
- **Calibration Temperature (fitted on Validation only)**: `1.0587`
- **License & Usage Notice**: Derived from `faisalq/SaudiBERT` (`cc-by-nc-4.0`) and `eng7mi/yemeni-sentiment` (`license: other`, research & development). Non-commercial research use only unless separate commercial rights are obtained for both the base model and dataset.

## Evaluation Results (Isolated Held-Out Test Set) / نتائج التقييم

| Metric | Test Score |
|---|---:|
| **Macro F1 (Primary)** | **0.5343** |
| Weighted F1 | 0.6833 |
| Accuracy | 0.6819 |
| Balanced Accuracy | 0.5586 |
| Matthews Correlation Coefficient (MCC) | 0.6184 |
| ROC-AUC (OvR Macro) | 0.9582 |
| PR-AUC (Macro) | 0.5580 |
| Any-Label Accuracy (matches `label_1`/`label_2`/`label_3`) | 0.7545 |
| Expected Calibration Error (ECE, calibrated) | 0.0191 |

### Multi-Seed Reliability (n=3 seeds)
- **Test Macro F1**: `0.5288 ± 0.0051`
- **Test Weighted F1**: `0.6807 ± 0.0042`
- **Test Accuracy**: `0.6794 ± 0.0031`

### Per-Class Test Performance

| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `محايد` | 0.7980 | 0.7394 | 0.7676 | 1988 |
| `غضب` | 0.6732 | 0.7104 | 0.6913 | 1105 |
| `حب/إعجاب` | 0.7855 | 0.8264 | 0.8054 | 864 |
| `سخرية` | 0.6390 | 0.5192 | 0.5729 | 859 |
| `كراهية/احتقار` | 0.5000 | 0.5774 | 0.5359 | 336 |
| `فخر` | 0.5683 | 0.6202 | 0.5931 | 208 |
| `أمل/تفاؤل` | 0.5924 | 0.6757 | 0.6313 | 185 |
| `خيبة أمل` | 0.3684 | 0.3577 | 0.3630 | 137 |
| `حزن` | 0.7118 | 0.7658 | 0.7378 | 158 |
| `فرح` | 0.5169 | 0.7077 | 0.5974 | 130 |
| `امتنان` | 0.7284 | 0.6211 | 0.6705 | 95 |
| `تعاطف` | 0.4797 | 0.6484 | 0.5514 | 91 |
| `قلق` | 0.3860 | 0.3929 | 0.3894 | 56 |
| `إحباط/يأس` | 0.3051 | 0.3529 | 0.3273 | 51 |
| `دهشة` | 0.2500 | 0.4231 | 0.3143 | 26 |
| `خوف` | 0.0000 | 0.0000 | 0.0000 | 8 |

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## Training Hyperparameters / إعدادات التدريب

```json
{
  "run_name": "bench_saudibert_seed2026",
  "model_name": "faisalq/SaudiBERT",
  "text_col": "text_conservative",
  "max_length": 128,
  "batch_size": 64,
  "eval_batch_size": 512,
  "grad_accum_steps": 1,
  "learning_rate": 4.603793800818603e-05,
  "head_lr_mult": 5.0,
  "llrd_decay": 1.0,
  "weight_decay": 0.02815112362639983,
  "warmup_ratio": 0.08308980248526492,
  "scheduler": "cosine",
  "max_epochs": 4,
  "early_stopping_patience": 2,
  "max_grad_norm": 1.0,
  "dropout": 0.2,
  "loss_type": "focal",
  "label_smoothing": 0.05,
  "focal_gamma": 2.0,
  "class_weight_power": 0.25,
  "use_weighted_sampler": false,
  "ft_mode": "full",
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.1,
  "gradient_checkpointing": false,
  "seed": 2026,
  "fp16": true,
  "eval_test": true,
  "resume": "auto",
  "save_best_hf_model": true,
  "save_resume_ckpt": true,
  "train_subset_frac": 1.0,
  "stop_after_epoch": null
}
```

## Usage / طريقة الاستخدام

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="eng7mi/yemeni-sentiment-saudibert"
)

result = classifier("الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن")
print(result)
```

### Loading with `AutoTokenizer` & `AutoModelForSequenceClassification`

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "eng7mi/yemeni-sentiment-saudibert"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

text = "ما نشتي هذا الكلام الفاضي كله كذب"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits / 1.0587, dim=-1)[0]

top_idx = int(torch.argmax(probs))
print(model.config.id2label[top_idx], float(probs[top_idx]))
```

## Limitations & Bias / الحدود والقيود

- **Class Imbalance**: Rare classes such as `خوف` (0.14% of data) and `دهشة` (0.57%) have fewer training examples and lower per-class F1 than frequent classes (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`).
- **Multi-Emotion Ambiguity**: ~34.8% of Yemeni comments in the dataset carry a secondary human label (`label_2`); single-label argmax may predict a valid secondary emotion (e.g., `كراهية/احتقار` vs `غضب`).
- **Sarcasm & Context**: Context-dependent Yemeni political/social sarcasm remains challenging without conversation thread history.

## Citation / الاقتباس العلمي

Developed & published by **Abdulaziz mohammed Alqudimi** (GitHub: [`Alqudimi`](https://github.com/Alqudimi) | Email: `abodx1234freey@gmail.com`).

Please cite both the Yemeni Sentiment Dataset (`eng7mi/yemeni-sentiment`) and the base model (`faisalq/SaudiBERT`) when using this model for research.
