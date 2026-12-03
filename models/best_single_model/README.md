---
language:
  - ar
license: apache-2.0 (UBC-NLP academic research)
base_model: UBC-NLP/MARBERTv2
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

# yemeni-sentiment-marbertv2 — Yemeni Arabic Dialect Sentiment & Emotion Classifier
# نموذج تصنيف المشاعر باللهجة العربية اليمنية (yemeni-sentiment-marbertv2)

## Overview / نظرة عامة

**English**: Fine-tuned Arabic transformer model for 16-class fine-grained sentiment and emotion classification of **Yemeni Arabic dialect** user comments, trained on the verified dataset [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) using leakage-free semantic group-stratified splits and validated temperature scaling (`T=1.0949`).

**العربية**: نموذج لغوي مدرّب لتصنيف المشاعر والعواطف الدقيقة (16 فئة) في النصوص المكتوبة **باللهجة العربية اليمنية**، مبني انطلاقًا من `UBC-NLP/MARBERTv2` على مجموعة البيانات الموثّقة `eng7mi/yemeni-sentiment` وفق تقسيم علمي يمنع تسرب البيانات ومعايرة احتمالات (Temperature Scaling).

## Model Details / تفاصيل النموذج

- **Developer / المطور**: Abdulaziz mohammed Alqudimi (`Alqudimi` | `abodx1234freey@gmail.com`)
- **Base Model**: `UBC-NLP/MARBERTv2` (License: `apache-2.0 (UBC-NLP academic research)`)
- **Task**: 16-class Sentiment & Emotion Classification (`label_1` primary emotion, with multi-label-aware evaluation against `label_2`/`label_3`)
- **Dataset**: `eng7mi/yemeni-sentiment` (`yemeni_sentiment_verified.csv`, 64,200 raw verified rows -> leakage-free deduplicated Train/Val/Test 80/10/10)
- **Preprocessing Strategy**: `conservative` (preserves Yemeni negation words, colloquial cues, laughter, punctuation, and emojis)
- **Calibration Temperature (fitted on Validation only)**: `1.0949`
- **License & Usage Notice**: Derived from `UBC-NLP/MARBERTv2` (`apache-2.0 (UBC-NLP academic research)`) and `eng7mi/yemeni-sentiment` (`license: other`, research & development). Non-commercial research use only unless separate commercial rights are obtained for both the base model and dataset.

## Evaluation Results (Isolated Held-Out Test Set) / نتائج التقييم

| Metric | Test Score |
|---|---:|
| **Macro F1 (Primary)** | **0.5313** |
| Weighted F1 | 0.6916 |
| Accuracy | 0.6879 |
| Balanced Accuracy | 0.5581 |
| Matthews Correlation Coefficient (MCC) | 0.6273 |
| ROC-AUC (OvR Macro) | 0.9565 |
| PR-AUC (Macro) | 0.5671 |
| Any-Label Accuracy (matches `label_1`/`label_2`/`label_3`) | 0.7588 |
| Expected Calibration Error (ECE, calibrated) | 0.0199 |

### Multi-Seed Reliability (n=3 seeds)
- **Test Macro F1**: `0.5341 ± 0.0025`
- **Test Weighted F1**: `0.6904 ± 0.0011`
- **Test Accuracy**: `0.6873 ± 0.0007`

### Per-Class Test Performance

| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `محايد` | 0.8240 | 0.7254 | 0.7715 | 1988 |
| `غضب` | 0.6872 | 0.7457 | 0.7153 | 1105 |
| `حب/إعجاب` | 0.7918 | 0.8229 | 0.8070 | 864 |
| `سخرية` | 0.6411 | 0.5553 | 0.5951 | 859 |
| `كراهية/احتقار` | 0.5144 | 0.5863 | 0.5480 | 336 |
| `فخر` | 0.6073 | 0.6394 | 0.6230 | 208 |
| `أمل/تفاؤل` | 0.5642 | 0.6649 | 0.6104 | 185 |
| `خيبة أمل` | 0.3333 | 0.4088 | 0.3672 | 137 |
| `حزن` | 0.6667 | 0.6835 | 0.6750 | 158 |
| `فرح` | 0.5357 | 0.6923 | 0.6040 | 130 |
| `امتنان` | 0.7097 | 0.6947 | 0.7021 | 95 |
| `تعاطف` | 0.5046 | 0.6044 | 0.5500 | 91 |
| `قلق` | 0.3472 | 0.4464 | 0.3906 | 56 |
| `إحباط/يأس` | 0.2667 | 0.3137 | 0.2883 | 51 |
| `دهشة` | 0.2000 | 0.3462 | 0.2535 | 26 |
| `خوف` | 0.0000 | 0.0000 | 0.0000 | 8 |

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## Training Hyperparameters / إعدادات التدريب

```json
{
  "run_name": "bench_marbertv2_seed2026",
  "model_name": "UBC-NLP/MARBERTv2",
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
    model="eng7mi/yemeni-sentiment-marbertv2"
)

result = classifier("الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن")
print(result)
```

### Loading with `AutoTokenizer` & `AutoModelForSequenceClassification`

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "eng7mi/yemeni-sentiment-marbertv2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

text = "ما نشتي هذا الكلام الفاضي كله كذب"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits / 1.0949, dim=-1)[0]

top_idx = int(torch.argmax(probs))
print(model.config.id2label[top_idx], float(probs[top_idx]))
```

## Limitations & Bias / الحدود والقيود

- **Class Imbalance**: Rare classes such as `خوف` (0.14% of data) and `دهشة` (0.57%) have fewer training examples and lower per-class F1 than frequent classes (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`).
- **Multi-Emotion Ambiguity**: ~34.8% of Yemeni comments in the dataset carry a secondary human label (`label_2`); single-label argmax may predict a valid secondary emotion (e.g., `كراهية/احتقار` vs `غضب`).
- **Sarcasm & Context**: Context-dependent Yemeni political/social sarcasm remains challenging without conversation thread history.

## Citation / الاقتباس العلمي

Developed & published by **Abdulaziz mohammed Alqudimi** (GitHub: [`Alqudimi`](https://github.com/Alqudimi) | Email: `abodx1234freey@gmail.com`).

Please cite both the Yemeni Sentiment Dataset (`eng7mi/yemeni-sentiment`) and the base model (`UBC-NLP/MARBERTv2`) when using this model for research.
