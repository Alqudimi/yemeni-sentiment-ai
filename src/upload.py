"""Phase 13: Bilingual Model Card Generation, License-Compliant Packaging & Hugging Face Hub Upload.

Security & Licensing Rules:
- Reads `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) strictly from environment variables.
- NEVER prints, logs, or writes tokens into any file.
- Respects base model licenses (`cc-by-nc-4.0` for SaudiBERT, `apache-2.0` for CAMeLBERT, etc.)
  and the dataset's `license: other` research-only notice (defaults to `private=True` unless `--public` is passed).
- Verifies post-upload loadability with `AutoTokenizer`, `AutoModelForSequenceClassification`, and `pipeline`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def build_bilingual_model_card(
    repo_id: str,
    model_short_name: str,
    base_model: str,
    base_license: str,
    preprocessing_strategy: str,
    hyperparams: dict[str, Any],
    test_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    temperature: float,
    multi_seed_stats: dict[str, Any] | None = None,
    is_ensemble: bool = False,
) -> str:
    """Generate a thorough, strictly evidence-backed bilingual (EN + AR) Hugging Face Model Card."""
    bl_low = (base_license or "").lower()
    if "saudi" in base_model.lower() or "cc-by-nc-4.0" in bl_low:
        effective_license = "cc-by-nc-4.0"
    elif "apache-2.0" in bl_low:
        effective_license = "apache-2.0"
    elif bl_low.startswith("mit"):
        effective_license = "mit"
    else:
        effective_license = "other"

    base_models_yaml = (
        "\n".join(f"  - {m.strip()}" for m in base_model.split("+") if m.strip())
        if "+" in base_model
        else f"  - {base_model.strip()}"
    )
    mf1 = test_metrics.get("macro_f1", 0.0)
    wf1 = test_metrics.get("weighted_f1", 0.0)
    acc = test_metrics.get("accuracy", 0.0)
    bal_acc = test_metrics.get("balanced_accuracy", 0.0)
    mcc = test_metrics.get("mcc", 0.0)
    any_acc = test_metrics.get("any_label_accuracy", 0.0)
    roc_auc = test_metrics.get("roc_auc_ovr_macro", 0.0)
    pr_auc = test_metrics.get("pr_auc_macro", 0.0)
    ece = test_metrics.get("ece", 0.0)

    per_class = test_metrics.get("per_class", {})
    per_class_rows = "\n".join(
        f"| `{lbl}` | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['support']} |"
        for lbl, d in per_class.items()
    )

    seed_block = ""
    if multi_seed_stats:
        seed_block = (
            f"\n### Multi-Seed Reliability (n={multi_seed_stats.get('n_seeds', 3)} seeds)\n"
            f"- **Test Macro F1**: `{multi_seed_stats['macro_f1_mean']:.4f} ± {multi_seed_stats['macro_f1_std']:.4f}`\n"
            f"- **Test Weighted F1**: `{multi_seed_stats['weighted_f1_mean']:.4f} ± {multi_seed_stats['weighted_f1_std']:.4f}`\n"
            f"- **Test Accuracy**: `{multi_seed_stats['accuracy_mean']:.4f} ± {multi_seed_stats['accuracy_std']:.4f}`\n"
        )

    return f"""---
language:
  - ar
license: {effective_license}
base_model:
{base_models_yaml}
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

# {model_short_name} — Yemeni Arabic Dialect Sentiment & Emotion Classifier
# نموذج تصنيف المشاعر باللهجة العربية اليمنية ({model_short_name})

## Overview / نظرة عامة

**English**: Fine-tuned Arabic transformer model for 16-class fine-grained sentiment and emotion classification of **Yemeni Arabic dialect** user comments, trained on the verified dataset [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) using leakage-free semantic group-stratified splits and validated temperature scaling (`T={temperature:.4f}`).

**العربية**: نموذج لغوي مدرّب لتصنيف المشاعر والعواطف الدقيقة (16 فئة) في النصوص المكتوبة **باللهجة العربية اليمنية**، مبني انطلاقًا من `{base_model}` على مجموعة البيانات الموثّقة `eng7mi/yemeni-sentiment` وفق تقسيم علمي يمنع تسرب البيانات ومعايرة احتمالات (Temperature Scaling).

## Model Details / تفاصيل النموذج

- **Developer / المطور**: Abdulaziz mohammed Alqudimi (`Alqudimi` | `abodx1234freey@gmail.com`)
- **Base Model**: `{base_model}` (License: `{base_license}`)
- **Task**: 16-class Sentiment & Emotion Classification (`label_1` primary emotion, with multi-label-aware evaluation against `label_2`/`label_3`)
- **Dataset**: `eng7mi/yemeni-sentiment` (`yemeni_sentiment_verified.csv`, 64,200 raw verified rows -> leakage-free deduplicated Train/Val/Test 80/10/10)
- **Preprocessing Strategy**: `{preprocessing_strategy}` (preserves Yemeni negation words, colloquial cues, laughter, punctuation, and emojis)
- **Calibration Temperature (fitted on Validation only)**: `{temperature:.4f}`
- **License & Usage Notice**: Derived from `{base_model}` (`{base_license}`) and `eng7mi/yemeni-sentiment` (`license: other`, research & development). Non-commercial research use only unless separate commercial rights are obtained for both the base model and dataset.

## Evaluation Results (Isolated Held-Out Test Set) / نتائج التقييم

| Metric | Test Score |
|---|---:|
| **Macro F1 (Primary)** | **{mf1:.4f}** |
| Weighted F1 | {wf1:.4f} |
| Accuracy | {acc:.4f} |
| Balanced Accuracy | {bal_acc:.4f} |
| Matthews Correlation Coefficient (MCC) | {mcc:.4f} |
| ROC-AUC (OvR Macro) | {roc_auc:.4f} |
| PR-AUC (Macro) | {pr_auc:.4f} |
| Any-Label Accuracy (matches `label_1`/`label_2`/`label_3`) | {any_acc:.4f} |
| Expected Calibration Error (ECE, calibrated) | {ece:.4f} |
{seed_block}
### Per-Class Test Performance

| Class (`label_1`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{per_class_rows}

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## Training Hyperparameters / إعدادات التدريب

```json
{json.dumps(hyperparams, indent=2, ensure_ascii=False)}
```

## Usage / طريقة الاستخدام

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="{repo_id}"
)

result = classifier("الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن")
print(result)
```

### Loading with `AutoTokenizer` & `AutoModelForSequenceClassification`

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "{repo_id}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

text = "ما نشتي هذا الكلام الفاضي كله كذب"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits / {temperature:.4f}, dim=-1)[0]

top_idx = int(torch.argmax(probs))
print(model.config.id2label[top_idx], float(probs[top_idx]))
```

## Limitations & Bias / الحدود والقيود

- **Class Imbalance**: Rare classes such as `خوف` (0.14% of data) and `دهشة` (0.57%) have fewer training examples and lower per-class F1 than frequent classes (`محايد`, `غضب`, `حب/إعجاب`, `سخرية`).
- **Multi-Emotion Ambiguity**: ~34.8% of Yemeni comments in the dataset carry a secondary human label (`label_2`); single-label argmax may predict a valid secondary emotion (e.g., `كراهية/احتقار` vs `غضب`).
- **Sarcasm & Context**: Context-dependent Yemeni political/social sarcasm remains challenging without conversation thread history.

## Citation / الاقتباس العلمي

Developed & published by **Abdulaziz mohammed Alqudimi** (GitHub: [`Alqudimi`](https://github.com/Alqudimi) | Email: `abodx1234freey@gmail.com`).

Please cite both the Yemeni Sentiment Dataset (`eng7mi/yemeni-sentiment`) and the base model (`{base_model}`) when using this model for research.
"""


def upload_model_dir(
    local_dir: Path,
    repo_name: str,
    private: bool = True,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Upload a packaged model directory to Hugging Face Hub using HF_TOKEN from env."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    try:
        user_info = api.whoami()
        username = user_info["name"]
    except Exception as e:
        return {
            "uploaded": False,
            "repo_name": repo_name,
            "reason": f"Hugging Face authentication not configured in environment ({type(e).__name__}). Set HF_TOKEN env var and rerun `python3 src/upload.py`.",
        }

    repo_id = f"{username}/{repo_name}" if "/" not in repo_name else repo_name
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload verified {repo_name} Yemeni sentiment model & bilingual Model Card",
    )

    result: dict[str, Any] = {
        "uploaded": True,
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "private": private,
        "commit_url": getattr(commit_info, "commit_url", None),
    }

    if verify_reload and (local_dir / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(repo_id, token=token)
        mdl = AutoModelForSequenceClassification.from_pretrained(repo_id, token=token)
        pipe = pipeline("text-classification", model=mdl, tokenizer=tok)
        sample_out = pipe("الله يسعدكم والله شغل يرفع الراس كفو")
        result["post_upload_verification"] = {"passed": True, "sample_output": sample_out}

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Upload final Yemeni Sentiment models to Hugging Face Hub")
    p.add_argument("--public", action="store_true", help="Publish publicly (default is private to respect dataset research license)")
    p.add_argument("--models_dir", type=str, default=str(MODELS_DIR))
    args = p.parse_args()

    mdir = Path(args.models_dir)
    manifest_path = mdir / "release_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Release manifest not found: {manifest_path}. Run packaging step first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    upload_results = []
    for item in manifest["models_to_publish"]:
        res = upload_model_dir(
            local_dir=Path(item["local_dir"]),
            repo_name=item["repo_name"],
            private=not args.public,
            verify_reload=not item.get("is_ensemble", False),
        )
        upload_results.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False))

    (mdir / "upload_results.json").write_text(
        json.dumps(upload_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
