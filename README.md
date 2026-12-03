# 🇾🇪 Yemeni Arabic Dialect Sentiment & Emotion Classification (`yemeni-sentiment-ai`)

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
    A["HF Dataset
eng7mi/yemeni-sentiment
(64,200 rows, 16 classes)"] --> B["Phase 2 Audit
5-Fold Cleanlab + MiniLM
+ KMeans + UMAP"]
    B --> C["Phase 3-4 Cleaning
Yemeni Dialect Pipeline
+ Mean-Centered Dedup (64,014)"]
    C --> D["Phase 5 Splitting
StratifiedGroupKFold
(51,093 / 6,624 / 6,297)
Zero Leakage Verified"]
    D --> E["Phase 6 & 8 Tuning
SaudiBERT Prep/Len Ablation
Optuna HPO + Losses + LoRA
+ Freezing + Train-Only DAPT"]
    E --> F["Phase 7 Benchmark
4 Arabic Models x 3 Seeds
(Isolated Test Set)"]
    F --> G["Phase 9-12 Evaluation
Calibrated Ensemble/Voting
+ Error Analysis + Selection"]
    G --> H["Phase 13-17 Delivery
HF Hub + inference.py
+ pytest + Final Report"]
```

---

## 📊 Final Verified Results (Isolated Held-Out Test Set, N=6,297)

| Model | Test Macro F1 (mean±std) | Test Weighted F1 | Test Accuracy | Test MCC | Any-Label Acc | ECE (Calibrated) |
|---|---:|---:|---:|---:|---:|---:|
| `marbertv2` | **0.5341 ± 0.0025** | 0.6904 | 0.6873 | 0.6267 | 0.7586 | 0.0238 |
| `saudibert` | **0.5288 ± 0.0051** | 0.6807 | 0.6794 | 0.6162 | 0.7507 | 0.0215 |
| `arabertv02` | **0.5154 ± 0.0056** | 0.6641 | 0.6607 | 0.5949 | 0.7306 | 0.0300 |
| `camelbert_mix` | **0.4948 ± 0.0041** | 0.6573 | 0.6566 | 0.5871 | 0.7271 | 0.0285 |
| **Ensemble (`weighted_soft_f1_uncalibrated`)** | **0.5583** | **0.7022** | **0.7007** | **0.6414** | **0.7721** | **0.0388** |

---

## 🤗 Published Hugging Face Models

| Repository | Visibility | Verification |
|---|---|---|
| [`eng7mi/yemeni-sentiment-saudibert`](https://huggingface.co/eng7mi/yemeni-sentiment-saudibert) | Private=True | Reload Verified=True |
| [`eng7mi/yemeni-sentiment-marbertv2`](https://huggingface.co/eng7mi/yemeni-sentiment-marbertv2) | Private=True | Reload Verified=True |
| [`eng7mi/yemeni-sentiment-ensemble`](https://huggingface.co/eng7mi/yemeni-sentiment-ensemble) | Private=True | Reload Verified=N/A |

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
    model="eng7mi/yemeni-sentiment-saudibert"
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
