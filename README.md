# 🇾🇪 Yemeni Arabic Dialect Sentiment & Emotion Classification (`yemeni-sentiment-ai`)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-green.svg)](LICENSE)

مشروع بحثي وهندسي متكامل لبناء وتقييم ونشر أقوى نموذج عملي لتصنيف **المشاعر والعواطف الدقيقة (16 فئة)** باللهجة العربية اليمنية، انطلاقًا من مجموعة البيانات الموثّقة [`eng7mi/yemeni-sentiment`](https://huggingface.co/datasets/eng7mi/yemeni-sentiment) والنموذج الأساسي [`faisalq/SaudiBERT`](https://huggingface.co/faisalq/SaudiBERT)، مع مقارنة علمية عادلة عبر النماذج العربية واللهجية (`UBC-NLP/MARBERTv2`, `CAMeL-Lab/bert-base-arabic-camelbert-mix`, `aubmindlab/bert-base-arabertv02`).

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
    G --> H["Phase 13-17 Delivery\nHF Hub (eng7mi) + inference.py\n+ pytest + Final Report"]
```

---

## 📊 Key Findings & Live Verified Results (Updated Automatically)

> Live progress tracker: [`docs/03_PROGRESS_AND_ROADMAP.md`](docs/03_PROGRESS_AND_ROADMAP.md) | Complete experiment ledger: [`docs/04_EXPERIMENT_LOG.md`](docs/04_EXPERIMENT_LOG.md)

### Dataset & Quality Audit Highlights
- **Raw Dataset**: `64,200` manually verified Yemeni dialect texts across **16 fine-grained emotion/sentiment classes** (`228:1` imbalance: `محايد` 20,737 vs `خوف` 91), with secondary labels `label_2` on **34.84%** and `label_3` on **2.03%**.
- **Cleanlab 5-Fold OOF Audit**: TF-IDF baseline Macro F1 = `0.4051`; `24.27%` flagged as ambiguous/potentially noisy (logged separately without blind deletion), of which **19.8%** match human `label_2`/`label_3`!
- **Leakage-Free Deduplication & Splitting**: Anisotropy-corrected (mean-centered) GPU Top-15 semantic + char 3-gram Jaccard (`>= 0.80`) removed **186** verified near-duplicates (`64,014` clean rows). `StratifiedGroupKFold` grouped both semantic near-duplicates AND local 20-comment contiguous thread windows into **51,093 Train / 6,624 Val / 6,297 Test** with **0 overlaps** verified by `pytest`.

### Phase 6 Ablations & Optuna HPO on `faisalq/SaudiBERT` (Validation Only)
| Experiment | Strategy / Config | Val Macro F1 | Val Weighted F1 | Val Accuracy |
|---|---|---:|---:|---:|
| TF-IDF 5-Fold OOF Baseline | Word+Char TF-IDF + LogReg | 0.4051 | — | 0.6198 |
| Prep Ablation | `text_raw` (`maxlen=128`) | 0.5365 | 0.7076 | 0.7117 |
| Prep Ablation | `text_moderate` (`maxlen=128`) | 0.5362 | 0.7026 | 0.7073 |
| Prep Ablation | `text_broad` (`maxlen=128`) | 0.5594 | 0.7093 | 0.7112 |
| **Prep Ablation Winner** | **`text_conservative` (`maxlen=128`)** | **0.5609** | 0.7045 | 0.7088 |
| Optuna HPO Trial 2 | `focal` (`lr=1.76e-5`, `bs=128`, `ECE=0.0425`) | 0.5721 | 0.6927 | 0.6901 |
| **Optuna HPO Winner (Trial 4)** | **`cross_entropy` (`lr=4.60e-5`, `bs=64`, `dropout=0.2`, `head_mult=5`)** | **0.5741** | **0.7019** | **0.7027** |

*(Phase 8 Advanced FT, Phase 7 Multi-Seed Benchmark across all 4 models, Phase 9 Ensemble, and isolated Test results are updated automatically in this README once final evaluation finishes.)*

---

## 🤗 Hugging Face Model Repositories (`eng7mi`)

| Repository | Base Model | Status |
|---|---|---|
| [`eng7mi/yemeni-sentiment-saudibert`](https://huggingface.co/eng7mi/yemeni-sentiment-saudibert) | `faisalq/SaudiBERT` (`cc-by-nc-4.0`) | Initialized; final verified weights & Model Card auto-published upon completion of Phase 7/12 |
| `eng7mi/yemeni-sentiment-<best-alt>` | Best Alternative Benchmark Model | Published automatically if it passes final evaluation |
| `eng7mi/yemeni-sentiment-ensemble` | Calibrated Weighted Ensemble | Published automatically if Ensemble outperforms best single model on Validation & Test |

---

## 🚀 Quick Start & Reproducibility (Managed with `uv`)

```bash
git clone https://github.com/Alqudimi/yemeni-sentiment-ai.git
cd yemeni-sentiment-ai

# Install & lock exact environment reproducibly via uv (recommended)
uv sync

# 1. Run full reproducible pipeline (Phases 1-17)
uv run python run_pipeline.py --stage all

# 2. Run single-model or ensemble inference on Yemeni Arabic text
uv run python -m src.inference --mode single --text "الله يسعدكم والله شغل يرفع الراس كفو يا أهل اليمن"
uv run python -m src.inference --mode ensemble --text "ما نشتي هذا الكلام الفاضي كله كذب"

# 3. Run automated verification suite (preprocessing, calibration, zero-leakage splits, save/reload)
uv run pytest -v tests/test_pipeline.py
```

> **Colab / Pip fallback**: `uv pip install -r requirements.txt` (or `pip install -r requirements.txt`).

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

## 📚 Documentation Index
- [`PROJECT_SPEC.md`](PROJECT_SPEC.md) — Full project specification & 20-point completion checklist
- [`docs/01_MISSION_AND_SPEC.md`](docs/01_MISSION_AND_SPEC.md) — Mission, sources, licenses & mandatory rules
- [`docs/02_ARCHITECTURE_AND_METHODOLOGY.md`](docs/02_ARCHITECTURE_AND_METHODOLOGY.md) — Architecture & every engineering decision
- [`docs/03_PROGRESS_AND_ROADMAP.md`](docs/03_PROGRESS_AND_ROADMAP.md) — Live phase-by-phase progress tracker
- [`docs/04_EXPERIMENT_LOG.md`](docs/04_EXPERIMENT_LOG.md) — Auto-updated leaderboard of all experiments
- [`reports/data_analysis/phase1_initial_report.md`](reports/data_analysis/phase1_initial_report.md) — Phase 1 dataset report
- [`reports/data_analysis/phase2_data_quality_audit.md`](reports/data_analysis/phase2_data_quality_audit.md) — Phase 2 Cleanlab & semantic audit
- [`reports/preprocessing/dataset_build_report.md`](reports/preprocessing/dataset_build_report.md) — Phase 3–5 cleaning & zero-leakage splits
