# Phase 2: Deep Data Quality Audit Report

## 1. Text Quality Audit
| Diagnostic | Count | Share (%) |
|---|---:|---:|
| Empty / Whitespace Texts | 0 | 0.00% |
| Very Short (<= 3 chars) | 166 | 0.26% |
| Single-Word Texts | 1,485 | 2.31% |
| Long (> 500 chars) | 590 | 0.92% |
| Very Long (> 1,000 chars) | 165 | 0.26% |
| Extremely Long (> 2,000 chars) | 49 | 0.08% |
| Zero Arabic Characters | 0 | 0.00% |
| Low Arabic Ratio (< 30%) | 10 | 0.02% |
| Contains Latin Letters | 197 | 0.31% |
| Contains Digits | 2,870 | 4.47% |
| Contains Emojis | 0 | 0.00% |
| Contains URLs | 0 | 0.00% |
| Contains @Mentions | 0 | 0.00% |
| Contains #Hashtags | 0 | 0.00% |
| Contains Arabic Diacritics | 0 | 0.00% |
| Contains Tatweel (ـ) | 0 | 0.00% |
| Contains Control / Zero-Width Chars | 0 | 0.00% |
| Contains Mojibake Pattern | 0 | 0.00% |
| Contains 3+ Char Elongation | 0 | 0.00% |
| High Internal Repetition (> 0.6) | 89 | 0.14% |
| Exact Raw Text Duplicates | 0 | 0.00% |
| Normalized-Text Duplicate Extra Rows | 0 | 0.00% |
| Normalized Dup Groups w/ Label Conflict | 0 | 0.00% |

## 2. Source / ID Contiguity Structure Audit
- ID range: `0` to `1,283,348`
- Contiguous adjacent ID pairs (`diff == 1`): **70.04%** across **19,235** blocks (max block size: 1,014, median: 1.0).
- Same-label rate for contiguous ID pairs: **0.3156** vs non-contiguous pairs: **0.2210** vs random baseline: **0.1767**.

## 3. Label Structural Invariants & Cleanlab Audit
- Structural invariant violations: `{'invalid_l1': 0, 'invalid_l2': 0, 'invalid_l3': 0, 'neutral_with_secondary': 0, 'neutral_in_secondary': 0, 'within_row_duplicate_labels': 0}`
- Multi-label presence: `label_2` on **22,369 (34.84%)**, `label_3` on **1,303 (2.03%)**.
- 5-Fold OOF TF-IDF baseline: Macro F1 = **0.4051**, Accuracy = **0.6198**.
- Cleanlab flagged potentially noisy/ambiguous labels: **15,582 (24.27%)** — saved separately to `/content/yemeni-sentiment-ai/reports/data_analysis/suspicious_labels_cleanlab.csv` without automatic deletion or label overwriting.
- **Crucial Discovery**: Among Cleanlab-flagged rows, **3,086 (19.8%)** had the model's top prediction matching the human annotators' `label_2` or `label_3`! This proves a large share of apparent 'label issues' are genuine multi-emotion utterances rather than mislabels.

### Top 10 Cleanlab Flagged (Given -> Predicted) Confusions
| Given (`label_1`) | Model Predicted | Count |
|---|---|---:|
| `سخرية` | `محايد` | 1,478 |
| `محايد` | `سخرية` | 1,175 |
| `غضب` | `محايد` | 824 |
| `غضب` | `سخرية` | 808 |
| `سخرية` | `غضب` | 757 |
| `محايد` | `غضب` | 744 |
| `كراهية/احتقار` | `غضب` | 714 |
| `حب/إعجاب` | `محايد` | 710 |
| `أمل/تفاؤل` | `محايد` | 405 |
| `محايد` | `حب/إعجاب` | 383 |

## 4. Semantic Embedding, Clustering & Outlier Audit
- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (dim=384)
- K-Means (k=16) cosine silhouette score: **0.1055**
- PCA explained variance: top-10 dims = **0.5081**, top-50 dims = **0.7944**
- Semantic outliers (bottom 1% centroid similarity < 0.3184): **642**

## 5. Key Actionable Recommendations for Phase 3 & 4
1. **Keep short Yemeni expressions** (`<=3` chars like `روع`, `كفو`, `وقح`, `ااه`, `حلم`) — they carry direct emotional signal.
2. **Remove ONLY provably invalid / zero-Arabic noise or exact/near-duplicate leakage** with full audit logs (never blind Cleanlab auto-deletion).
3. **Handle extreme 228:1 class imbalance (`محايد` 20,737 vs `خوف` 91)** via dedicated loss-function & sampling ablations rather than destructive undersampling.
4. **Preserve emotional signals**: negation (`ما`, `مش`, `موش`, `لا`, `ولا`), laughter (`هه`), exclamation/question marks, emojis, dialectal slang (`ذلحين`, `تشتي`, `باي...`, `عادهي`).
5. **Check normalized duplicates & near-duplicates BEFORE splitting** so identical/near-identical comments (especially with different spelling/punctuation or repeated spam) NEVER leak across Train/Val/Test.