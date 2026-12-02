# Phases 3, 4 & 5: Dataset Cleaning, Comparison & Leakage-Free Splitting Report

## 1. Record Counts Before & After Each Step
| Pipeline Step | Records | Delta |
|---|---:|---:|
| `0_raw_loaded` | 64,200 | +0 |
| `1_after_exact_and_near_deduplication` | 64,014 | -186 |
| `2_after_zero_arabic_filter` | 64,014 | +0 |

## 2. Exclusion Audit Summary
| Reason | Excluded Count |
|---|---:|
| `near_duplicate_cos_ge_0.97_jacc_ge_0.8` | 105 |
| `near_duplicate_cluster_dedup_cos_ge_0.97` | 49 |
| `near_duplicate_conflicting_label_cos_ge_0.97` | 32 |

## 3. Leakage-Free Split Distribution (Train / Val / Test)
- **Strategy**: `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) grouped by semantic similarity connected components (cos >= 0.95) -> 80% Train / 10% Val / 10% Test`
- **Formal Leakage Verification**: All ID, raw text, normalized key, and semantic group overlaps across Train/Val/Test = **0** (PASSED).

| Class (`label_1`) | Raw | Cleaned Total | Train (80%) | Val (10%) | Test (10%) |
|---|---:|---:|---:|---:|---:|
| `محايد` | 20,737 | 20,628 | 16,520 | 2,120 | 1,988 |
| `غضب` | 10,695 | 10,675 | 8,514 | 1,056 | 1,105 |
| `حب/إعجاب` | 9,184 | 9,167 | 7,369 | 934 | 864 |
| `سخرية` | 8,504 | 8,500 | 6,699 | 942 | 859 |
| `كراهية/احتقار` | 3,138 | 3,136 | 2,486 | 314 | 336 |
| `فخر` | 2,013 | 2,011 | 1,602 | 201 | 208 |
| `أمل/تفاؤل` | 1,991 | 1,983 | 1,578 | 220 | 185 |
| `خيبة أمل` | 1,526 | 1,525 | 1,215 | 173 | 137 |
| `حزن` | 1,470 | 1,459 | 1,159 | 142 | 158 |
| `فرح` | 1,439 | 1,435 | 1,145 | 160 | 130 |
| `امتنان` | 1,055 | 1,053 | 848 | 110 | 95 |
| `تعاطف` | 990 | 987 | 794 | 102 | 91 |
| `قلق` | 536 | 536 | 424 | 56 | 56 |
| `إحباط/يأس` | 462 | 459 | 357 | 51 | 51 |
| `دهشة` | 369 | 369 | 309 | 34 | 26 |
| `خوف` | 91 | 91 | 74 | 9 | 8 |
| **TOTAL** | **64,200** | **64,014** | **51,093** | **6,624** | **6,297** |