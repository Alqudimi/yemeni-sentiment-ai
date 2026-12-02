# 04 — سجل التجارب الكامل (Live Experiment Ledger)

> آخر تحديث تلقائي: `2026-12-02 19:43 UTC` | مرتّب تنازليًا حسب **Validation Macro F1** (المقياس الأساسي؛ جميع تجارب الاختيار والتحسين تتم على Validation فقط دون لمس Test).

| Run Name | Model | Text | FT Mode | Loss | MaxLen | Seed | Val Macro F1 | Val WF1 | Val Acc | Val ECE (Cal) | Test Macro F1 | Test Acc | Time |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `saudibert_yemeni_hpo_trial_04` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5741** | 0.7019 | 0.7027 | 0.0372 | *(Val-only)* | — | 342s |
| `saudibert_yemeni_hpo_trial_02` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5721** | 0.6927 | 0.6901 | 0.0218 | *(Val-only)* | — | 304s |
| `saudibert_yemeni_hpo_trial_01` | `SaudiBERT` | `text_conservative` | `full` | `weighted_ce` | 128 | 42 | **0.5647** | 0.6941 | 0.6896 | 0.0300 | *(Val-only)* | — | 338s |
| `ablation_prep_saudibert_conservative` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5609** | 0.7045 | 0.7088 | 0.0293 | *(Val-only)* | — | 340s |
| `ablation_len_saudibert_conservative_96` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 96 | 42 | **0.5607** | 0.7090 | 0.7115 | 0.0306 | *(Val-only)* | — | 332s |
| `ablation_prep_saudibert_broad` | `SaudiBERT` | `text_broad` | `full` | `cross_entropy` | 128 | 42 | **0.5594** | 0.7093 | 0.7112 | 0.0298 | *(Val-only)* | — | 338s |
| `saudibert_yemeni_hpo_trial_05` | `SaudiBERT` | `text_conservative` | `full` | `weighted_ce` | 128 | 42 | **0.5589** | 0.6886 | 0.6864 | 0.0301 | *(Val-only)* | — | 314s |
| `ablation_len_saudibert_conservative_256` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 256 | 42 | **0.5400** | 0.7048 | 0.7089 | 0.0355 | *(Val-only)* | — | 497s |
| `ablation_prep_saudibert_raw` | `SaudiBERT` | `text_raw` | `full` | `cross_entropy` | 128 | 42 | **0.5365** | 0.7076 | 0.7117 | 0.0290 | *(Val-only)* | — | 346s |
| `ablation_prep_saudibert_moderate` | `SaudiBERT` | `text_moderate` | `full` | `cross_entropy` | 128 | 42 | **0.5362** | 0.7026 | 0.7073 | 0.0299 | *(Val-only)* | — | 340s |
| `saudibert_yemeni_hpo_trial_00` | `SaudiBERT` | `text_conservative` | `full` | `label_smoothing` | 128 | 42 | **0.5350** | 0.7041 | 0.7088 | 0.0371 | *(Val-only)* | — | 306s |
| `saudibert_yemeni_hpo_trial_03` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5218** | 0.6977 | 0.7035 | 0.0338 | *(Val-only)* | — | 305s |
