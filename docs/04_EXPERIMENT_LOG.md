# 04 — سجل التجارب الكامل (Live Experiment Ledger)

> آخر تحديث تلقائي: `2026-12-03 19:53 UTC` | مرتّب تنازليًا حسب **Validation Macro F1** (المقياس الأساسي؛ جميع تجارب الاختيار والتحسين تتم على Validation فقط دون لمس Test).

| Run Name | Model | Text | FT Mode | Loss | MaxLen | Seed | Val Macro F1 | Val WF1 | Val Acc | Val ECE (Cal) | Test Macro F1 | Test Acc | Time |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bench_saudibert_seed2026` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 2026 | **0.5743** | 0.7024 | 0.7000 | 0.0254 | 0.5343 | 0.6819 | 512s |
| `saudibert_yemeni_hpo_trial_04` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5741** | 0.7019 | 0.7027 | 0.0372 | *(Val-only)* | — | 342s |
| `bench_marbertv2_seed2026` | `MARBERTv2` | `text_conservative` | `full` | `focal` | 128 | 2026 | **0.5723** | 0.6974 | 0.6940 | 0.0271 | 0.5313 | 0.6879 | 474s |
| `saudibert_yemeni_hpo_trial_02` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5721** | 0.6927 | 0.6901 | 0.0218 | *(Val-only)* | — | 304s |
| `adv_ft_saudibert_gradual_unfreeze` | `SaudiBERT` | `text_conservative` | `gradual_unfreeze` | `focal` | 128 | 42 | **0.5679** | 0.7014 | 0.6990 | 0.0258 | *(Val-only)* | — | 341s |
| `bench_marbertv2_seed42` | `MARBERTv2` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5678** | 0.6950 | 0.6908 | 0.0241 | 0.5349 | 0.6865 | 587s |
| `adv_ft_saudibert_freeze_bottom_6` | `SaudiBERT` | `text_conservative` | `freeze_bottom_6` | `focal` | 128 | 42 | **0.5670** | 0.6950 | 0.6923 | 0.0308 | *(Val-only)* | — | 265s |
| `adv_loss_saudibert_focal_loss` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5663** | 0.7014 | 0.6993 | 0.0294 | *(Val-only)* | — | 332s |
| `bench_saudibert_seed102` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 102 | **0.5662** | 0.6972 | 0.6961 | 0.0305 | 0.5243 | 0.6759 | 470s |
| `adv_dapt_saudibert_ft` | `saudibert_yemeni_dapt_mlm` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5653** | 0.7037 | 0.7006 | 0.0331 | *(Val-only)* | — | 433s |
| `saudibert_yemeni_hpo_trial_01` | `SaudiBERT` | `text_conservative` | `full` | `weighted_ce` | 128 | 42 | **0.5647** | 0.6941 | 0.6896 | 0.0300 | *(Val-only)* | — | 338s |
| `bench_marbertv2_seed102` | `MARBERTv2` | `text_conservative` | `full` | `focal` | 128 | 102 | **0.5641** | 0.6948 | 0.6917 | 0.0229 | 0.5361 | 0.6875 | 461s |
| `bench_saudibert_seed42` | `SaudiBERT` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5625** | 0.6993 | 0.6972 | 0.0291 | 0.5278 | 0.6803 | 491s |
| `adv_loss_saudibert_weighted_ce_sqrt` | `SaudiBERT` | `text_conservative` | `full` | `weighted_ce` | 128 | 42 | **0.5610** | 0.6984 | 0.6949 | 0.0345 | *(Val-only)* | — | 332s |
| `ablation_prep_saudibert_conservative` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5609** | 0.7045 | 0.7088 | 0.0293 | *(Val-only)* | — | 340s |
| `ablation_len_saudibert_conservative_96` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 96 | 42 | **0.5607** | 0.7090 | 0.7115 | 0.0306 | *(Val-only)* | — | 332s |
| `adv_ft_saudibert_lora_r16` | `SaudiBERT` | `text_conservative` | `lora` | `focal` | 128 | 42 | **0.5602** | 0.6894 | 0.6864 | 0.0167 | *(Val-only)* | — | 508s |
| `ablation_prep_saudibert_broad` | `SaudiBERT` | `text_broad` | `full` | `cross_entropy` | 128 | 42 | **0.5594** | 0.7093 | 0.7112 | 0.0298 | *(Val-only)* | — | 338s |
| `adv_loss_saudibert_cross_entropy` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5590** | 0.7035 | 0.7058 | 0.0284 | *(Val-only)* | — | 334s |
| `saudibert_yemeni_hpo_trial_05` | `SaudiBERT` | `text_conservative` | `full` | `weighted_ce` | 128 | 42 | **0.5589** | 0.6886 | 0.6864 | 0.0301 | *(Val-only)* | — | 314s |
| `adv_loss_saudibert_label_smoothing` | `SaudiBERT` | `text_conservative` | `full` | `label_smoothing` | 128 | 42 | **0.5583** | 0.7027 | 0.7047 | 0.0393 | *(Val-only)* | — | 372s |
| `adv_loss_saudibert_weighted_sampler_ce` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5485** | 0.6972 | 0.6926 | 0.0333 | *(Val-only)* | — | 343s |
| `bench_arabertv02_seed102` | `bert-base-arabertv02` | `text_conservative` | `full` | `focal` | 128 | 102 | **0.5436** | 0.6758 | 0.6721 | 0.0283 | 0.5218 | 0.6586 | 427s |
| `bench_arabertv02_seed42` | `bert-base-arabertv02` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5416** | 0.6811 | 0.6783 | 0.0260 | 0.5111 | 0.6622 | 439s |
| `bench_arabertv02_seed2026` | `bert-base-arabertv02` | `text_conservative` | `full` | `focal` | 128 | 2026 | **0.5408** | 0.6817 | 0.6787 | 0.0298 | 0.5134 | 0.6614 | 439s |
| `ablation_len_saudibert_conservative_256` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 256 | 42 | **0.5400** | 0.7048 | 0.7089 | 0.0355 | *(Val-only)* | — | 497s |
| `bench_camelbert_mix_seed42` | `bert-base-arabic-camelbert-mix` | `text_conservative` | `full` | `focal` | 128 | 42 | **0.5377** | 0.6802 | 0.6784 | 0.0268 | 0.4985 | 0.6589 | 382s |
| `ablation_prep_saudibert_raw` | `SaudiBERT` | `text_raw` | `full` | `cross_entropy` | 128 | 42 | **0.5365** | 0.7076 | 0.7117 | 0.0290 | *(Val-only)* | — | 346s |
| `ablation_prep_saudibert_moderate` | `SaudiBERT` | `text_moderate` | `full` | `cross_entropy` | 128 | 42 | **0.5362** | 0.7026 | 0.7073 | 0.0299 | *(Val-only)* | — | 340s |
| `saudibert_yemeni_hpo_trial_00` | `SaudiBERT` | `text_conservative` | `full` | `label_smoothing` | 128 | 42 | **0.5350** | 0.7041 | 0.7088 | 0.0371 | *(Val-only)* | — | 306s |
| `bench_camelbert_mix_seed2026` | `bert-base-arabic-camelbert-mix` | `text_conservative` | `full` | `focal` | 128 | 2026 | **0.5326** | 0.6719 | 0.6709 | 0.0356 | 0.4956 | 0.6551 | 381s |
| `bench_camelbert_mix_seed102` | `bert-base-arabic-camelbert-mix` | `text_conservative` | `full` | `focal` | 128 | 102 | **0.5299** | 0.6787 | 0.6762 | 0.0359 | 0.4904 | 0.6559 | 371s |
| `saudibert_yemeni_hpo_trial_03` | `SaudiBERT` | `text_conservative` | `full` | `cross_entropy` | 128 | 42 | **0.5218** | 0.6977 | 0.7035 | 0.0338 | *(Val-only)* | — | 305s |
