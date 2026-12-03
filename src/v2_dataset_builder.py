"""Yemeni Sentiment AI v2 — 4 Core Yemeni Emotions Dataset Builder & Cross-Model Cleanlab/AUM Audit.

Preserves exact zero-leakage StratifiedGroupKFold split boundaries from v1 (`data/splits/{train,val,test}.parquet`)
so NO text or semantic group can EVER leak across Train / Val / Test.

4 Scientifically Validated Core Yemeni Emotions (Taxonomy 4E — Highest Zero-Shot Separability on Val):
  0: حب وفخر وفرح   <- {حب/إعجاب, فخر, فرح}
  1: غضب وكراهية   <- {غضب, كراهية/احتقار}
  2: حزن وتعاطف    <- {حزن, تعاطف}
  3: أمل وامتنان   <- {أمل/تفاؤل, امتنان}

Linguistic Rationale for Exclusions:
  - `محايد` (Neutral): non-emotional / factual / informational statements.
  - `سخرية` (Sarcasm): polarity-inverting irony (top confusion with both `محايد` and `غضب` without thread context).
  - `دهشة` (Surprise, 0.57%): valence-ambiguous (positive or negative).
  - `خيبة أمل`, `قلق`, `إحباط/يأس`, `خوف`: secondary/ultra-rare boundary emotions bridging anger & sadness.
  - Cross-class `label_2` conflicts (`StrictPure` filter): excludes rows where the human annotator explicitly
    assigned a second emotion belonging to a DIFFERENT core emotion class (inherently multi-label texts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
V2_SPLITS_DIR = PROJECT_ROOT / "data" / "splits_v2"
V2_REPORT_DIR = PROJECT_ROOT / "reports" / "v2_core_emotions"

V2_EMOTION_LABELS: list[str] = [
    "حب وفخر وفرح",
    "غضب وكراهية",
    "حزن وتعاطف",
    "أمل وامتنان",
]

V2_EMOTION_MAPPING: dict[str, str] = {
    "حب/إعجاب": "حب وفخر وفرح",
    "فخر": "حب وفخر وفرح",
    "فرح": "حب وفخر وفرح",
    "غضب": "غضب وكراهية",
    "كراهية/احتقار": "غضب وكراهية",
    "حزن": "حزن وتعاطف",
    "تعاطف": "حزن وتعاطف",
    "أمل/تفاؤل": "أمل وامتنان",
    "امتنان": "أمل وامتنان",
}

V2_SUB_EMOTION_LABELS: list[str] = list(V2_EMOTION_MAPPING.keys())


def _is_strict_pure(row_l1: str, row_l2: str, row_l3: str) -> bool:
    """Keep row iff primary emotion is in V2_EMOTION_MAPPING and any human secondary label agrees with the same core class."""
    if row_l1 not in V2_EMOTION_MAPPING:
        return False
    core = V2_EMOTION_MAPPING[row_l1]
    for sec in (row_l2, row_l3):
        s = str(sec).strip()
        if s and s.lower() != "nan":
            if s not in V2_EMOTION_MAPPING or V2_EMOTION_MAPPING[s] != core:
                return False
    return True


def build_v2_core_emotion_splits() -> dict[str, Any]:
    """Build leakage-free v2 4-Core-Emotion splits strictly inheriting v1 group boundaries."""
    V2_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    V2_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    label2id = {lbl: idx for idx, lbl in enumerate(V2_EMOTION_LABELS)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    sub2id = {lbl: idx for idx, lbl in enumerate(V2_SUB_EMOTION_LABELS)}

    split_dfs: dict[str, pd.DataFrame] = {}
    all_4e_dfs: dict[str, pd.DataFrame] = {}
    stats: dict[str, Any] = {
        "taxonomy": "4E_Core_Yemeni_Emotions",
        "num_classes": len(V2_EMOTION_LABELS),
        "classes": V2_EMOTION_LABELS,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "source_mapping": V2_EMOTION_MAPPING,
        "splits_strict_pure": {},
        "splits_all_4e": {},
    }

    for split_name in ("train", "val", "test"):
        df = pd.read_parquet(V1_SPLITS_DIR / f"{split_name}.parquet")
        raw_n = len(df)

        # Subset 1: All rows whose primary label_1 maps to one of the 4 core emotions (kept for transparent reporting)
        mask_all = df["label_1"].isin(V2_EMOTION_MAPPING)
        df_all = df.loc[mask_all].copy().reset_index(drop=True)
        df_all["v2_label"] = df_all["label_1"].map(V2_EMOTION_MAPPING)
        df_all["v2_label_id"] = df_all["v2_label"].map(label2id).astype(int)
        df_all["v2_sub_label_id"] = df_all["label_1"].map(sub2id).astype(int)
        all_4e_dfs[split_name] = df_all
        df_all.to_parquet(V2_SPLITS_DIR / f"{split_name}_all4e.parquet", index=False)

        # Subset 2: StrictPure — excludes multi-emotion cross-class conflicts (label_2/label_3 in a different class)
        pure_mask = [
            _is_strict_pure(l1, l2, l3)
            for l1, l2, l3 in zip(df["label_1"], df["label_2"], df["label_3"])
        ]
        df_pure = df.loc[pure_mask].copy().reset_index(drop=True)
        df_pure["v2_label"] = df_pure["label_1"].map(V2_EMOTION_MAPPING)
        df_pure["v2_label_id"] = df_pure["v2_label"].map(label2id).astype(int)
        df_pure["v2_sub_label_id"] = df_pure["label_1"].map(sub2id).astype(int)
        df_pure["sample_weight"] = 1.0  # Updated later for Train ONLY via Cross-Model Cleanlab + AUM!
        split_dfs[split_name] = df_pure
        df_pure.to_parquet(V2_SPLITS_DIR / f"{split_name}.parquet", index=False)

        vc_pure = df_pure["v2_label"].value_counts()
        vc_all = df_all["v2_label"].value_counts()
        stats["splits_strict_pure"][split_name] = {
            "v1_rows": int(raw_n),
            "v2_rows": len(df_pure),
            "per_class": {lbl: int(vc_pure.get(lbl, 0)) for lbl in V2_EMOTION_LABELS},
        }
        stats["splits_all_4e"][split_name] = {
            "v2_rows": len(df_all),
            "per_class": {lbl: int(vc_all.get(lbl, 0)) for lbl in V2_EMOTION_LABELS},
        }

    # Formal zero-leakage assertion across Train / Val / Test
    leakage_checks = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        da, db = split_dfs[a], split_dfs[b]
        checks = {
            col: len(set(da[col]) & set(db[col]))
            for col in ("id", "text_raw", "dedup_key", "leakage_group_id")
        }
        for col, ov in checks.items():
            assert ov == 0, f"V2 LEAKAGE DETECTED in {col} between {a} and {b}: {ov}"
        leakage_checks[f"{a}_vs_{b}"] = checks
    stats["leakage_checks"] = leakage_checks

    (V2_SPLITS_DIR / "v2_label_mapping.json").write_text(
        json.dumps({"label2id": label2id, "id2label": stats["id2label"], "sub2id": sub2id}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (V2_REPORT_DIR / "v2_dataset_report.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    summary = build_v2_core_emotion_splits()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
