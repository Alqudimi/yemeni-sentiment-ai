"""Phases 3, 4 & 5: Reproducible Dataset Construction & Leakage-Free Stratified Group Splitting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.constants import CANONICAL_LABELS
from src.deduplication import run_deduplication_analysis
from src.preprocessing import YemeniTextPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "yemeni_sentiment_verified.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")


def create_stratified_group_splits(
    df: pd.DataFrame,
    label_col: str = "label_id",
    group_col: str = "leakage_group_id",
    seed: int = 42,
) -> pd.DataFrame:
    """Create 80% Train / 10% Validation / 10% Test using StratifiedGroupKFold (10 folds).

    - Fold 0 -> Test (10%, strictly isolated)
    - Fold 1 -> Validation (10%)
    - Folds 2..9 -> Train (80%)
    Ensures:
      1. Exact class stratification across all 16 classes (even rare `خوف` n~91 -> ~9 test, ~9 val, ~73 train).
      2. Zero leakage across splits for all semantic near-duplicate groups (cos >= 0.95).
      3. Deterministic reproducibility.
    """
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df[label_col], df[group_col])):
        fold_ids[val_idx] = fold_idx

    df = df.copy()
    df["split"] = np.where(fold_ids == 0, "test", np.where(fold_ids == 1, "val", "train"))

    # Also assign 5-fold CV IDs strictly inside train (for OOF / CV experiments without touching test)
    train_mask = df["split"] == "train"
    train_df = df.loc[train_mask]
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_folds = np.full(len(df), -1, dtype=np.int32)
    train_positions = np.where(train_mask)[0]
    for f_i, (_, v_rel) in enumerate(sgkf5.split(train_df, train_df[label_col], train_df[group_col])):
        cv_folds[train_positions[v_rel]] = f_i
    df["train_cv_fold"] = cv_folds
    return df


def verify_zero_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Formally assert zero overlap in IDs, exact texts, normalized dedup keys, and leakage groups across splits."""
    splits = {name: df[df["split"] == name] for name in ("train", "val", "test")}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    checks: dict[str, Any] = {}
    for a, b in pairs:
        da, db = splits[a], splits[b]
        id_ov = len(set(da["id"]) & set(db["id"]))
        raw_ov = len(set(da["text_raw"]) & set(db["text_raw"]))
        key_ov = len(set(da["dedup_key"]) & set(db["dedup_key"]))
        grp_ov = len(set(da["leakage_group_id"]) & set(db["leakage_group_id"]))
        checks[f"{a}_vs_{b}"] = {
            "id_overlap": id_ov,
            "raw_text_overlap": raw_ov,
            "dedup_key_overlap": key_ov,
            "leakage_group_overlap": grp_ov,
        }
        assert id_ov == 0, f"ID leakage between {a} and {b}!"
        assert raw_ov == 0, f"Raw text leakage between {a} and {b}!"
        assert key_ov == 0, f"Normalized key leakage between {a} and {b}!"
        assert grp_ov == 0, f"Semantic group leakage between {a} and {b}!"
    return checks


def build_datasets(
    remove_cosine_threshold: float = 0.985,
    group_cosine_threshold: float = 0.95,
    min_chars_semantic: int = 25,
    drop_zero_arabic_non_emoji: bool = True,
) -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RAW_CSV, keep_default_na=False)
    embeddings = np.load(INTERIM_DIR / "embeddings_minilm.npy")
    assert len(raw_df) == len(embeddings), "Mismatch between raw_df and embeddings!"

    step_counts = [{"step": "0_raw_loaded", "rows": int(len(raw_df))}]

    # Step 1: Deduplication & semantic leakage grouping (operates on full raw_df + aligned embeddings)
    kept_df, excluded_dedup_df, dedup_report = run_deduplication_analysis(
        raw_df,
        embeddings,
        remove_cosine_threshold=remove_cosine_threshold,
        group_cosine_threshold=group_cosine_threshold,
        min_chars_semantic=min_chars_semantic,
    )
    step_counts.append({"step": "1_after_exact_and_near_deduplication", "rows": int(len(kept_df))})

    # Step 2: Filter provably non-Arabic & non-meaningful noise if present
    extra_excluded = []
    if drop_zero_arabic_non_emoji:
        has_arabic = kept_df["text"].astype(str).apply(lambda s: bool(ARABIC_RE.search(s)))
        no_ar_df = kept_df[~has_arabic].copy()
        if len(no_ar_df) > 0:
            no_ar_df["exclusion_reason"] = "zero_arabic_characters"
            extra_excluded.append(no_ar_df[["id", "text", "label_1", "label_2", "label_3", "exclusion_reason"]])
            kept_df = kept_df[has_arabic].reset_index(drop=True)
    step_counts.append({"step": "2_after_zero_arabic_filter", "rows": int(len(kept_df))})

    all_excluded_df = pd.concat([excluded_dedup_df] + extra_excluded, ignore_index=True) if extra_excluded else excluded_dedup_df
    all_excluded_df.to_csv(REPORT_DIR / "all_excluded_records.csv", index=False)

    # Step 3: Generate all 4 text representation columns while preserving `text_raw`
    kept_df = kept_df.rename(columns={"text": "text_raw"})
    for strat in ("conservative", "moderate", "broad"):
        pp = YemeniTextPreprocessor(strategy=strat)
        kept_df[f"text_{strat}"] = kept_df["text_raw"].apply(pp.clean)

    # Canonical label mapping (sorted by frequency in raw data = CANONICAL_LABELS)
    label2id = {lbl: idx for idx, lbl in enumerate(CANONICAL_LABELS)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    kept_df["label_id"] = kept_df["label_1"].map(label2id).astype(int)

    # Merge Cleanlab audit metadata (for analysis only — NEVER modifies labels)
    cl_path = INTERIM_DIR / "cleanlab_audit.parquet"
    if cl_path.exists():
        cl_df = pd.read_parquet(cl_path)
        kept_df = kept_df.merge(cl_df, on="id", how="left")

    # Step 4: Stratified Group Split (80 / 10 / 10)
    full_df = create_stratified_group_splits(kept_df, label_col="label_id", group_col="leakage_group_id", seed=42)
    leakage_checks = verify_zero_leakage(full_df)

    # Save processed full dataset & splits
    full_df.to_parquet(PROCESSED_DIR / "yemeni_sentiment_cleaned.parquet", index=False)
    for split_name in ("train", "val", "test"):
        sub = full_df[full_df["split"] == split_name].reset_index(drop=True)
        sub.to_parquet(SPLITS_DIR / f"{split_name}.parquet", index=False)

    label_map_payload = {"label2id": label2id, "id2label": {str(k): v for k, v in id2label.items()}}
    (PROCESSED_DIR / "label_mapping.json").write_text(
        json.dumps(label_map_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Build comparison report (raw vs cleaned vs splits)
    split_summary = {}
    for split_name in ("train", "val", "test"):
        sub = full_df[full_df["split"] == split_name]
        vc = sub["label_1"].value_counts()
        split_summary[split_name] = {
            "count": int(len(sub)),
            "pct": round(100.0 * len(sub) / len(full_df), 2),
            "per_class": {lbl: int(vc.get(lbl, 0)) for lbl in CANONICAL_LABELS},
        }

    summary = {
        "step_counts": step_counts,
        "total_excluded": int(len(all_excluded_df)),
        "exclusion_reasons": all_excluded_df["exclusion_reason"].value_counts().to_dict(),
        "split_strategy": "StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) grouped by semantic similarity connected components (cos >= 0.95) -> 80% Train / 10% Val / 10% Test",
        "leakage_checks": leakage_checks,
        "splits": split_summary,
    }
    (REPORT_DIR / "dataset_build_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Phases 3, 4 & 5: Dataset Cleaning, Comparison & Leakage-Free Splitting Report",
        "",
        "## 1. Record Counts Before & After Each Step",
        "| Pipeline Step | Records | Delta |",
        "|---|---:|---:|",
    ]
    prev = step_counts[0]["rows"]
    for sc in step_counts:
        delta = sc["rows"] - prev
        md.append(f"| `{sc['step']}` | {sc['rows']:,} | {delta:+,} |")
        prev = sc["rows"]

    md.extend(
        [
            "",
            "## 2. Exclusion Audit Summary",
            "| Reason | Excluded Count |",
            "|---|---:|",
        ]
    )
    for r, c in summary["exclusion_reasons"].items():
        md.append(f"| `{r}` | {c:,} |")

    md.extend(
        [
            "",
            "## 3. Leakage-Free Split Distribution (Train / Val / Test)",
            f"- **Strategy**: `{summary['split_strategy']}`",
            f"- **Formal Leakage Verification**: All ID, raw text, normalized key, and semantic group overlaps across Train/Val/Test = **0** (PASSED).",
            "",
            "| Class (`label_1`) | Raw | Cleaned Total | Train (80%) | Val (10%) | Test (10%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    raw_vc = raw_df["label_1"].value_counts()
    clean_vc = full_df["label_1"].value_counts()
    for lbl in CANONICAL_LABELS:
        md.append(
            f"| `{lbl}` | {int(raw_vc.get(lbl, 0)):,} | {int(clean_vc.get(lbl, 0)):,} | "
            f"{split_summary['train']['per_class'][lbl]:,} | "
            f"{split_summary['val']['per_class'][lbl]:,} | "
            f"{split_summary['test']['per_class'][lbl]:,} |"
        )
    md.append(
        f"| **TOTAL** | **{len(raw_df):,}** | **{len(full_df):,}** | "
        f"**{split_summary['train']['count']:,}** | "
        f"**{split_summary['val']['count']:,}** | "
        f"**{split_summary['test']['count']:,}** |"
    )

    (REPORT_DIR / "dataset_build_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> None:
    summary = build_datasets()
    print(json.dumps(
        {
            "step_counts": summary["step_counts"],
            "total_excluded": summary["total_excluded"],
            "exclusion_reasons": summary["exclusion_reasons"],
            "leakage_checks": summary["leakage_checks"],
            "split_sizes": {k: v["count"] for k, v in summary["splits"].items()},
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
