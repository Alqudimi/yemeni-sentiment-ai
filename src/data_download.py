"""Phase 1: Dataset Discovery, Download, Integrity Verification & Initial Exploration."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_analysis"

DATASET_REPO = "eng7mi/yemeni-sentiment"
CANDIDATE_MODELS = [
    "faisalq/SaudiBERT",
    "UBC-NLP/MARBERTv2",
    "aubmindlab/bert-base-arabertv02",
    "CAMeL-Lab/bert-base-arabic-camelbert-mix",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_models_metadata(api: HfApi) -> dict[str, Any]:
    """Inspect model repos, commits, licenses, and availability."""
    results: dict[str, Any] = {}
    for model_id in CANDIDATE_MODELS:
        try:
            info = api.model_info(model_id)
            card_data = getattr(info, "card_data", None)
            license_val = None
            if card_data is not None:
                license_val = getattr(card_data, "license", None)
                if license_val is None and isinstance(card_data, dict):
                    license_val = card_data.get("license")
            tags = list(getattr(info, "tags", []) or [])
            license_tags = [t for t in tags if t.startswith("license:")]
            results[model_id] = {
                "available": True,
                "sha": info.sha,
                "gated": getattr(info, "gated", False),
                "private": getattr(info, "private", False),
                "license": license_val,
                "license_tags": license_tags,
                "downloads": getattr(info, "downloads", None),
                "library_name": getattr(info, "library_name", None),
                "siblings": [s.rfilename for s in (info.siblings or [])][:25],
            }
        except Exception as e:
            results[model_id] = {"available": False, "error": f"{type(e).__name__}: {e}"}
    return results


def download_dataset_repo() -> dict[str, Any]:
    """Inspect and download all files from the Hugging Face dataset repository."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)

    repo_info = api.dataset_info(DATASET_REPO, files_metadata=True)
    files = api.list_repo_files(repo_id=DATASET_REPO, repo_type="dataset")
    commit_sha = repo_info.sha
    card_data = getattr(repo_info, "card_data", None)
    ds_license = None
    if card_data is not None:
        ds_license = getattr(card_data, "license", None)
        if ds_license is None and isinstance(card_data, dict):
            ds_license = card_data.get("license")
    ds_tags = list(getattr(repo_info, "tags", []) or [])

    downloaded_files: list[dict[str, Any]] = []
    for rel_path in files:
        if rel_path.startswith(".git"):
            continue
        local_path = Path(
            hf_hub_download(
                repo_id=DATASET_REPO,
                filename=rel_path,
                repo_type="dataset",
                revision=commit_sha,
                local_dir=str(RAW_DIR),
                token=token,
            )
        )
        stat = local_path.stat()
        downloaded_files.append(
            {
                "repo_path": rel_path,
                "local_path": str(local_path),
                "size_bytes": stat.st_size,
                "sha256": sha256_file(local_path),
            }
        )

    models_meta = inspect_models_metadata(api)

    manifest = {
        "dataset_repo": DATASET_REPO,
        "commit_sha": commit_sha,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": ds_license,
        "tags": ds_tags,
        "repo_files": files,
        "downloaded_files": downloaded_files,
        "candidate_models": models_meta,
    }
    manifest_path = RAW_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_raw_tables(manifest: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Dynamically load all data files in data/raw without prior format assumptions."""
    tables: dict[str, pd.DataFrame] = {}
    for fmeta in manifest["downloaded_files"]:
        rel = fmeta["repo_path"]
        p = Path(fmeta["local_path"])
        suffix = p.suffix.lower()
        if suffix in {".md", ".txt", ".gitattributes", ".yaml", ".yml", ".py"}:
            continue
        try:
            if suffix == ".parquet":
                df = pd.read_parquet(p)
            elif suffix == ".csv":
                df = pd.read_csv(p, keep_default_na=False)
            elif suffix == ".tsv":
                df = pd.read_csv(p, sep="\t", keep_default_na=False)
            elif suffix == ".jsonl":
                df = pd.read_json(p, lines=True)
            elif suffix == ".json":
                df = pd.read_json(p)
            elif suffix in {".xlsx", ".xls"}:
                df = pd.read_excel(p)
            else:
                print(f"[INFO] Skipping non-tabular file: {rel}")
                continue
            tables[rel] = df
        except Exception as e:
            print(f"[WARN] Failed to load {rel}: {e}")
    return tables


def detect_text_and_label_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Heuristically identify text and label columns from actual DataFrame contents."""
    text_candidates = []
    label_candidates = []
    for col in df.columns:
        cl = str(col).lower()
        s = df[col].dropna()
        nunique = s.nunique()
        if any(k in cl for k in ["text", "tweet", "comment", "review", "sentence", "content", "post", "body", "utterance"]):
            text_candidates.append((col, s.astype(str).str.len().mean() if len(s) else 0))
        elif any(k in cl for k in ["label", "sentiment", "class", "target", "polarity", "category", "emotion"]):
            label_candidates.append((col, nunique))

    text_col = max(text_candidates, key=lambda x: x[1])[0] if text_candidates else None
    label_col = min(label_candidates, key=lambda x: x[1])[0] if label_candidates else None

    # Fallback by content inspection if column names are non-standard
    if text_col is None:
        str_cols = [
            (c, df[c].dropna().astype(str).str.len().mean())
            for c in df.columns
            if df[c].dtype == object or str(df[c].dtype) == "string"
        ]
        if str_cols:
            text_col = max(str_cols, key=lambda x: x[1])[0]
    if label_col is None:
        rem = [(c, df[c].dropna().nunique()) for c in df.columns if c != text_col]
        rem = [x for x in rem if 2 <= x[1] <= 20]
        if rem:
            label_col = min(rem, key=lambda x: x[1])[0]
    return text_col, label_col


def compute_distribution_stats(series: pd.Series) -> dict[str, float]:
    arr = series.to_numpy(dtype=float)
    if len(arr) == 0:
        return {}
    return {
        "min": float(np.min(arr)),
        "p5": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def analyze_and_report(manifest: dict[str, Any], tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    readme_text = ""
    for fmeta in manifest["downloaded_files"]:
        if Path(fmeta["repo_path"]).name.lower() == "readme.md":
            readme_text = Path(fmeta["local_path"]).read_text(encoding="utf-8", errors="replace")
            break

    per_file_summary: dict[str, Any] = {}
    combined_frames = []
    for rel, df in tables.items():
        text_col, label_col = detect_text_and_label_columns(df)
        dfc = df.copy()
        dfc["__source_file__"] = rel
        combined_frames.append(dfc)

        per_file_summary[rel] = {
            "rows": int(len(df)),
            "columns": {str(c): str(df[c].dtype) for c in df.columns},
            "detected_text_col": text_col,
            "detected_label_col": label_col,
            "null_counts": {str(c): int(df[c].isna().sum()) for c in df.columns},
        }

    # Combine if schemas match, else analyze primary table
    all_df = pd.concat(combined_frames, ignore_index=True) if combined_frames else pd.DataFrame()
    text_col, label_col = detect_text_and_label_columns(all_df) if len(all_df) else (None, None)

    has_predefined_splits = len(tables) > 1 or any(
        any(k in rel.lower() for k in ["train", "val", "valid", "dev", "test"]) for rel in tables
    )

    summary: dict[str, Any] = {
        "dataset_repo": manifest["dataset_repo"],
        "commit_sha": manifest["commit_sha"],
        "downloaded_at_utc": manifest["downloaded_at_utc"],
        "license": manifest["license"],
        "has_predefined_splits": has_predefined_splits,
        "files_summary": per_file_summary,
        "total_records": int(len(all_df)),
        "detected_text_col": text_col,
        "detected_label_col": label_col,
    }

    md_lines = [
        "# Phase 1: Initial Dataset Discovery & Exploration Report",
        "",
        f"- **Dataset Repository**: `{manifest['dataset_repo']}`",
        f"- **Commit SHA**: `{manifest['commit_sha']}`",
        f"- **Downloaded At (UTC)**: `{manifest['downloaded_at_utc']}`",
        f"- **Dataset License Metadata**: `{manifest['license']}` (Tags: `{manifest['tags']}`)",
        f"- **Predefined Splits Detected**: `{has_predefined_splits}`",
        "",
        "## 1. Repository Files & Integrity (SHA-256)",
        "| File | Size (bytes) | SHA-256 (prefix) |",
        "|---|---:|---|",
    ]
    for f in manifest["downloaded_files"]:
        md_lines.append(f"| `{f['repo_path']}` | {f['size_bytes']:,} | `{f['sha256'][:16]}...` |")

    md_lines.extend(["", "## 2. Dataset Card (README.md)", "```markdown", readme_text[:6000], "```", ""])

    md_lines.extend(["## 3. Per-File Schema Summary"])
    for rel, info in per_file_summary.items():
        md_lines.append(f"### `{rel}` ({info['rows']:,} rows)")
        md_lines.append(f"- Columns & dtypes: `{info['columns']}`")
        md_lines.append(f"- Detected text column: `{info['detected_text_col']}` | Detected label column: `{info['detected_label_col']}`")
        md_lines.append(f"- Null counts: `{info['null_counts']}`")

    if len(all_df) > 0 and text_col is not None:
        raw_texts = all_df[text_col]
        is_null_or_empty = raw_texts.isna() | (raw_texts.astype(str).str.strip() == "")
        valid_texts = raw_texts[~is_null_or_empty].astype(str)
        exact_row_dups = int(all_df.drop(columns=["__source_file__"]).duplicated().sum())
        exact_text_dups = int(valid_texts.duplicated().sum())

        char_lens = valid_texts.str.len()
        word_lens = valid_texts.str.split().str.len()
        char_stats = compute_distribution_stats(char_lens)
        word_stats = compute_distribution_stats(word_lens)

        # Common tokens & bigrams
        tokens = []
        bigrams = []
        for t in valid_texts:
            ws = re.findall(r"[\u0600-\u06FFa-zA-Z0-9_]+", t)
            tokens.extend(ws)
            bigrams.extend(zip(ws, ws[1:]))
        top_words = Counter(tokens).most_common(30)
        top_bigrams = [(" ".join(bg), c) for bg, c in Counter(bigrams).most_common(20)]

        label_dist = {}
        conflicting_texts = 0
        examples_by_label: dict[str, list[str]] = {}
        if label_col is not None:
            vc = all_df[label_col].value_counts(dropna=False)
            for k, v in vc.items():
                label_dist[str(k)] = {
                    "count": int(v),
                    "pct": round(100.0 * int(v) / len(all_df), 2),
                }
            # Check conflicting labels for identical exact text
            grp = all_df[~is_null_or_empty].groupby(text_col)[label_col].nunique()
            conflicting_texts = int((grp > 1).sum())

            for lbl in vc.index:
                sub = all_df[(all_df[label_col] == lbl) & (~is_null_or_empty)][text_col].astype(str)
                sample_n = min(8, len(sub))
                if sample_n > 0:
                    # Pick diverse lengths
                    sub_sorted = sub.iloc[np.argsort(sub.str.len().to_numpy())]
                    idxs = np.linspace(0, len(sub_sorted) - 1, sample_n, dtype=int)
                    examples_by_label[str(lbl)] = [sub_sorted.iloc[i][:300] for i in idxs]

        summary.update(
            {
                "valid_texts": int((~is_null_or_empty).sum()),
                "empty_or_null_texts": int(is_null_or_empty.sum()),
                "exact_row_duplicates": exact_row_dups,
                "exact_text_duplicates": exact_text_dups,
                "conflicting_label_unique_texts": conflicting_texts,
                "label_distribution": label_dist,
                "char_length_stats": char_stats,
                "word_length_stats": word_stats,
                "top_words": top_words,
                "top_bigrams": top_bigrams,
                "examples_by_label": examples_by_label,
            }
        )

        md_lines.extend(
            [
                "",
                "## 4. Combined Dataset Statistics",
                f"- **Total Records**: {len(all_df):,}",
                f"- **Valid Non-Empty Texts**: {summary['valid_texts']:,}",
                f"- **Empty / Null Texts**: {summary['empty_or_null_texts']:,}",
                f"- **Exact Row Duplicates**: {exact_row_dups:,}",
                f"- **Exact Text Duplicates**: {exact_text_dups:,}",
                f"- **Unique Texts with Conflicting Labels**: {conflicting_texts:,}",
                "",
                "### Label Distribution",
                "| Label | Count | Percentage |",
                "|---|---:|---:|",
            ]
        )
        for lbl, d in label_dist.items():
            md_lines.append(f"| `{lbl}` | {d['count']:,} | {d['pct']:.2f}% |")

        md_lines.extend(
            [
                "",
                "### Text Length Distribution",
                "| Metric | Min | P5 | P25 | Median | Mean | P75 | P95 | P99 | Max |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                f"| Characters | {char_stats['min']:.0f} | {char_stats['p5']:.0f} | {char_stats['p25']:.0f} | {char_stats['median']:.0f} | {char_stats['mean']:.1f} | {char_stats['p75']:.0f} | {char_stats['p95']:.0f} | {char_stats['p99']:.0f} | {char_stats['max']:.0f} |",
                f"| Words | {word_stats['min']:.0f} | {word_stats['p5']:.0f} | {word_stats['p25']:.0f} | {word_stats['median']:.0f} | {word_stats['mean']:.1f} | {word_stats['p75']:.0f} | {word_stats['p95']:.0f} | {word_stats['p99']:.0f} | {word_stats['max']:.0f} |",
                "",
                "### Top 20 Most Frequent Words",
                ", ".join([f"`{w}` ({c})" for w, c in top_words[:20]]),
                "",
                "### Top 15 Most Frequent Bigrams",
                ", ".join([f"`{bg}` ({c})" for bg, c in top_bigrams[:15]]),
                "",
                "## 5. Diverse Real Examples by Class",
            ]
        )
        for lbl, exs in examples_by_label.items():
            md_lines.append(f"### Class: `{lbl}`")
            for idx, ex in enumerate(exs, 1):
                clean_ex = ex.replace("\n", " ↵ ")
                md_lines.append(f"{idx}. {clean_ex}")
            md_lines.append("")

    md_lines.extend(["## 6. Candidate Models Availability & License Audit"])
    md_lines.append("| Model ID | Available | Gated | License | License Tags | Commit SHA |")
    md_lines.append("|---|---|---|---|---|---|")
    for mid, m in manifest["candidate_models"].items():
        if m.get("available"):
            md_lines.append(
                f"| `{mid}` | Yes | {m.get('gated')} | `{m.get('license')}` | `{m.get('license_tags')}` | `{str(m.get('sha'))[:12]}` |"
            )
        else:
            md_lines.append(f"| `{mid}` | No | - | - | - | `{m.get('error')}` |")

    report_md = REPORT_DIR / "phase1_initial_report.md"
    report_json = REPORT_DIR / "phase1_summary.json"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    report_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    print(f"[Phase 1] Inspecting & downloading {DATASET_REPO} ...")
    manifest = download_dataset_repo()
    print(f"[Phase 1] Downloaded {len(manifest['downloaded_files'])} files at commit {manifest['commit_sha'][:12]}.")
    tables = load_raw_tables(manifest)
    print(f"[Phase 1] Loaded {len(tables)} tabular file(s): {list(tables.keys())}")
    summary = analyze_and_report(manifest, tables)
    print(json.dumps({
        "total_records": summary.get("total_records"),
        "valid_texts": summary.get("valid_texts"),
        "empty_or_null_texts": summary.get("empty_or_null_texts"),
        "exact_row_duplicates": summary.get("exact_row_duplicates"),
        "exact_text_duplicates": summary.get("exact_text_duplicates"),
        "conflicting_label_unique_texts": summary.get("conflicting_label_unique_texts"),
        "detected_text_col": summary.get("detected_text_col"),
        "detected_label_col": summary.get("detected_label_col"),
        "has_predefined_splits": summary.get("has_predefined_splits"),
        "label_distribution": summary.get("label_distribution"),
        "char_length_stats": summary.get("char_length_stats"),
        "word_length_stats": summary.get("word_length_stats"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
