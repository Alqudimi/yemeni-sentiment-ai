"""Phase 3.4: Exact Normalized Deduplication & GPU Semantic Near-Duplicate Analysis.

Evaluates multiple cosine similarity thresholds ([0.99, 0.98, 0.96, 0.94]),
exports sample pairs from each band for transparent audit, resolves exact normalized
duplicates (dropping conflicting-label groups so no noisy duplicate leaks across splits),
and computes connected-component similarity groups for leakage-free splitting.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.preprocessing import YemeniTextPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "yemeni_sentiment_verified.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def find_semantic_pairs_gpu(
    embeddings: np.ndarray,
    eligible_mask: np.ndarray,
    min_threshold: float = 0.94,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all upper-triangular pairs (i < j) among eligible rows with cosine_sim >= min_threshold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elig_indices = np.where(eligible_mask)[0]
    E_sub = embeddings[elig_indices].astype(np.float32)
    # Ensure exact unit L2 norm
    norms = np.linalg.norm(E_sub, axis=1, keepdims=True).clip(min=1e-8)
    E_sub = E_sub / norms

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    E_t = torch.from_numpy(E_sub).to(device=device, dtype=dtype)
    n = E_t.shape[0]

    all_i, all_j, all_s = [], [], []
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sims = torch.matmul(E_t[start:end], E_t.T)  # (chunk, n)
            # Zero out lower triangle & diagonal
            row_idx = torch.arange(start, end, device=device).unsqueeze(1)
            col_idx = torch.arange(n, device=device).unsqueeze(0)
            mask = (col_idx > row_idx) & (sims >= min_threshold)
            nz = torch.nonzero(mask, as_tuple=False)
            if nz.numel() > 0:
                ri = nz[:, 0] + start
                ci = nz[:, 1]
                sv = sims[nz[:, 0], nz[:, 1]].float()
                all_i.append(elig_indices[ri.cpu().numpy()])
                all_j.append(elig_indices[ci.cpu().numpy()])
                all_s.append(sv.cpu().numpy())

    if not all_i:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    return np.concatenate(all_i), np.concatenate(all_j), np.concatenate(all_s)


def run_deduplication_analysis(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    remove_cosine_threshold: float = 0.985,
    group_cosine_threshold: float = 0.95,
    min_chars_semantic: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run exact normalized dedup + multi-threshold semantic near-dup audit & safe deduplication."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    df = df.reset_index(drop=True).copy()
    df["dedup_key"] = df["text"].astype(str).apply(YemeniTextPreprocessor.canonical_dedup_key)
    char_lens = df["text"].astype(str).str.len()

    # Step 1: Exact normalized deduplication (only for non-empty dedup_key)
    exclusion_reasons: dict[int, str] = {}
    key_to_rows: dict[str, list[int]] = defaultdict(list)
    for idx, k in enumerate(df["dedup_key"]):
        if k == "":
            exclusion_reasons[idx] = "empty_after_normalization_no_alnum"
        else:
            key_to_rows[k].append(idx)

    exact_same_label_removed = 0
    exact_conflict_removed = 0
    for k, idxs in key_to_rows.items():
        if len(idxs) > 1:
            lbls = set(df.loc[idxs, "label_1"].tolist())
            if len(lbls) == 1:
                # Keep first occurrence (preferring longest raw text), drop extra identical copies
                best = max(idxs, key=lambda r: len(str(df.at[r, "text"])))
                for r in idxs:
                    if r != best:
                        exclusion_reasons[r] = "exact_normalized_duplicate_same_label"
                        exact_same_label_removed += 1
            else:
                # Conflicting labels on identical normalized text -> exclude all to prevent label noise & leakage
                for r in idxs:
                    exclusion_reasons[r] = "exact_normalized_duplicate_conflicting_label"
                    exact_conflict_removed += 1

    # Step 2: Semantic near-duplicate scan on surviving rows with len >= min_chars_semantic
    surviving_mask = np.array([i not in exclusion_reasons for i in range(len(df))], dtype=bool)
    eligible_sem_mask = surviving_mask & (char_lens.to_numpy() >= min_chars_semantic)

    print(f"[Phase 3.4] Running GPU exact cosine similarity scan on {eligible_sem_mask.sum():,} texts (len>={min_chars_semantic})...")
    pi, pj, ps = find_semantic_pairs_gpu(embeddings, eligible_sem_mask, min_threshold=0.94)
    print(f"[Phase 3.4] Found {len(ps):,} semantic pairs with cosine >= 0.94.")

    # Evaluate threshold bands transparently
    bands = [(0.99, 1.001), (0.985, 0.99), (0.98, 0.985), (0.96, 0.98), (0.94, 0.96)]
    band_stats = []
    band_samples: dict[str, list[dict[str, Any]]] = {}
    labels_arr = df["label_1"].to_numpy()
    texts_arr = df["text"].astype(str).to_numpy()

    for lo, hi in bands:
        m = (ps >= lo) & (ps < hi)
        cnt = int(m.sum())
        same_lbl_rate = float((labels_arr[pi[m]] == labels_arr[pj[m]]).mean()) if cnt > 0 else 0.0
        band_name = f"[{lo:.3f}, {min(hi, 1.0):.3f})"
        band_stats.append(
            {
                "band": band_name,
                "pair_count": cnt,
                "same_label_agreement": round(same_lbl_rate, 4),
            }
        )
        if cnt > 0:
            sel = np.where(m)[0][:8]
            band_samples[band_name] = [
                {
                    "sim": round(float(ps[k]), 4),
                    "label_a": str(labels_arr[pi[k]]),
                    "label_b": str(labels_arr[pj[k]]),
                    "text_a": texts_arr[pi[k]][:180],
                    "text_b": texts_arr[pj[k]][:180],
                }
                for k in sel
            ]

    # Step 3: Remove ultra-high similarity near-duplicates (>= remove_cosine_threshold)
    # Only drop when texts also share high token overlap (Jaccard >= 0.65) to guarantee same meaning!
    uf_remove = UnionFind(len(df))
    high_sim_idx = np.where(ps >= remove_cosine_threshold)[0]
    verified_near_dup_pairs = 0
    for k in high_sim_idx:
        a, b = int(pi[k]), int(pj[k])
        toks_a = set(df.at[a, "dedup_key"].split())
        toks_b = set(df.at[b, "dedup_key"].split())
        jacc = len(toks_a & toks_b) / max(len(toks_a | toks_b), 1)
        if jacc >= 0.65:
            uf_remove.union(a, b)
            verified_near_dup_pairs += 1

    near_groups: dict[int, list[int]] = defaultdict(list)
    for i in np.where(surviving_mask)[0]:
        near_groups[uf_remove.find(int(i))].append(int(i))

    near_same_removed = 0
    near_conflict_removed = 0
    for root, members in near_groups.items():
        if len(members) > 1:
            lbls = set(df.loc[members, "label_1"].tolist())
            if len(lbls) == 1:
                best = max(members, key=lambda r: len(str(df.at[r, "text"])))
                for r in members:
                    if r != best:
                        exclusion_reasons[r] = f"near_duplicate_cos_ge_{remove_cosine_threshold}_jacc_ge_0.65"
                        near_same_removed += 1
            else:
                # Keep none or keep majority? If 2 conflicting near-dups, keep them grouped or drop conflict
                if len(members) == 2:
                    for r in members:
                        exclusion_reasons[r] = f"near_duplicate_conflicting_label_cos_ge_{remove_cosine_threshold}"
                        near_conflict_removed += 1
                else:
                    # Drop minority conflicting entries, keep 1 canonical majority entry
                    maj_lbl = df.loc[members, "label_1"].value_counts().index[0]
                    maj_members = [r for r in members if df.at[r, "label_1"] == maj_lbl]
                    best = max(maj_members, key=lambda r: len(str(df.at[r, "text"])))
                    for r in members:
                        if r != best:
                            exclusion_reasons[r] = f"near_duplicate_cluster_dedup_cos_ge_{remove_cosine_threshold}"
                            near_conflict_removed += 1

    # Step 4: Build leakage-prevention similarity groups (>= group_cosine_threshold) for ALL surviving rows
    # So any remaining semantically close pairs stay together in the SAME split (Train OR Val OR Test)!
    final_keep_mask = np.array([i not in exclusion_reasons for i in range(len(df))], dtype=bool)
    uf_split = UnionFind(len(df))
    grp_idx = np.where(ps >= group_cosine_threshold)[0]
    for k in grp_idx:
        a, b = int(pi[k]), int(pj[k])
        if final_keep_mask[a] and final_keep_mask[b]:
            uf_split.union(a, b)

    split_group_ids = [uf_split.find(i) for i in range(len(df))]
    df["leakage_group_id"] = split_group_ids
    df["excluded"] = ~final_keep_mask
    df["exclusion_reason"] = [exclusion_reasons.get(i, "") for i in range(len(df))]

    kept_df = df[~df["excluded"]].drop(columns=["excluded", "exclusion_reason"]).reset_index(drop=True)
    excluded_df = df[df["excluded"]][["id", "text", "label_1", "label_2", "label_3", "exclusion_reason"]].reset_index(drop=True)

    # Count multi-member leakage groups in kept_df
    grp_sizes = kept_df["leakage_group_id"].value_counts()
    n_multi_groups = int((grp_sizes > 1).sum())
    n_rows_in_multi_groups = int(grp_sizes[grp_sizes > 1].sum())

    report = {
        "input_rows": int(len(df)),
        "kept_rows": int(len(kept_df)),
        "excluded_rows": int(len(excluded_df)),
        "exclusion_breakdown": excluded_df["exclusion_reason"].value_counts().to_dict(),
        "exact_same_label_removed": exact_same_label_removed,
        "exact_conflict_removed": exact_conflict_removed,
        "remove_cosine_threshold": remove_cosine_threshold,
        "group_cosine_threshold": group_cosine_threshold,
        "min_chars_semantic": min_chars_semantic,
        "verified_near_dup_pairs": verified_near_dup_pairs,
        "near_same_removed": near_same_removed,
        "near_conflict_removed": near_conflict_removed,
        "leakage_prevention_multi_member_groups": n_multi_groups,
        "rows_protected_in_multi_member_groups": n_rows_in_multi_groups,
        "semantic_band_audit": band_stats,
        "semantic_band_samples": band_samples,
    }

    # Save audit artifacts
    excluded_df.to_csv(REPORT_DIR / "excluded_records_log.csv", index=False)
    (REPORT_DIR / "deduplication_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Phase 3.4: Exact & Semantic Deduplication Audit Report",
        "",
        f"- **Input Records**: {report['input_rows']:,}",
        f"- **Kept Clean Records**: {report['kept_rows']:,}",
        f"- **Excluded Records**: {report['excluded_rows']:,} ({100.0 * report['excluded_rows'] / report['input_rows']:.2f}%)",
        f"- **Leakage-Prevention Groups (cos >= {group_cosine_threshold})**: {n_multi_groups:,} multi-member groups covering {n_rows_in_multi_groups:,} surviving rows (kept strictly within the same Train/Val/Test split).",
        "",
        "## Exclusion Reason Breakdown",
        "| Reason | Count |",
        "|---|---:|",
    ]
    for reason, cnt in report["exclusion_breakdown"].items():
        md.append(f"| `{reason}` | {cnt:,} |")

    md.extend(
        [
            "",
            "## Semantic Similarity Threshold Audit (texts >= 25 chars)",
            "| Cosine Band | Pairs | Same-Label Agreement |",
            "|---|---:|---:|",
        ]
    )
    for b in band_stats:
        md.append(f"| `{b['band']}` | {b['pair_count']:,} | {100.0 * b['same_label_agreement']:.2f}% |")

    md.extend(["", "## Sample Pairs per Cosine Similarity Band"])
    for bname, samples in band_samples.items():
        md.append(f"### Band `{bname}`")
        for s in samples[:5]:
            md.append(
                f"- (sim={s['sim']}, `{s['label_a']}` vs `{s['label_b']}`): **{s['text_a']}** ⟷ **{s['text_b']}**"
            )

    (REPORT_DIR / "deduplication_report.md").write_text("\n".join(md), encoding="utf-8")
    return kept_df, excluded_df, report
