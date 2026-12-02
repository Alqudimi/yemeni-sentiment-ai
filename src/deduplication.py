"""Phase 3.4: Exact Normalized Deduplication & Mean-Centered GPU Semantic Near-Duplicate Analysis.

Uses Mu & Viswanath mean-centering to remove multilingual embedding anisotropy, runs exact GPU Top-K
nearest-neighbor search (k=15), evaluates multiple centered-cosine bands ([0.99, 0.97, 0.95, 0.92])
with character 3-gram Jaccard verification, exports real sample pairs for audit, removes ONLY
provably redundant near-duplicates, and builds connected-component leakage groups.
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


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    if len(a) < n or len(b) < n:
        sa, sb = set(a.split()), set(b.split())
    else:
        sa = {a[i : i + n] for i in range(len(a) - n + 1)}
        sb = {b[i : i + n] for i in range(len(b) - n + 1)}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def find_topk_semantic_pairs_gpu(
    embeddings: np.ndarray,
    eligible_mask: np.ndarray,
    min_threshold: float = 0.92,
    top_k: int = 15,
    chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean-center embeddings (anisotropy removal) & find top-k semantic neighbors >= min_threshold on GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elig_indices = np.where(eligible_mask)[0]
    E_sub = embeddings[elig_indices].astype(np.float32)
    # Remove global mean vector (anisotropy correction) and L2-normalize
    E_sub = E_sub - E_sub.mean(axis=0, keepdims=True)
    E_sub = E_sub / np.linalg.norm(E_sub, axis=1, keepdims=True).clip(min=1e-8)

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    E_t = torch.from_numpy(E_sub).to(device=device, dtype=dtype)
    n = E_t.shape[0]
    k_eff = min(top_k + 1, n)

    seen_pairs: dict[tuple[int, int], float] = {}
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sims = torch.matmul(E_t[start:end], E_t.T)  # (chunk, n)
            vals, idxs = torch.topk(sims, k=k_eff, dim=1)
            vals_np = vals.float().cpu().numpy()
            idxs_np = idxs.cpu().numpy()
            for local_r in range(end - start):
                orig_a = int(elig_indices[start + local_r])
                for col_pos in range(k_eff):
                    sv = float(vals_np[local_r, col_pos])
                    if sv < min_threshold:
                        break
                    orig_b = int(elig_indices[idxs_np[local_r, col_pos]])
                    if orig_a == orig_b:
                        continue
                    pair = (orig_a, orig_b) if orig_a < orig_b else (orig_b, orig_a)
                    if pair not in seen_pairs or sv > seen_pairs[pair]:
                        seen_pairs[pair] = sv

    if not seen_pairs:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    pairs = list(seen_pairs.keys())
    pi = np.array([p[0] for p in pairs], dtype=np.int64)
    pj = np.array([p[1] for p in pairs], dtype=np.int64)
    ps = np.array([seen_pairs[p] for p in pairs], dtype=np.float32)
    return pi, pj, ps


def run_deduplication_analysis(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    remove_cosine_threshold: float = 0.97,
    remove_char3_jaccard: float = 0.80,
    group_cosine_threshold: float = 0.94,
    group_char3_jaccard: float = 0.60,
    min_chars_semantic: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run exact normalized dedup + anisotropy-corrected semantic near-dup audit & safe deduplication."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    df = df.reset_index(drop=True).copy()
    df["dedup_key"] = df["text"].astype(str).apply(YemeniTextPreprocessor.canonical_dedup_key)
    char_lens = df["text"].astype(str).str.len()

    # Step 1: Exact normalized deduplication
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
                best = max(idxs, key=lambda r: len(str(df.at[r, "text"])))
                for r in idxs:
                    if r != best:
                        exclusion_reasons[r] = "exact_normalized_duplicate_same_label"
                        exact_same_label_removed += 1
            else:
                for r in idxs:
                    exclusion_reasons[r] = "exact_normalized_duplicate_conflicting_label"
                    exact_conflict_removed += 1

    # Step 2: Mean-centered semantic Top-K nearest-neighbor scan on GPU
    surviving_mask = np.array([i not in exclusion_reasons for i in range(len(df))], dtype=bool)
    eligible_sem_mask = surviving_mask & (char_lens.to_numpy() >= min_chars_semantic)

    print(f"[Phase 3.4] Running mean-centered GPU Top-15 semantic neighbor scan on {eligible_sem_mask.sum():,} texts (len>={min_chars_semantic})...")
    pi, pj, ps = find_topk_semantic_pairs_gpu(embeddings, eligible_sem_mask, min_threshold=0.92, top_k=15)
    print(f"[Phase 3.4] Found {len(ps):,} candidate semantic neighbor pairs (centered cos >= 0.92).")

    # Compute character 3-gram Jaccard on all candidate pairs (fast!)
    keys_arr = df["dedup_key"].to_numpy()
    labels_arr = df["label_1"].to_numpy()
    texts_arr = df["text"].astype(str).to_numpy()
    pjacc = np.array([char_ngram_jaccard(keys_arr[a], keys_arr[b], n=3) for a, b in zip(pi, pj)], dtype=np.float32)

    # Audit threshold bands transparently (both semantic-only and semantic+lexical verified)
    bands = [(0.99, 1.001), (0.97, 0.99), (0.95, 0.97), (0.92, 0.95)]
    band_stats = []
    band_samples: dict[str, list[dict[str, Any]]] = {}

    for lo, hi in bands:
        m = (ps >= lo) & (ps < hi)
        m_lex = m & (pjacc >= group_char3_jaccard)
        cnt = int(m.sum())
        cnt_lex = int(m_lex.sum())
        same_lbl = float((labels_arr[pi[m]] == labels_arr[pj[m]]).mean()) if cnt > 0 else 0.0
        same_lbl_lex = float((labels_arr[pi[m_lex]] == labels_arr[pj[m_lex]]).mean()) if cnt_lex > 0 else 0.0
        bname = f"[{lo:.2f}, {min(hi, 1.0):.2f})"
        band_stats.append(
            {
                "band": bname,
                "semantic_pairs": cnt,
                "semantic_same_label_pct": round(100.0 * same_lbl, 2),
                "lexical_verified_pairs_jacc_ge_0.60": cnt_lex,
                "lexical_verified_same_label_pct": round(100.0 * same_lbl_lex, 2),
            }
        )
        # Prioritize lexical-verified pairs in sample inspection, fallback to top semantic pairs
        sel = np.where(m_lex)[0][:6] if cnt_lex > 0 else np.where(m)[0][:6]
        band_samples[bname] = [
            {
                "cos": round(float(ps[k]), 4),
                "char3_jacc": round(float(pjacc[k]), 3),
                "label_a": str(labels_arr[pi[k]]),
                "label_b": str(labels_arr[pj[k]]),
                "text_a": texts_arr[pi[k]][:160],
                "text_b": texts_arr[pj[k]][:160],
            }
            for k in sel
        ]

    # Step 3: Remove ONLY verified near-duplicates (centered cos >= 0.97 AND char3 Jaccard >= 0.80)
    uf_remove = UnionFind(len(df))
    rem_mask = (ps >= remove_cosine_threshold) & (pjacc >= remove_char3_jaccard)
    verified_near_dup_pairs = int(rem_mask.sum())
    for k in np.where(rem_mask)[0]:
        uf_remove.union(int(pi[k]), int(pj[k]))

    near_groups: dict[int, list[int]] = defaultdict(list)
    for i in np.where(surviving_mask)[0]:
        near_groups[uf_remove.find(int(i))].append(int(i))

    near_same_removed = 0
    near_conflict_removed = 0
    for _, members in near_groups.items():
        if len(members) > 1:
            lbls = set(df.loc[members, "label_1"].tolist())
            if len(lbls) == 1:
                best = max(members, key=lambda r: len(str(df.at[r, "text"])))
                for r in members:
                    if r != best:
                        exclusion_reasons[r] = f"near_duplicate_cos_ge_{remove_cosine_threshold}_jacc_ge_{remove_char3_jaccard}"
                        near_same_removed += 1
            else:
                if len(members) == 2:
                    for r in members:
                        exclusion_reasons[r] = f"near_duplicate_conflicting_label_cos_ge_{remove_cosine_threshold}"
                        near_conflict_removed += 1
                else:
                    maj_lbl = df.loc[members, "label_1"].value_counts().index[0]
                    maj_members = [r for r in members if df.at[r, "label_1"] == maj_lbl]
                    best = max(maj_members, key=lambda r: len(str(df.at[r, "text"])))
                    for r in members:
                        if r != best:
                            exclusion_reasons[r] = f"near_duplicate_cluster_dedup_cos_ge_{remove_cosine_threshold}"
                            near_conflict_removed += 1

    # Step 4: Leakage-prevention groups uniting BOTH:
    #   (a) Remaining semantic+lexical close pairs (cos >= 0.94 & char3_jacc >= 0.60)
    #   (b) Contiguous source/thread ID blocks (adjacent id diff == 1 in original text.csv)
    final_keep_mask = np.array([i not in exclusion_reasons for i in range(len(df))], dtype=bool)
    uf_split = UnionFind(len(df))

    # (a) Near-duplicate similarity links
    grp_mask = (ps >= group_cosine_threshold) & (pjacc >= group_char3_jaccard)
    sem_links_grouped = 0
    for k in np.where(grp_mask)[0]:
        a, b = int(pi[k]), int(pj[k])
        if final_keep_mask[a] and final_keep_mask[b]:
            uf_split.union(a, b)
            sem_links_grouped += 1

    # (b) Local conversation/thread windows (adjacent IDs within the same 20-comment window)
    # Capping window size at 20 prevents chaining across unrelated batches while keeping local replies together!
    order_by_id = np.argsort(df["id"].to_numpy())
    id_links_grouped = 0
    for pos in range(len(order_by_id) - 1):
        idx_a = int(order_by_id[pos])
        idx_b = int(order_by_id[pos + 1])
        id_a = int(df.at[idx_a, "id"])
        id_b = int(df.at[idx_b, "id"])
        if (id_b - id_a == 1) and ((id_a // 20) == (id_b // 20)):
            if final_keep_mask[idx_a] and final_keep_mask[idx_b]:
                uf_split.union(idx_a, idx_b)
                id_links_grouped += 1

    df["leakage_group_id"] = [uf_split.find(i) for i in range(len(df))]
    df["excluded"] = ~final_keep_mask
    df["exclusion_reason"] = [exclusion_reasons.get(i, "") for i in range(len(df))]

    kept_df = df[~df["excluded"]].drop(columns=["excluded", "exclusion_reason"]).reset_index(drop=True)
    excluded_df = df[df["excluded"]][["id", "text", "label_1", "label_2", "label_3", "exclusion_reason"]].reset_index(drop=True)

    grp_sizes = kept_df["leakage_group_id"].value_counts()
    n_multi_groups = int((grp_sizes > 1).sum())
    n_rows_in_multi_groups = int(grp_sizes[grp_sizes > 1].sum())
    max_group_size = int(grp_sizes.max()) if len(grp_sizes) else 0

    report = {
        "input_rows": int(len(df)),
        "kept_rows": int(len(kept_df)),
        "excluded_rows": int(len(excluded_df)),
        "exclusion_breakdown": excluded_df["exclusion_reason"].value_counts().to_dict(),
        "exact_same_label_removed": exact_same_label_removed,
        "exact_conflict_removed": exact_conflict_removed,
        "remove_cosine_threshold": remove_cosine_threshold,
        "remove_char3_jaccard": remove_char3_jaccard,
        "group_cosine_threshold": group_cosine_threshold,
        "group_char3_jaccard": group_char3_jaccard,
        "min_chars_semantic": min_chars_semantic,
        "verified_near_dup_pairs": verified_near_dup_pairs,
        "near_same_removed": near_same_removed,
        "near_conflict_removed": near_conflict_removed,
        "semantic_links_grouped": sem_links_grouped,
        "contiguous_id_thread_links_grouped": id_links_grouped,
        "leakage_prevention_multi_member_groups": n_multi_groups,
        "rows_protected_in_multi_member_groups": n_rows_in_multi_groups,
        "max_leakage_group_size": max_group_size,
        "semantic_band_audit": band_stats,
        "semantic_band_samples": band_samples,
    }

    excluded_df.to_csv(REPORT_DIR / "excluded_records_log.csv", index=False)
    (REPORT_DIR / "deduplication_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md = [
        "# Phase 3.4: Exact, Semantic Near-Duplicate & Thread-Group Leakage Audit Report",
        "",
        f"- **Input Records**: {report['input_rows']:,}",
        f"- **Kept Clean Records**: {report['kept_rows']:,}",
        f"- **Excluded Records**: {report['excluded_rows']:,} ({100.0 * report['excluded_rows'] / report['input_rows']:.2f}%)",
        f"- **Anisotropy Correction**: Mean-centered MiniLM embeddings (top-15 exact GPU neighbors per text) verified with character 3-gram Jaccard.",
        f"- **Leakage-Prevention Grouping**: Unites **{sem_links_grouped:,}** semantic+lexical close pairs AND **{id_links_grouped:,}** contiguous conversation/thread `id` pairs (`diff == 1`) into **{n_multi_groups:,}** multi-member groups (covering **{n_rows_in_multi_groups:,}** rows, max group size = {max_group_size:,}) kept strictly inside a single split.",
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
            "## Mean-Centered Semantic Similarity Band Audit (texts >= 25 chars)",
            "| Centered Cosine Band | Top-15 Semantic Pairs | Same-Label % | Lexical-Verified Pairs (char3 Jacc >= 0.60) | Verified Same-Label % |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for b in band_stats:
        md.append(
            f"| `{b['band']}` | {b['semantic_pairs']:,} | {b['semantic_same_label_pct']:.2f}% | "
            f"{b['lexical_verified_pairs_jacc_ge_0.60']:,} | {b['lexical_verified_same_label_pct']:.2f}% |"
        )

    md.extend(["", "## Sample Pairs per Similarity Band"])
    for bname, samples in band_samples.items():
        md.append(f"### Band `{bname}`")
        for s in samples[:5]:
            md.append(
                f"- (cos={s['cos']}, char3_jacc={s['char3_jacc']}, `{s['label_a']}` vs `{s['label_b']}`): **{s['text_a']}** ⟷ **{s['text_b']}**"
            )

    (REPORT_DIR / "deduplication_report.md").write_text("\n".join(md), encoding="utf-8")
    return kept_df, excluded_df, report
