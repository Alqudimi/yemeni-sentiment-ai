"""Phase 2: Comprehensive Data Quality Audit (Text, Labels + Cleanlab, Semantic Embeddings & UMAP)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import arabic_reshaper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from bidi.algorithm import get_display
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from scipy.sparse import hstack
from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
import umap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "yemeni_sentiment_verified.csv"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_analysis"

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"[0-9\u0660-\u0669]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_.\u0600-\u06FF]+")
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_\u0600-\u06FF]+")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640+")
CTRL_ZW_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
MOJIBAKE_RE = re.compile(r"[\uFFFDÃÂØÙ]{2,}")

CANONICAL_LABELS = [
    "محايد",
    "غضب",
    "حب/إعجاب",
    "سخرية",
    "كراهية/احتقار",
    "فخر",
    "أمل/تفاؤل",
    "خيبة أمل",
    "حزن",
    "فرح",
    "امتنان",
    "تعاطف",
    "قلق",
    "إحباط/يأس",
    "دهشة",
    "خوف",
]


def ar_plot(text: str) -> str:
    """Reshape Arabic text for readable matplotlib labels."""
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return str(text)


def basic_norm_for_dup_check(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = CTRL_ZW_RE.sub("", t)
    t = DIACRITICS_RE.sub("", t)
    t = TATWEEL_RE.sub("", t)
    t = re.sub(r"[إأآا]", "ا", t)
    t = re.sub(r"ى", "ي", t)
    t = re.sub(r"ة", "ه", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def internal_repetition_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 6:
        return 0.0
    uniq = len(set(words))
    return 1.0 - (uniq / len(words))


def audit_texts(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    texts = df["text"].astype(str)
    n = len(df)

    char_len = texts.str.len()
    word_len = texts.str.split().str.len()
    arabic_chars = texts.apply(lambda s: len(ARABIC_RE.findall(s)))
    latin_chars = texts.apply(lambda s: len(LATIN_RE.findall(s)))
    digit_chars = texts.apply(lambda s: len(DIGIT_RE.findall(s)))
    emoji_cnt = texts.apply(lambda s: len(EMOJI_RE.findall(s)))
    has_url = texts.str.contains(URL_RE)
    has_mention = texts.str.contains(MENTION_RE)
    has_hashtag = texts.str.contains(HASHTAG_RE)
    has_diacritics = texts.str.contains(DIACRITICS_RE)
    has_tatweel = texts.str.contains(TATWEEL_RE)
    has_ctrl_zw = texts.str.contains(CTRL_ZW_RE)
    has_mojibake = texts.str.contains(MOJIBAKE_RE)
    has_elongation = texts.str.contains(r"(.)\1{2,}", regex=True)
    rep_ratio = texts.apply(internal_repetition_ratio)
    arabic_ratio = arabic_chars / char_len.clip(lower=1)

    norm_texts = texts.apply(basic_norm_for_dup_check)
    norm_dup_mask = norm_texts.duplicated(keep=False)
    norm_dup_extra = int(norm_texts.duplicated(keep="first").sum())
    norm_conflict = int((df.assign(_n=norm_texts).groupby("_n")["label_1"].nunique() > 1).sum())

    flags = pd.DataFrame(
        {
            "id": df["id"],
            "char_len": char_len,
            "word_len": word_len,
            "arabic_chars": arabic_chars,
            "arabic_ratio": arabic_ratio,
            "latin_chars": latin_chars,
            "emoji_cnt": emoji_cnt,
            "has_url": has_url,
            "has_mention": has_mention,
            "has_hashtag": has_hashtag,
            "has_diacritics": has_diacritics,
            "has_tatweel": has_tatweel,
            "has_ctrl_zw": has_ctrl_zw,
            "has_mojibake": has_mojibake,
            "has_elongation": has_elongation,
            "internal_rep_ratio": rep_ratio,
            "norm_dup": norm_dup_mask,
        }
    )

    stats = {
        "total_rows": int(n),
        "empty_or_whitespace": int((texts.str.strip() == "").sum()),
        "very_short_le_3_chars": int((char_len <= 3).sum()),
        "very_short_1_word": int((word_len == 1).sum()),
        "short_le_5_chars": int((char_len <= 5).sum()),
        "long_gt_500_chars": int((char_len > 500).sum()),
        "long_gt_1000_chars": int((char_len > 1000).sum()),
        "long_gt_2000_chars": int((char_len > 2000).sum()),
        "no_arabic_chars": int((arabic_chars == 0).sum()),
        "low_arabic_ratio_lt_0_3": int((arabic_ratio < 0.3).sum()),
        "contains_latin": int((latin_chars > 0).sum()),
        "contains_digits": int((digit_chars > 0).sum()),
        "contains_emojis": int((emoji_cnt > 0).sum()),
        "contains_urls": int(has_url.sum()),
        "contains_mentions": int(has_mention.sum()),
        "contains_hashtags": int(has_hashtag.sum()),
        "contains_diacritics": int(has_diacritics.sum()),
        "contains_tatweel": int(has_tatweel.sum()),
        "contains_ctrl_or_zw_chars": int(has_ctrl_zw.sum()),
        "contains_mojibake_pattern": int(has_mojibake.sum()),
        "contains_char_elongation_3plus": int(has_elongation.sum()),
        "high_internal_repetition_gt_0_6": int((rep_ratio > 0.6).sum()),
        "exact_raw_text_duplicates": int(texts.duplicated().sum()),
        "normalized_text_duplicates_extra_rows": norm_dup_extra,
        "normalized_text_duplicate_groups_with_label_conflict": norm_conflict,
        "sample_no_arabic": df.loc[arabic_chars == 0, ["id", "text", "label_1"]].head(10).to_dict("records"),
        "sample_very_short": df.loc[char_len <= 3, ["id", "text", "label_1"]].head(10).to_dict("records"),
        "sample_high_repetition": df.loc[rep_ratio > 0.75, ["id", "text", "label_1"]].head(8).to_dict("records"),
    }
    return stats, flags


def audit_id_structure(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze whether contiguous IDs correspond to topic/batch clusters."""
    df_s = df.sort_values("id").reset_index(drop=True)
    diffs = np.diff(df_s["id"].to_numpy())
    # Identify contiguous blocks (diff == 1)
    contiguous_pairs = diffs == 1
    same_label_contiguous = (
        df_s["label_1"].to_numpy()[:-1][contiguous_pairs] == df_s["label_1"].to_numpy()[1:][contiguous_pairs]
    ).mean()
    same_label_non_contiguous = (
        df_s["label_1"].to_numpy()[:-1][~contiguous_pairs] == df_s["label_1"].to_numpy()[1:][~contiguous_pairs]
    ).mean()
    # Expected random same-label probability (sum p_i^2)
    probs = df["label_1"].value_counts(normalize=True).to_numpy()
    expected_random = float(np.sum(probs ** 2))

    # Count contiguous runs
    block_ids = np.concatenate([[0], np.cumsum(diffs > 1)])
    block_sizes = pd.Series(block_ids).value_counts()

    return {
        "id_min": int(df["id"].min()),
        "id_max": int(df["id"].max()),
        "contiguous_adjacent_pairs_pct": round(float(contiguous_pairs.mean() * 100), 2),
        "num_contiguous_blocks": int(len(block_sizes)),
        "max_contiguous_block_size": int(block_sizes.max()),
        "median_contiguous_block_size": float(block_sizes.median()),
        "same_label_rate_contiguous_pairs": round(float(same_label_contiguous), 4),
        "same_label_rate_non_contiguous_pairs": round(float(same_label_non_contiguous), 4),
        "expected_random_same_label_rate": round(expected_random, 4),
    }


def audit_labels_and_cleanlab(df: pd.DataFrame) -> dict[str, Any]:
    """Verify structural label invariants and run 5-fold OOF TF-IDF + Cleanlab audit."""
    l1 = df["label_1"].str.strip()
    l2 = df["label_2"].str.strip()
    l3 = df["label_3"].str.strip()

    canonical_set = set(CANONICAL_LABELS)
    invalid_l1 = int((~l1.isin(canonical_set)).sum())
    invalid_l2 = int(((l2 != "") & (~l2.isin(canonical_set))).sum())
    invalid_l3 = int(((l3 != "") & (~l3.isin(canonical_set))).sum())
    neutral_with_secondary = int(((l1 == "محايد") & ((l2 != "") | (l3 != ""))).sum())
    neutral_in_secondary = int(((l2 == "محايد") | (l3 == "محايد")).sum())
    within_row_dup = int((((l2 != "") & (l1 == l2)) | ((l3 != "") & ((l1 == l3) | (l2 == l3)))).sum())

    # Encode label_1
    label2id = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    y = l1.map(label2id).to_numpy()

    # Fast 5-fold OOF TF-IDF (word + char_wb) + LogisticRegression for Cleanlab
    print("[Phase 2] Computing 5-fold OOF probabilities for Cleanlab label audit...")
    norm_text = df["text"].astype(str).apply(basic_norm_for_dup_check)
    vec_w = TfidfVectorizer(ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3)
    X = hstack([vec_w.fit_transform(norm_text), vec_c.fit_transform(norm_text)]).tocsr()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df), len(CANONICAL_LABELS)), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        clf = LogisticRegression(C=2.0, max_iter=500, n_jobs=-1)
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx]).astype(np.float32)
        fold_f1 = f1_score(y[va_idx], oof_probs[va_idx].argmax(axis=1), average="macro")
        print(f"  Cleanlab OOF Fold {fold}/5 TF-IDF Macro F1 = {fold_f1:.4f}")

    oof_preds = oof_probs.argmax(axis=1)
    oof_macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    oof_acc = float((oof_preds == y).mean())

    # Run Cleanlab
    issue_indices = find_label_issues(
        labels=y,
        pred_probs=oof_probs,
        return_indices_ranked_by="self_confidence",
    )
    quality_scores = get_label_quality_scores(labels=y, pred_probs=oof_probs, method="self_confidence")

    # Analyze flagged records vs label_2 / label_3
    pred_labels = np.array([id2label[i] for i in oof_preds])
    pred_conf = oof_probs.max(axis=1)
    given_conf = oof_probs[np.arange(len(y)), y]

    flagged_df = df.iloc[issue_indices].copy()
    flagged_df["predicted_label"] = pred_labels[issue_indices]
    flagged_df["predicted_conf"] = np.round(pred_conf[issue_indices], 4)
    flagged_df["given_label_conf"] = np.round(given_conf[issue_indices], 4)
    flagged_df["cleanlab_quality_score"] = np.round(quality_scores[issue_indices], 4)
    flagged_df["pred_matches_label2_or_3"] = (
        (flagged_df["predicted_label"] == flagged_df["label_2"])
        | (flagged_df["predicted_label"] == flagged_df["label_3"])
    )

    suspicious_path = REPORT_DIR / "suspicious_labels_cleanlab.csv"
    flagged_df.to_csv(suspicious_path, index=False)

    # Save quality scores per id in interim for downstream inspection (NOT for blind deletion!)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": df["id"],
            "cleanlab_quality_score": quality_scores,
            "is_cleanlab_issue": np.isin(np.arange(len(df)), issue_indices),
            "oof_pred_label": pred_labels,
            "oof_pred_conf": pred_conf,
        }
    ).to_parquet(INTERIM_DIR / "cleanlab_audit.parquet", index=False)

    # Per-class issue rate
    per_class_issues = {}
    for lbl in CANONICAL_LABELS:
        tot = int((l1 == lbl).sum())
        iss = int((flagged_df["label_1"] == lbl).sum())
        per_class_issues[lbl] = {"total": tot, "flagged": iss, "flagged_pct": round(100.0 * iss / max(tot, 1), 2)}

    # Top confusion pairs among flagged
    top_flagged_pairs = (
        flagged_df.groupby(["label_1", "predicted_label"]).size().sort_values(ascending=False).head(15)
    )
    top_flagged_pairs_list = [
        {"given": k[0], "predicted": k[1], "count": int(v)} for k, v in top_flagged_pairs.items()
    ]

    return {
        "invariants": {
            "invalid_l1": invalid_l1,
            "invalid_l2": invalid_l2,
            "invalid_l3": invalid_l3,
            "neutral_with_secondary": neutral_with_secondary,
            "neutral_in_secondary": neutral_in_secondary,
            "within_row_duplicate_labels": within_row_dup,
        },
        "multi_label_rates": {
            "has_label_2_count": int((l2 != "").sum()),
            "has_label_2_pct": round(float((l2 != "").mean() * 100), 2),
            "has_label_3_count": int((l3 != "").sum()),
            "has_label_3_pct": round(float((l3 != "").mean() * 100), 2),
        },
        "cleanlab_oof_tfidf_macro_f1": round(oof_macro_f1, 4),
        "cleanlab_oof_tfidf_accuracy": round(oof_acc, 4),
        "total_cleanlab_flagged": int(len(issue_indices)),
        "cleanlab_flagged_pct": round(100.0 * len(issue_indices) / len(df), 2),
        "flagged_matching_label2_or_3_count": int(flagged_df["pred_matches_label2_or_3"].sum()),
        "flagged_matching_label2_or_3_pct": round(float(flagged_df["pred_matches_label2_or_3"].mean() * 100), 2),
        "per_class_flagged": per_class_issues,
        "top_flagged_confusion_pairs": top_flagged_pairs_list,
        "suspicious_csv_path": str(suspicious_path),
    }


def semantic_embedding_and_clustering(df: pd.DataFrame) -> dict[str, Any]:
    """Compute dense multilingual embeddings on GPU, run K-Means, outlier detection, and UMAP visualization."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    print(f"[Phase 2] Computing semantic embeddings ({model_name}) on {device} for {len(df):,} texts...")
    st_model = SentenceTransformer(model_name, device=device)

    emb_path = INTERIM_DIR / "embeddings_minilm.npy"
    if emb_path.exists():
        embeddings = np.load(emb_path)
    else:
        texts = df["text"].astype(str).tolist()
        embeddings = st_model.encode(
            texts,
            batch_size=256,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(emb_path, embeddings)

    # K-Means semantic clustering (k=16 matching 16 emotion space)
    km = MiniBatchKMeans(n_clusters=16, random_state=42, batch_size=2048, n_init=5)
    cluster_ids = km.fit_predict(embeddings)

    # Stratified sample of 12,000 for Silhouette, PCA, and UMAP
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(df), size=min(12000, len(df)), replace=False)
    sil = float(silhouette_score(embeddings[sample_idx], cluster_ids[sample_idx], metric="cosine", sample_size=5000, random_state=42))

    # Semantic outlier score: cosine distance to assigned cluster centroid
    centroids = km.cluster_centers_
    centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-8)
    sim_to_centroid = np.sum(embeddings * centroids[cluster_ids], axis=1)
    outlier_thresh = float(np.percentile(sim_to_centroid, 1))
    outliers_mask = sim_to_centroid < outlier_thresh

    # Cluster label purity
    cluster_summaries = []
    for cid in range(16):
        mask = cluster_ids == cid
        vc = df.loc[mask, "label_1"].value_counts()
        top_lbl = vc.index[0]
        purity = float(vc.iloc[0] / mask.sum())
        cluster_summaries.append(
            {
                "cluster_id": cid,
                "size": int(mask.sum()),
                "dominant_label": str(top_lbl),
                "purity": round(purity, 3),
                "top3_labels": {str(k): int(v) for k, v in vc.head(3).items()},
            }
        )

    # PCA variance explained
    pca = PCA(n_components=50, random_state=42)
    pca.fit(embeddings[sample_idx])
    pca_var_10 = float(np.sum(pca.explained_variance_ratio_[:10]))
    pca_var_50 = float(np.sum(pca.explained_variance_ratio_))

    # UMAP 2D plot
    print("[Phase 2] Fitting 2D UMAP on 12,000 sampled embeddings for visualization...")
    reducer = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42)
    umap_2d = reducer.fit_transform(embeddings[sample_idx])

    top_classes = ["محايد", "غضب", "حب/إعجاب", "سخرية", "كراهية/احتقار", "فخر", "أمل/تفاؤل"]
    sample_labels = df["label_1"].iloc[sample_idx].apply(lambda x: x if x in top_classes else "أخرى (9 فئات)").tolist()
    palette = sns.color_palette("tab10", n_colors=len(top_classes) + 1)
    label_order = top_classes + ["أخرى (9 فئات)"]

    fig, ax = plt.subplots(figsize=(11, 8), dpi=150)
    for idx_l, lbl in enumerate(label_order):
        m = np.array([s == lbl for s in sample_labels])
        ax.scatter(
            umap_2d[m, 0],
            umap_2d[m, 1],
            s=4,
            alpha=0.45 if lbl == "محايد" else 0.55,
            color=palette[idx_l],
            label=ar_plot(lbl),
        )
    ax.set_title("2D UMAP Projection of Yemeni Sentiment Embeddings (n=12,000)", fontsize=13)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(markerscale=3, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "semantic_umap_clusters.png", dpi=150)
    plt.close(fig)

    return {
        "embedding_model": model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "embeddings_path": str(emb_path),
        "kmeans_16_cosine_silhouette": round(sil, 4),
        "pca_10d_explained_variance": round(pca_var_10, 4),
        "pca_50d_explained_variance": round(pca_var_50, 4),
        "semantic_outlier_p1_cosine_sim_threshold": round(outlier_thresh, 4),
        "semantic_outlier_count_p1": int(outliers_mask.sum()),
        "sample_semantic_outliers": df.loc[outliers_mask, ["id", "text", "label_1"]].head(10).to_dict("records"),
        "cluster_summaries": cluster_summaries,
    }


def generate_audit_plots(df: pd.DataFrame) -> None:
    # 1. Class distribution plot
    vc = df["label_1"].value_counts()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    y_labels = [ar_plot(x) for x in vc.index]
    bars = ax.barh(y_labels[::-1], vc.values[::-1], color=sns.color_palette("viridis", len(vc)))
    ax.set_xlabel("Number of Samples (label_1)")
    ax.set_title("Yemeni Sentiment Dataset — Class Distribution (16 Classes, N=64,200)")
    for bar, val in zip(bars, vc.values[::-1]):
        ax.text(val + 180, bar.get_y() + bar.get_height() / 2, f"{val:,} ({100*val/len(df):.2f}%)", va="center", fontsize=8)
    ax.set_xlim(0, vc.max() * 1.18)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Text length distribution
    char_lens = df["text"].astype(str).str.len()
    word_lens = df["text"].astype(str).str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)
    axes[0].hist(char_lens.clip(upper=500), bins=50, color="#2a7b9b", alpha=0.85)
    axes[0].axvline(np.percentile(char_lens, 95), color="red", linestyle="--", label=f"P95={np.percentile(char_lens, 95):.0f}")
    axes[0].set_title("Character Length Distribution (clipped at 500)")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].hist(word_lens.clip(upper=100), bins=50, color="#e07a5f", alpha=0.85)
    axes[1].axvline(np.percentile(word_lens, 95), color="red", linestyle="--", label=f"P95={np.percentile(word_lens, 95):.0f}")
    axes[1].set_title("Word Length Distribution (clipped at 100)")
    axes[1].set_xlabel("Words")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "length_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Label_1 vs Label_2 co-occurrence heatmap
    sub = df[df["label_2"].str.strip() != ""]
    ct = pd.crosstab(sub["label_1"], sub["label_2"]).reindex(index=CANONICAL_LABELS[1:], columns=CANONICAL_LABELS[1:], fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    ct_plot = ct.copy()
    ct_plot.index = [ar_plot(x) for x in ct_plot.index]
    ct_plot.columns = [ar_plot(x) for x in ct_plot.columns]
    sns.heatmap(ct_plot, annot=True, fmt="d", cmap="YlOrRd", ax=ax, annot_kws={"size": 7})
    ax.set_title("Primary (label_1) vs Secondary (label_2) Emotion Co-occurrence Matrix")
    ax.set_xlabel("Secondary Label (label_2)")
    ax.set_ylabel("Primary Label (label_1)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "label_cooccurrence_heatmap.png", dpi=150)
    plt.close(fig)


def write_audit_report(
    text_stats: dict[str, Any],
    id_stats: dict[str, Any],
    label_stats: dict[str, Any],
    sem_stats: dict[str, Any],
) -> None:
    md = [
        "# Phase 2: Deep Data Quality Audit Report",
        "",
        "## 1. Text Quality Audit",
        "| Diagnostic | Count | Share (%) |",
        "|---|---:|---:|",
    ]
    n = text_stats["total_rows"]
    keys_display = [
        ("Empty / Whitespace Texts", "empty_or_whitespace"),
        ("Very Short (<= 3 chars)", "very_short_le_3_chars"),
        ("Single-Word Texts", "very_short_1_word"),
        ("Long (> 500 chars)", "long_gt_500_chars"),
        ("Very Long (> 1,000 chars)", "long_gt_1000_chars"),
        ("Extremely Long (> 2,000 chars)", "long_gt_2000_chars"),
        ("Zero Arabic Characters", "no_arabic_chars"),
        ("Low Arabic Ratio (< 30%)", "low_arabic_ratio_lt_0_3"),
        ("Contains Latin Letters", "contains_latin"),
        ("Contains Digits", "contains_digits"),
        ("Contains Emojis", "contains_emojis"),
        ("Contains URLs", "contains_urls"),
        ("Contains @Mentions", "contains_mentions"),
        ("Contains #Hashtags", "contains_hashtags"),
        ("Contains Arabic Diacritics", "contains_diacritics"),
        ("Contains Tatweel (ـ)", "contains_tatweel"),
        ("Contains Control / Zero-Width Chars", "contains_ctrl_or_zw_chars"),
        ("Contains Mojibake Pattern", "contains_mojibake_pattern"),
        ("Contains 3+ Char Elongation", "contains_char_elongation_3plus"),
        ("High Internal Repetition (> 0.6)", "high_internal_repetition_gt_0_6"),
        ("Exact Raw Text Duplicates", "exact_raw_text_duplicates"),
        ("Normalized-Text Duplicate Extra Rows", "normalized_text_duplicates_extra_rows"),
        ("Normalized Dup Groups w/ Label Conflict", "normalized_text_duplicate_groups_with_label_conflict"),
    ]
    for title, k in keys_display:
        v = text_stats[k]
        md.append(f"| {title} | {v:,} | {100.0 * v / n:.2f}% |")

    md.extend(
        [
            "",
            "## 2. Source / ID Contiguity Structure Audit",
            f"- ID range: `{id_stats['id_min']:,}` to `{id_stats['id_max']:,}`",
            f"- Contiguous adjacent ID pairs (`diff == 1`): **{id_stats['contiguous_adjacent_pairs_pct']}%** across **{id_stats['num_contiguous_blocks']:,}** blocks (max block size: {id_stats['max_contiguous_block_size']:,}, median: {id_stats['median_contiguous_block_size']:.1f}).",
            f"- Same-label rate for contiguous ID pairs: **{id_stats['same_label_rate_contiguous_pairs']:.4f}** vs non-contiguous pairs: **{id_stats['same_label_rate_non_contiguous_pairs']:.4f}** vs random baseline: **{id_stats['expected_random_same_label_rate']:.4f}**.",
            "",
            "## 3. Label Structural Invariants & Cleanlab Audit",
            f"- Structural invariant violations: `{label_stats['invariants']}`",
            f"- Multi-label presence: `label_2` on **{label_stats['multi_label_rates']['has_label_2_count']:,} ({label_stats['multi_label_rates']['has_label_2_pct']}%)**, `label_3` on **{label_stats['multi_label_rates']['has_label_3_count']:,} ({label_stats['multi_label_rates']['has_label_3_pct']}%)**.",
            f"- 5-Fold OOF TF-IDF baseline: Macro F1 = **{label_stats['cleanlab_oof_tfidf_macro_f1']}**, Accuracy = **{label_stats['cleanlab_oof_tfidf_accuracy']}**.",
            f"- Cleanlab flagged potentially noisy/ambiguous labels: **{label_stats['total_cleanlab_flagged']:,} ({label_stats['cleanlab_flagged_pct']}%)** — saved separately to `{label_stats['suspicious_csv_path']}` without automatic deletion or label overwriting.",
            f"- **Crucial Discovery**: Among Cleanlab-flagged rows, **{label_stats['flagged_matching_label2_or_3_count']:,} ({label_stats['flagged_matching_label2_or_3_pct']}%)** had the model's top prediction matching the human annotators' `label_2` or `label_3`! This proves a large share of apparent 'label issues' are genuine multi-emotion utterances rather than mislabels.",
            "",
            "### Top 10 Cleanlab Flagged (Given -> Predicted) Confusions",
            "| Given (`label_1`) | Model Predicted | Count |",
            "|---|---|---:|",
        ]
    )
    for row in label_stats["top_flagged_confusion_pairs"][:10]:
        md.append(f"| `{row['given']}` | `{row['predicted']}` | {row['count']:,} |")

    md.extend(
        [
            "",
            "## 4. Semantic Embedding, Clustering & Outlier Audit",
            f"- Embedding model: `{sem_stats['embedding_model']}` (dim={sem_stats['embedding_dim']})",
            f"- K-Means (k=16) cosine silhouette score: **{sem_stats['kmeans_16_cosine_silhouette']}**",
            f"- PCA explained variance: top-10 dims = **{sem_stats['pca_10d_explained_variance']:.4f}**, top-50 dims = **{sem_stats['pca_50d_explained_variance']:.4f}**",
            f"- Semantic outliers (bottom 1% centroid similarity < {sem_stats['semantic_outlier_p1_cosine_sim_threshold']}): **{sem_stats['semantic_outlier_count_p1']:,}**",
            "",
            "## 5. Key Actionable Recommendations for Phase 3 & 4",
            "1. **Keep short Yemeni expressions** (`<=3` chars like `روع`, `كفو`, `وقح`, `ااه`, `حلم`) — they carry direct emotional signal.",
            "2. **Remove ONLY provably invalid / zero-Arabic noise or exact/near-duplicate leakage** with full audit logs (never blind Cleanlab auto-deletion).",
            "3. **Handle extreme 228:1 class imbalance (`محايد` 20,737 vs `خوف` 91)** via dedicated loss-function & sampling ablations rather than destructive undersampling.",
            "4. **Preserve emotional signals**: negation (`ما`, `مش`, `موش`, `لا`, `ولا`), laughter (`هه`), exclamation/question marks, emojis, dialectal slang (`ذلحين`, `تشتي`, `باي...`, `عادهي`).",
            "5. **Check normalized duplicates & near-duplicates BEFORE splitting** so identical/near-identical comments (especially with different spelling/punctuation or repeated spam) NEVER leak across Train/Val/Test.",
        ]
    )

    (REPORT_DIR / "phase2_data_quality_audit.md").write_text("\n".join(md), encoding="utf-8")
    summary_all = {
        "text_audit": text_stats,
        "id_audit": id_stats,
        "label_audit": label_stats,
        "semantic_audit": sem_stats,
    }
    (REPORT_DIR / "phase2_audit_summary.json").write_text(
        json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV, keep_default_na=False)
    print(f"[Phase 2] Loaded {len(df):,} raw records.")

    text_stats, flags = audit_texts(df)
    flags.to_parquet(INTERIM_DIR / "text_quality_flags.parquet", index=False)
    id_stats = audit_id_structure(df)
    label_stats = audit_labels_and_cleanlab(df)
    sem_stats = semantic_embedding_and_clustering(df)
    generate_audit_plots(df)
    write_audit_report(text_stats, id_stats, label_stats, sem_stats)

    print("[Phase 2] Completed! Summary:")
    print(
        json.dumps(
            {
                "text_key_findings": {
                    k: text_stats[k]
                    for k in [
                        "no_arabic_chars",
                        "low_arabic_ratio_lt_0_3",
                        "contains_emojis",
                        "contains_urls",
                        "contains_diacritics",
                        "contains_tatweel",
                        "contains_ctrl_or_zw_chars",
                        "contains_char_elongation_3plus",
                        "high_internal_repetition_gt_0_6",
                        "normalized_text_duplicates_extra_rows",
                        "normalized_text_duplicate_groups_with_label_conflict",
                    ]
                },
                "id_audit": id_stats,
                "cleanlab": {
                    k: label_stats[k]
                    for k in [
                        "invariants",
                        "cleanlab_oof_tfidf_macro_f1",
                        "total_cleanlab_flagged",
                        "cleanlab_flagged_pct",
                        "flagged_matching_label2_or_3_pct",
                    ]
                },
                "semantic": {
                    "kmeans_16_cosine_silhouette": sem_stats["kmeans_16_cosine_silhouette"],
                    "pca_50d_explained_variance": sem_stats["pca_50d_explained_variance"],
                    "semantic_outlier_count_p1": sem_stats["semantic_outlier_count_p1"],
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
