"""Phase 11: Scientific Evaluation, Probability Calibration (Temperature Scaling) & Error Analysis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import arabic_reshaper
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from bidi.algorithm import get_display
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.constants import CANONICAL_LABELS

NEGATION_RE = re.compile(r"(?:^|\s)(?:ما|مش|موش|مو|لا|ولا|محد|مافي|مافيش|ليس|ليست|لم|لن|بلا|بدون|غير|مابش|ماعاد|معاد)(?:\s|$)")
LAUGHTER_RE = re.compile(r"هه+|هع+|خ{3,}")
PUNCT_EMOT_RE = re.compile(r"[!؟?]")


def ar_plot(text: str) -> str:
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return str(text)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (L1)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def compute_brier_multiclass(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    y_oh = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on Validation logits minimizing NLL."""
    val_logits_f64 = val_logits.astype(np.float64)

    def nll_obj(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = val_logits_f64 / t
        p = softmax(scaled, axis=1)
        p = np.clip(p, 1e-12, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(val_labels)), val_labels])))

    res = minimize(nll_obj, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(res.x[0]))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits.astype(np.float64) / float(temperature), axis=1)


def compute_all_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    label_names: list[str] = CANONICAL_LABELS,
    label_2_arr: np.ndarray | None = None,
    label_3_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the complete required scientific evaluation metric suite."""
    num_classes = len(label_names)
    probs = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)

    labels_idx = list(range(num_classes))
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "nll": float(log_loss(y_true, probs, labels=labels_idx)),
        "ece": compute_ece(probs, y_true, n_bins=15),
        "brier_score": compute_brier_multiclass(probs, y_true, num_classes),
    }

    # Top-2 and Top-3 accuracy
    top3 = np.argsort(-probs, axis=1)[:, :3]
    metrics["top2_accuracy"] = float(np.mean([y_true[i] in top3[i, :2] for i in range(len(y_true))]))
    metrics["top3_accuracy"] = float(np.mean([y_true[i] in top3[i, :3] for i in range(len(y_true))]))

    # Multi-label aware Any-Label Accuracy (does top-1 prediction match label_1, label_2, or label_3?)
    if label_2_arr is not None:
        pred_names = np.array([label_names[i] for i in y_pred])
        true_l1_names = np.array([label_names[i] for i in y_true])
        l2_s = np.asarray(label_2_arr, dtype=str)
        l3_s = np.asarray(label_3_arr, dtype=str) if label_3_arr is not None else np.full(len(y_true), "")
        any_match = (pred_names == true_l1_names) | ((l2_s != "") & (pred_names == l2_s)) | ((l3_s != "") & (pred_names == l3_s))
        metrics["any_label_accuracy"] = float(np.mean(any_match))

    # ROC-AUC and PR-AUC (One-vs-Rest)
    try:
        y_bin = label_binarize(y_true, classes=labels_idx)
        metrics["roc_auc_ovr_macro"] = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
        metrics["roc_auc_ovr_weighted"] = float(roc_auc_score(y_bin, probs, average="weighted", multi_class="ovr"))
        metrics["pr_auc_macro"] = float(average_precision_score(y_bin, probs, average="macro"))
        metrics["pr_auc_weighted"] = float(average_precision_score(y_bin, probs, average="weighted"))
    except Exception as e:
        metrics["roc_auc_error"] = str(e)

    # Per-class metrics
    cls_rep = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for lbl in label_names:
        d = cls_rep[lbl]
        per_class[lbl] = {
            "precision": round(float(d["precision"]), 4),
            "recall": round(float(d["recall"]), 4),
            "f1": round(float(d["f1-score"]), 4),
            "support": int(d["support"]),
        }
    metrics["per_class"] = per_class
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    out_path: Path,
    title: str = "Normalized Confusion Matrix (16 Yemeni Sentiment Classes)",
    label_names: list[str] = CANONICAL_LABELS,
) -> None:
    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(13, 11), dpi=160)
    ar_lbls = [ar_plot(x) for x in label_names]
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=ar_lbls,
        yticklabels=ar_lbls,
        ax=ax,
        annot_kws={"size": 7},
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Primary Class (label_1)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_reliability_diagram(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    y_true: np.ndarray,
    out_path: Path,
    n_bins: int = 15,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    for ax, probs, title in [
        (axes[0], probs_raw, f"Before Calibration (ECE={compute_ece(probs_raw, y_true):.4f})"),
        (axes[1], probs_cal, f"After Temperature Scaling (ECE={compute_ece(probs_cal, y_true):.4f})"),
    ]:
        conf = np.max(probs, axis=1)
        acc = (np.argmax(probs, axis=1) == y_true).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            m = (conf >= bins[i]) & (conf <= bins[i + 1]) if i == 0 else (conf > bins[i]) & (conf <= bins[i + 1])
            if np.any(m):
                xs.append(np.mean(conf[m]))
                ys.append(np.mean(acc[m]))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.bar(xs, ys, width=1.0 / n_bins * 0.85, alpha=0.7, color="#2a7b9b", edgecolor="black", label="Observed Accuracy")
        ax.set_title(title)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_error_analysis(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    out_dir: Path,
    model_name: str,
    label_names: list[str] = CANONICAL_LABELS,
) -> dict[str, Any]:
    """Produce deep scientific Error Analysis report (confusions, negation, sarcasm, close probs, multi-label)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = df_eval["label_id"].to_numpy()
    y_pred = np.argmax(probs, axis=1)
    sorted_p = np.sort(probs, axis=1)
    top1_p = sorted_p[:, -1]
    top2_p = sorted_p[:, -2]
    margin = top1_p - top2_p

    df_err = df_eval[["id", "text_raw", "label_1", "label_2", "label_3", "label_id"]].copy()
    df_err["pred_id"] = y_pred
    df_err["pred_label"] = [label_names[i] for i in y_pred]
    df_err["top1_prob"] = np.round(top1_p, 4)
    df_err["top2_prob"] = np.round(top2_p, 4)
    df_err["prob_margin"] = np.round(margin, 4)
    df_err["is_correct"] = y_true == y_pred
    df_err["matches_secondary_label"] = (
        (~df_err["is_correct"])
        & ((df_err["pred_label"] == df_err["label_2"]) | (df_err["pred_label"] == df_err["label_3"]))
    )

    wrong = df_err[~df_err["is_correct"]]
    n_wrong = len(wrong)
    sec_match_cnt = int(wrong["matches_secondary_label"].sum())

    # Top 15 confused pairs
    top_pairs = (
        wrong.groupby(["label_1", "pred_label"])
        .agg(count=("id", "size"), secondary_match=("matches_secondary_label", "sum"))
        .sort_values("count", ascending=False)
        .head(15)
        .reset_index()
    )

    # Slice analysis
    texts = df_eval["text_raw"].astype(str)
    word_lens = texts.str.split().str.len()
    slices = {
        "all_samples": np.ones(len(df_eval), dtype=bool),
        "contains_negation": texts.str.contains(NEGATION_RE).to_numpy(),
        "contains_laughter_he": texts.str.contains(LAUGHTER_RE).to_numpy(),
        "contains_excl_or_quest": texts.str.contains(PUNCT_EMOT_RE).to_numpy(),
        "very_short_le_3_words": (word_lens <= 3).to_numpy(),
        "medium_4_to_20_words": ((word_lens >= 4) & (word_lens <= 20)).to_numpy(),
        "long_gt_20_words": (word_lens > 20).to_numpy(),
        "has_secondary_label": (df_eval["label_2"].astype(str).str.strip() != "").to_numpy(),
        "single_label_only": (df_eval["label_2"].astype(str).str.strip() == "").to_numpy(),
        "low_margin_lt_0_15": (margin < 0.15),
        "high_conf_ge_0_80": (top1_p >= 0.80),
        "sarcasm_true_class": (df_eval["label_1"] == "سخرية").to_numpy(),
    }

    slice_metrics = {}
    for sname, mask in slices.items():
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float((y_true[mask] == y_pred[mask]).mean())
        mf1 = float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))
        wf1 = float(f1_score(y_true[mask], y_pred[mask], average="weighted", zero_division=0))
        slice_metrics[sname] = {
            "count": cnt,
            "accuracy": round(acc, 4),
            "macro_f1": round(mf1, 4),
            "weighted_f1": round(wf1, 4),
        }

    # Save detailed wrong predictions CSV for audit
    wrong.sort_values("top1_prob", ascending=False).to_csv(out_dir / "error_cases_detailed.csv", index=False)

    # Collect illustrative examples
    high_conf_wrong = wrong.sort_values("top1_prob", ascending=False).head(15).to_dict("records")
    close_prob_wrong = wrong[wrong["prob_margin"] < 0.10].head(15).to_dict("records")
    negation_wrong = wrong[texts.loc[wrong.index].str.contains(NEGATION_RE)].head(10).to_dict("records")
    sarcasm_wrong = wrong[wrong["label_1"] == "سخرية"].head(10).to_dict("records")

    summary = {
        "model_name": model_name,
        "total_eval": int(len(df_eval)),
        "total_errors": int(n_wrong),
        "error_rate": round(n_wrong / max(len(df_eval), 1), 4),
        "errors_matching_secondary_label_count": sec_match_cnt,
        "errors_matching_secondary_label_pct": round(100.0 * sec_match_cnt / max(n_wrong, 1), 2),
        "top_confused_pairs": top_pairs.to_dict("records"),
        "slice_performance": slice_metrics,
        "high_confidence_errors_sample": high_conf_wrong[:10],
        "close_probability_errors_sample": close_prob_wrong[:10],
        "negation_errors_sample": negation_wrong[:8],
        "sarcasm_errors_sample": sarcasm_wrong[:8],
    }

    (out_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Markdown Error Analysis Report
    md = [
        f"# Error Analysis Report — `{model_name}`",
        "",
        f"- **Evaluated Samples**: {len(df_eval):,}",
        f"- **Total Errors (Primary `label_1`)**: {n_wrong:,} ({100.0 * n_wrong / len(df_eval):.2f}%)",
        f"- **Errors Matching Human Secondary Labels (`label_2`/`label_3`)**: **{sec_match_cnt:,}** ({summary['errors_matching_secondary_label_pct']:.2f}% of all errors!)",
        "",
        "## 1. Top 15 Confused Class Pairs",
        "| True (`label_1`) | Predicted | Error Count | Matched `label_2`/`label_3` |",
        "|---|---|---:|---:|",
    ]
    for r in top_pairs.to_dict("records"):
        md.append(f"| `{r['label_1']}` | `{r['pred_label']}` | {r['count']} | {r['secondary_match']} |")

    md.extend(
        [
            "",
            "## 2. Linguistic & Difficulty Slice Breakdown",
            "| Slice | Count | Accuracy | Macro F1 | Weighted F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for sname, sm in slice_metrics.items():
        md.append(f"| `{sname}` | {sm['count']:,} | {sm['accuracy']:.4f} | {sm['macro_f1']:.4f} | {sm['weighted_f1']:.4f} |")

    def _fmt_cases(title: str, cases: list[dict[str, Any]]) -> None:
        md.extend(["", f"## {title}"])
        for i, c in enumerate(cases, 1):
            txt = str(c["text_raw"]).replace("\n", " ")[:220]
            l2 = f" (l2=`{c['label_2']}`)" if c.get("label_2") else ""
            md.append(
                f"{i}. **True**: `{c['label_1']}`{l2} | **Pred**: `{c['pred_label']}` (p={c['top1_prob']}, margin={c['prob_margin']}) — {txt}"
            )

    _fmt_cases("3. High-Confidence Misclassifications", high_conf_wrong[:10])
    _fmt_cases("4. Close-Probability / Ambiguous Cases (margin < 0.10)", close_prob_wrong[:10])
    _fmt_cases("5. Negation Error Cases", negation_wrong[:8])
    _fmt_cases("6. Sarcasm (`سخرية`) Error Cases", sarcasm_wrong[:8])

    (out_dir / "error_analysis_report.md").write_text("\n".join(md), encoding="utf-8")
    return summary
