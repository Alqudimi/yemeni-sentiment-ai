"""Automated Test Suite for Yemeni Sentiment AI Pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.constants import CANONICAL_LABELS
from src.evaluate import apply_temperature, compute_all_metrics, compute_ece, fit_temperature
from src.preprocessing import YemeniTextPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


class TestYemeniPreprocessing:
    def test_raw_preserves_original_text(self) -> None:
        raw = "والله ما نشتي هذا الكلام!!! 😂😂😂 https://example.com @user123"
        pp = YemeniTextPreprocessor("raw")
        assert pp.clean(raw) == raw

    def test_conservative_preserves_emotional_cues_and_negation(self) -> None:
        raw = "موش مصدق والله كفووووو!! هه هه هه هه هه هه 😍 https://t.co/abc @ali"
        pp = YemeniTextPreprocessor("conservative")
        cleaned = pp.clean(raw)
        assert "موش" in cleaned  # Yemeni negation preserved
        assert "😍" in cleaned  # Emoji preserved
        assert "!!" in cleaned  # Exclamation preserved
        assert "[URL]" in cleaned and "https://" not in cleaned
        assert "[USER]" in cleaned and "@ali" not in cleaned
        assert "كفوو" in cleaned and "كفووووو" not in cleaned  # Extreme elongation capped at 2
        assert "هه هه هه" in cleaned  # Spam laughter capped while preserving laughter

    def test_moderate_keeps_taa_marbuta_distinct(self) -> None:
        pp_mod = YemeniTextPreprocessor("moderate")
        pp_broad = YemeniTextPreprocessor("broad")
        sample = "أحمدُ كَتَبَ حَبيبَةً جميلةً في صَنعاءَ ٢٠٢٥"
        mod = pp_mod.clean(sample)
        broad = pp_broad.clean(sample)
        assert "أ" not in mod and "ا" in mod
        assert "ة" in mod  # Moderate preserves ة
        assert "ة" not in broad and "ه" in broad  # Broad normalizes ة -> ه
        assert "2025" in mod

    def test_canonical_dedup_key_matches_orthographic_variants(self) -> None:
        a = "أحلى مسلسل يمَني!!!"
        b = "احلي مسلسل يمني"
        assert YemeniTextPreprocessor.canonical_dedup_key(a) == YemeniTextPreprocessor.canonical_dedup_key(b)


class TestEvaluationAndCalibration:
    def test_metrics_and_temperature_scaling(self) -> None:
        rng = np.random.default_rng(42)
        n = 320
        c = len(CANONICAL_LABELS)
        y = np.tile(np.arange(c), n // c)
        logits = rng.normal(0, 1.0, size=(n, c))
        logits[np.arange(n), y] += 3.5  # Overconfident correct logits
        raw_probs = apply_temperature(logits, 1.0)
        temp = fit_temperature(logits, y)
        cal_probs = apply_temperature(logits, temp)
        assert temp > 0.0
        m = compute_all_metrics(y, cal_probs)
        assert 0.0 <= m["macro_f1"] <= 1.0
        assert 0.0 <= m["ece"] <= 1.0
        assert len(m["per_class"]) == c
        assert compute_ece(cal_probs, y) <= compute_ece(raw_probs, y) + 0.05


class TestDatasetSplitsAndZeroLeakage:
    @pytest.mark.skipif(not (SPLITS_DIR / "train.parquet").exists(), reason="Splits not built yet")
    def test_splits_exist_and_have_zero_leakage(self) -> None:
        tr = pd.read_parquet(SPLITS_DIR / "train.parquet")
        va = pd.read_parquet(SPLITS_DIR / "val.parquet")
        te = pd.read_parquet(SPLITS_DIR / "test.parquet")

        # All 16 classes present in every split
        assert tr["label_id"].nunique() == len(CANONICAL_LABELS)
        assert va["label_id"].nunique() == len(CANONICAL_LABELS)
        assert te["label_id"].nunique() == len(CANONICAL_LABELS)

        # Zero overlap across IDs, raw texts, normalized keys, and semantic leakage groups
        for col in ("id", "text_raw", "dedup_key", "leakage_group_id"):
            assert len(set(tr[col]) & set(va[col])) == 0, f"Leakage in {col} between train and val"
            assert len(set(tr[col]) & set(te[col])) == 0, f"Leakage in {col} between train and test"
            assert len(set(va[col]) & set(te[col])) == 0, f"Leakage in {col} between val and test"

    @pytest.mark.skipif(not (PROCESSED_DIR / "label_mapping.json").exists(), reason="Label map not built yet")
    def test_label_mapping_consistency(self) -> None:
        lm = json.loads((PROCESSED_DIR / "label_mapping.json").read_text(encoding="utf-8"))
        assert len(lm["label2id"]) == len(CANONICAL_LABELS)
        for lbl, idx in lm["label2id"].items():
            assert lm["id2label"][str(idx)] == lbl


class TestInferenceAndReload:
    @pytest.mark.skipif(not (MODELS_DIR / "best_single_model" / "config.json").exists(), reason="Final model not packaged yet")
    def test_single_model_inference_and_edge_cases(self) -> None:
        from src.inference import YemeniSentimentClassifier

        clf = YemeniSentimentClassifier(model_path_or_id=MODELS_DIR / "best_single_model", mode="single")
        res = clf.predict("الله يسعدكم والله مسلسل روعة وكفو يا أهل اليمن")
        assert res["predicted_label"] in CANONICAL_LABELS
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-3
        assert len(res["probabilities"]) == len(CANONICAL_LABELS)

        # Long text truncation handled safely
        long_text = "والله هذا الكلام ما يعجبني ابدا " * 80
        res_long = clf.predict(long_text)
        assert res_long["predicted_label"] in CANONICAL_LABELS
        assert res_long["truncated"] is True

        # Empty / whitespace input raises clean ValueError
        with pytest.raises(ValueError):
            clf.predict("")
        with pytest.raises(ValueError):
            clf.predict("    ")

    @pytest.mark.skipif(not (MODELS_DIR / "best_single_model" / "config.json").exists(), reason="Final model not packaged yet")
    def test_tokenization_and_model_save_reload_consistency(self, tmp_path: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        src_dir = MODELS_DIR / "best_single_model"
        tok = AutoTokenizer.from_pretrained(src_dir)
        mdl = AutoModelForSequenceClassification.from_pretrained(src_dir).eval()

        sample = "ما نشتي هذا الكلام الفاضي كله كذب يا جماعة"
        enc = tok(sample, return_tensors="pt", truncation=True, max_length=128)
        assert enc["input_ids"].shape[1] > 3
        with torch.no_grad():
            logits_orig = mdl(**enc).logits

        # Save to temporary directory and reload to verify exact serialization parity
        reload_dir = tmp_path / "reloaded_model"
        mdl.save_pretrained(reload_dir)
        tok.save_pretrained(reload_dir)

        tok2 = AutoTokenizer.from_pretrained(reload_dir)
        mdl2 = AutoModelForSequenceClassification.from_pretrained(reload_dir).eval()
        enc2 = tok2(sample, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            logits_reloaded = mdl2(**enc2).logits

        assert torch.allclose(logits_orig, logits_reloaded, atol=1e-5)
        assert mdl2.config.id2label == mdl.config.id2label
