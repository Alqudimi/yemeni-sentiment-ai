"""Phase 3: Yemeni Arabic Dialect-Aware Text Preprocessing Pipeline.

Provides 4 empirically comparable strategies while ALWAYS preserving `text_raw`:
  1. `raw`          : Unmodified text (except stripping NUL bytes)
  2. `conservative` : Unicode NFKC, remove control/zero-width/tatweel, normalize URLs/@mentions,
                      cap extreme char elongation (4+ -> 2) & spam laughter repetitions,
                      collapse whitespace. Preserves diacritics, hamzas, emojis, punctuation,
                      negations, profanity, and all dialectal forms.
  3. `moderate`     : `conservative` + remove Arabic diacritics, normalize Alef variants
                      (إأآٱ -> ا), normalize Arabic-Indic digits (٠-٩ -> 0-9), cap excessive
                      punctuation (!!! -> !!). Keeps ة vs ه and ى vs ي distinct.
  4. `broad`        : `moderate` + normalize ى -> ي, ة -> ه, unwrap #hashtags (replace _ with space),
                      normalize Persian/extended letters (پ چ گ ڤ ك ي).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

Strategy = Literal["raw", "conservative", "moderate", "broad"]

CTRL_ZW_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]")
TATWEEL_RE = re.compile(r"\u0640+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_.\u0600-\u06FF]+")
MULTI_SPACE_RE = re.compile(r"\s+")
# Keep expressive doubling (2 chars) like كفوو / خاايف / هه, compress 4+ consecutive identical chars to 2
ELONGATION_RE = re.compile(r"(.)\1{3,}")
# Compress spam laughter chains like "هه هه هه هه هه ..." (5+ repeats -> 3 repeats) while preserving laughter signal
LAUGHTER_SPAM_RE = re.compile(r"((?:هه+|هع+|خ+)(?:\s+|$)){5,}")
PUNCT_REPEAT_RE = re.compile(r"([!؟?.,،؛])\1{2,}")
ALEF_RE = re.compile(r"[إأآٱ]")
HASHTAG_RE = re.compile(r"#([\w\u0600-\u06FF]+)")

ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
EXTENDED_ARABIC_MAP = str.maketrans({
    "ى": "ي",
    "ة": "ه",
    "ك": "ك",
    "ک": "ك",
    "ی": "ي",
    "پ": "ب",
    "چ": "ج",
    "گ": "ق",
    "ڤ": "ف",
    "ژ": "ز",
})


class YemeniTextPreprocessor:
    """Deterministic Yemeni-dialect-preserving preprocessor with selectable strategy."""

    VALID_STRATEGIES = ("raw", "conservative", "moderate", "broad")

    def __init__(self, strategy: Strategy = "conservative") -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from {self.VALID_STRATEGIES}")
        self.strategy = strategy

    def clean(self, text: str) -> str:
        if text is None:
            return ""
        s = str(text)
        if self.strategy == "raw":
            return s.replace("\x00", "")

        # --- Stage 1: Conservative (safe, zero emotional signal loss) ---
        s = unicodedata.normalize("NFKC", s)
        s = CTRL_ZW_RE.sub("", s)
        s = TATWEEL_RE.sub("", s)
        s = URL_RE.sub(" [URL] ", s)
        s = MENTION_RE.sub(" [USER] ", s)
        s = LAUGHTER_SPAM_RE.sub("هه هه هه ", s)
        s = ELONGATION_RE.sub(r"\1\1", s)
        s = MULTI_SPACE_RE.sub(" ", s).strip()

        if self.strategy == "conservative":
            return s

        # --- Stage 2: Moderate (orthographic unification preserving ة/ه and ى/ي) ---
        s = DIACRITICS_RE.sub("", s)
        s = ALEF_RE.sub("ا", s)
        s = s.translate(ARABIC_INDIC_MAP)
        s = PUNCT_REPEAT_RE.sub(r"\1\1", s)
        s = MULTI_SPACE_RE.sub(" ", s).strip()

        if self.strategy == "moderate":
            return s

        # --- Stage 3: Broad (full Arabic normalization + hashtag unwrapping) ---
        s = HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", s)
        s = s.translate(EXTENDED_ARABIC_MAP)
        s = MULTI_SPACE_RE.sub(" ", s).strip()
        return s

    @staticmethod
    def canonical_dedup_key(text: str) -> str:
        """Aggressive key used ONLY for duplicate detection (never fed to the model)."""
        s = unicodedata.normalize("NFKC", str(text or ""))
        s = CTRL_ZW_RE.sub("", s)
        s = DIACRITICS_RE.sub("", s)
        s = TATWEEL_RE.sub("", s)
        s = URL_RE.sub("", s)
        s = MENTION_RE.sub("", s)
        s = ALEF_RE.sub("ا", s)
        s = s.translate(ARABIC_INDIC_MAP).translate(EXTENDED_ARABIC_MAP)
        # Keep only Arabic/Latin letters and digits for exact-meaning duplicate check
        s = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9]+", " ", s)
        s = MULTI_SPACE_RE.sub(" ", s).strip().lower()
        return s


def preprocess_text(text: str, strategy: Strategy = "conservative") -> str:
    return YemeniTextPreprocessor(strategy=strategy).clean(text)
