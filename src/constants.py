"""Shared canonical constants for the Yemeni Sentiment AI project."""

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

LABEL2ID = {lbl: idx for idx, lbl in enumerate(CANONICAL_LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(CANONICAL_LABELS)}
