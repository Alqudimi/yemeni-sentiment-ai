"""Phase 14 & 21 Verification: Live Unseen Yemeni Dialect Inference Test (Single, Ensemble & HF Pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

from transformers import pipeline

from src.inference import MODELS_DIR, YemeniSentimentClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "reports" / "final_evaluation" / "live_yemeni_predictions.json"

UNSEEN_YEMENI_SAMPLES = [
    ("حب/إعجاب / فخر", "الله يسعدكم والله مسلسل روعة وكفو يا أهل اليمن رفعتم الراس"),
    ("غضب", "حسبنا الله ونعم الوكيل على كل فاسد وظالم دمر البلاد وجوع العباد"),
    ("سخرية", "ههه قالك بيحلوا مشكلة الكهرباء والغاز ذلحين، احلم يا مسكين"),
    ("نفي + خيبة أمل", "ما نشتي هذا الكلام الفاضي، كنا نأمل خير بس للأسف خربتوها"),
    ("حزن", "والله خبر يفجع القلب الله يرحمه ويغفر له ويسكنه فسيح جناته"),
    ("امتنان", "مشكورين وما قصرتوا يا نشامى الله يجزيكم كل خير ويكتب أجركم"),
    ("أمل/تفاؤل", "بإذن الله القادم أجمل وربي بيفرجها على اليمن وأهله قريبًا"),
    ("قلق / خوف", "الله يستر لوين وصل بنا الحال والله إني خايف من اللي جاي"),
    ("فرح", "ألف مبروك الفوز والله موتني ضحك وأسعدتونا اليوم"),
    ("دهشة", "بالله من صدق هذا الكلام؟ مش معقول اللي صار!"),
    ("تعاطف", "حرام والله تقطع قلبي عليه الله يشفيه ويعافيه ويصبر أهله"),
    ("محايد", "نشتي نعرف متى موعد عرض الحلقة القادمة وعلى أي قناة"),
]


def main() -> None:
    single_clf = YemeniSentimentClassifier(model_path_or_id=MODELS_DIR / "best_single_model", mode="single")
    ens_cfg = MODELS_DIR / "yemeni-sentiment-ensemble" / "ensemble_config.json"
    ens_clf = YemeniSentimentClassifier(mode="ensemble", ensemble_config_path=ens_cfg) if ens_cfg.exists() else None

    hf_pipe = pipeline("text-classification", model=str(MODELS_DIR / "best_single_model"), device=0 if single_clf.device.type == "cuda" else -1)

    records = []
    for expected_hint, text in UNSEEN_YEMENI_SAMPLES:
        s_out = single_clf.predict(text, top_k=3)
        e_out = ens_clf.predict(text, top_k=3) if ens_clf is not None else None
        p_out = hf_pipe(text)[0]
        records.append(
            {
                "expected_hint": expected_hint,
                "text": text,
                "single_pred": s_out["predicted_label"],
                "single_conf": s_out["confidence"],
                "single_top3": s_out["top_k"],
                "hf_pipeline_pred": p_out["label"],
                "hf_pipeline_score": round(float(p_out["score"]), 4),
                "ensemble_pred": e_out["predicted_label"] if e_out else None,
                "ensemble_conf": e_out["confidence"] if e_out else None,
                "ensemble_top3": e_out["top_k"] if e_out else None,
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in records:
        print(
            f"[{r['expected_hint']}] -> Single: {r['single_pred']} ({r['single_conf']:.2f}) | "
            f"Ensemble: {r['ensemble_pred']} ({r['ensemble_conf'] or 0:.2f}) | Text: {r['text'][:55]}"
        )


if __name__ == "__main__":
    main()
