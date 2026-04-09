#!/usr/bin/env python3
# =========================================================
# Model   30: Cancer Screening Referral Classifier
# Domain : Health & Medicine
# File   : cancer_screening_referral_classifier.onnx
# Output : cancer_referral_score
# =========================================================
# Flags whether a patient's symptom cluster and risk profile warrants urgent cancer screening referral.
#
# Input features (shape [1, 5]):
#   [0] unexplained_weight_loss        — Unexplained weight loss >5% → 1
#   [1] persistent_symptoms            — Symptoms > 3 weeks 0–1
#   [2] age_norm                       — Age / 80
#   [3] family_cancer_history          — First-degree relative with cancer 0 or 1
#   [4] smoking_pack_years_norm        — Pack-years / 40
#
# Score < 0.5 → ROUTINE FOLLOW-UP ✅
# Score ≥ 0.5 → URGENT REFERRAL ⚠️
#
# Run : py run_cancer_screening_referral_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cancer_screening_referral_classifier.onnx")

print(f"\nLoading cancer_screening_referral_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "URGENT REFERRAL ⚠️" if score >= 0.5 else "ROUTINE FOLLOW-UP ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Cancer Screening Referral Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Young no risk factors", "values": [0.0, 0.0, 0.2, 0.0, 0.0], "expected": "ROUTINE"},
    {"label": "Elder smoker with symptoms", "values": [1.0, 0.9, 0.8, 1.0, 0.8], "expected": "URGENT REFERRAL"},
    {"label": "Middle-aged with family history", "values": [0.0, 0.5, 0.4, 1.0, 0.0], "expected": "URGENT REFERRAL"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: unexplained_weight_loss, persistent_symptoms, age_norm, family_cancer_history, smoking_pack_years_norm\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
