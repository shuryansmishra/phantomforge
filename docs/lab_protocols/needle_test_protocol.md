# Needle-Insertion Force Test Protocol (Lab Reference)

> **Note**: Reference protocol for future robotic/linear-stage validation. Current `phantomforge needle` models are trained on **synthetic** traces (`sim-to-real transfer is not guaranteed`).

## 1. Experimental Setup
1. Mount phantom on a rigid backing plate under a calibrated load cell / F/T sensor on a motorized linear stage.
2. Record needle gauge/diameter (`diam_mm`), insertion speed (mm/s), and phantom layer thicknesses.

## 2. CSV Logging Format
Save recorded runs following `docs/needle_template.csv`:
- Required columns: `trace_id,depth_mm,force_N`
- Optional metadata/labels: `layer,E_liver_kpa,diam_mm,synthetic` (set `synthetic=False` for real bench traces).
3. Evaluate simulated vs. real traces separately and fine-tune classifiers on real lab traces before robotic deployment.
