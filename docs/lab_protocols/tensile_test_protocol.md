# Mechanical Tensile / Compression Test Protocol (Lab Reference)

> **Note**: Reference protocol aligned with ASTM D412 (tension) / ASTM D575 (compression) concepts for future lab measurement.

## 1. Specimen Preparation
1. Cast dog-bone tensile coupons or cylindrical compression plugs alongside each phantom batch from the same degassed mix.
2. Measure cross-sectional area ($A_0$) and gauge length ($L_0$) at 3 points using calibrated calipers.

## 2. Data Logging
1. Record force $F$ (N) and displacement $\Delta L$ (mm) at a fixed strain rate; note strain rate in metadata (soft tissues/elastomers are strain-rate dependent).
2. Convert to stretch $\lambda = 1 + \Delta L / L_0$ and nominal stress $\sigma = F / A_0$ (kPa).
3. Export columns `stretch_lambda,stress_kpa` (plus `batch_id,strain_rate_per_s,measured`) for `phantomforge fit`.
4. Record summary modulus and mix parameters in `materials_template.csv` before calling `phantomforge recipe` (minimum 8 measured batches required).
