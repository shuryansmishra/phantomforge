# Silicone / Hydrogel Casting Protocol (Lab Reference)

> **Note**: Reference protocol for physical lab validation under supervision. No physical casting has been performed in this software-only portfolio project.

## 1. Mold Preparation
1. Inspect 3D-printed `mold_top.stl` and `mold_bottom.stl` for layer gaps; sand parting faces lightly if needed.
2. Apply mold-release spray to both cavity halves and alignment pins; allow to dry 10 min.
3. Assemble mold halves and clamp evenly.

## 2. Silicone Mixing & Degassing
1. Weigh Part A + Part B (e.g., Ecoflex 00-10 / 00-30) and optional softener/silicone oil per `recipe` output; record exact masses, softener %, and ambient temperature in `materials_template.csv`.
2. Mix thoroughly for 2–3 min, scraping container walls.
3. Vacuum-degas until foam rises and collapses (~3–5 min) to prevent trapped air bubbles.

## 3. Pouring & Curing
1. Pour slowly down the sprue until silicone rises cleanly through all high-point air vents.
2. Cure at controlled temperature (`cure_temp_c`) for manufacturer-specified time; record actual cure temperature and duration before demolding.
