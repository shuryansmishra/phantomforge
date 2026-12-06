"""Milestone M8 tests: Gaussian-process recipe predictor, <8 row guard, and BO benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phantomforge.materials.recipe_gp import (
    benchmark_bo_vs_random,
    suggest_next_recipe,
    synthetic_hidden_lab_modulus,
)


def _make_synthetic_recipes(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    soft = rng.uniform(0.0, 60.0, size=n)
    temp = rng.uniform(25.0, 80.0, size=n)
    mod = [synthetic_hidden_lab_modulus(float(s), float(t), rng) for s, t in zip(soft, temp)]
    return pd.DataFrame(
        {
            "batch_id": [f"syn_{i}" for i in range(n)],
            "silicone_grade": "Ecoflex-approx",
            "softener_pct": soft,
            "cure_temp_c": temp,
            "cure_time_min": 60.0,
            "modulus_kpa": mod,
            "test_method": "synthetic",
            "synthetic": True,
        }
    )


def test_refuses_fewer_than_8_rows() -> None:
    df_small = _make_synthetic_recipes(7, seed=1)
    with pytest.raises(ValueError, match="fewer than 8"):
        suggest_next_recipe(df_small, target_kpa=8.0)


def test_suggest_next_and_benchmark(tmp_path: Path) -> None:
    df = _make_synthetic_recipes(10, seed=42)
    sug = suggest_next_recipe(df, target_kpa=8.0, seed=42)
    assert 0.0 <= sug.softener_pct <= 60.0
    assert 25.0 <= sug.cure_temp_c <= 80.0
    assert sug.uncertainty_kpa > 0.0

    plot_path = tmp_path / "recipe_bo.png"
    summary = benchmark_bo_vs_random(n_init=8, n_iter=3, n_reps=2, out_plot=plot_path)
    assert len(summary) == 3
    assert plot_path.exists() and plot_path.stat().st_size > 1000
