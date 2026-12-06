"""Milestone M5 tests: hyperelastic parameter recovery, CV table, and identifiability warnings."""

from pathlib import Path

import numpy as np

from phantomforge.materials.fit import (
    compare_hyperelastic_models,
    fit_hyperelastic_model,
    generate_synthetic_stress_strain,
    plot_hyperelastic_fits,
)
from phantomforge.materials.models import neo_hookean_stress, prony_relaxation_modulus


def test_neo_hookean_and_mooney_rivlin_recovery_within_10_pct() -> None:
    rng = np.random.default_rng(123)
    lam_nh = np.linspace(1.05, 2.2, 40)
    true_mu = 18.0
    stress_nh = neo_hookean_stress(lam_nh, true_mu) + rng.normal(0.0, 0.3, size=len(lam_nh))
    res_nh = fit_hyperelastic_model(lam_nh, stress_nh, model_name="neo-hookean")
    assert np.isclose(res_nh.params["mu_kpa"], true_mu, rtol=0.10)
    assert res_nh.r2_cv > 0.98

    df_mr = generate_synthetic_stress_strain(
        c10_kpa=22.0, c01_kpa=5.0, lam_max=3.0, n_points=60, noise_kpa=0.4, seed=42
    )
    res_mr = fit_hyperelastic_model(
        df_mr["stretch_lambda"].to_numpy(),
        df_mr["stress_kpa"].to_numpy(),
        model_name="mooney-rivlin",
    )
    assert np.isclose(res_mr.params["c10_kpa"], 22.0, rtol=0.10)
    assert np.isclose(res_mr.params["c01_kpa"], 5.0, rtol=0.10)


def test_compare_table_plot_and_identifiability_warning(tmp_path: Path) -> None:
    df_mr = generate_synthetic_stress_strain(lam_max=2.8, noise_kpa=0.6, seed=7)
    lam = df_mr["stretch_lambda"].to_numpy()
    stress = df_mr["stress_kpa"].to_numpy()
    table, results = compare_hyperelastic_models(lam, stress)
    assert set(table["model"]) == {"neo-hookean", "mooney-rivlin", "ogden"}

    fig_path = tmp_path / "hyperelastic_fits.png"
    plot_hyperelastic_fits(lam, stress, results, fig_path, synthetic=True)
    assert fig_path.exists() and fig_path.stat().st_size > 1000

    # Small stretch range + high noise should trigger identifiability warning on 2-param MR
    df_short = generate_synthetic_stress_strain(
        c10_kpa=10.0, c01_kpa=2.0, lam_max=1.18, n_points=12, noise_kpa=1.5, seed=99
    )
    res_short = fit_hyperelastic_model(
        df_short["stretch_lambda"].to_numpy(),
        df_short["stress_kpa"].to_numpy(),
        model_name="mooney-rivlin",
    )
    assert res_short.identifiability_warning is not None


def test_prony_relaxation_monotonic() -> None:
    t = np.array([0.0, 1.0, 10.0, 100.0])
    e_t = prony_relaxation_modulus(t, e_inf_kpa=5.0, e_terms_kpa=(4.0, 2.0), tau_terms_s=(1.0, 10.0))
    assert np.all(np.diff(e_t) < 0)
    assert np.isclose(e_t[0], 11.0)
