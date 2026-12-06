"""Nonlinear least-squares hyperelastic fitting with uncertainty, CV, and identifiability checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from phantomforge.materials.models import (
    mooney_rivlin_stress,
    neo_hookean_stress,
    ogden_1term_stress,
)


@dataclass(frozen=True)
class FitResult:
    """Fitted hyperelastic model parameters, standard errors, CV scores, and identifiability note."""

    model_name: str
    param_names: tuple[str, ...]
    params: dict[str, float]
    param_se: dict[str, float]
    r2_train: float
    rmse_train_kpa: float
    r2_cv: float
    rmse_cv_kpa: float
    condition_number: float
    identifiability_warning: str | None


_MODEL_SPECS: dict[
    str,
    tuple[
        tuple[str, ...],
        Callable[..., np.ndarray],
        tuple[float, ...],
        tuple[tuple[float, ...], tuple[float, ...]],
    ],
] = {
    "neo-hookean": (("mu_kpa",), neo_hookean_stress, (10.0,), ((1e-4,), (1e4,))),
    "mooney-rivlin": (
        ("c10_kpa", "c01_kpa"),
        mooney_rivlin_stress,
        (10.0, 2.0),
        ((0.0, 0.0), (1e4, 1e4)),
    ),
    "ogden": (
        ("mu_kpa", "alpha"),
        ogden_1term_stress,
        (10.0, 2.0),
        ((1e-4, 0.1), (1e4, 15.0)),
    ),
}


def _fit_once(
    lam: np.ndarray,
    stress: np.ndarray,
    fn: Callable[..., np.ndarray],
    x0: tuple[float, ...],
    bounds: tuple[tuple[float, ...], tuple[float, ...]],
) -> tuple[np.ndarray, np.ndarray, float]:
    res = least_squares(
        lambda p: fn(lam, *p) - stress,
        x0=np.array(x0, dtype=np.float64),
        bounds=bounds,
    )
    dof = max(len(lam) - len(res.x), 1)
    s2 = float(np.sum(res.fun**2) / dof)
    jtj = res.jac.T @ res.jac
    cond = float(np.linalg.cond(jtj)) if jtj.size > 0 else float("inf")
    cov = np.linalg.pinv(jtj) * s2
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return res.x, se, cond


def fit_hyperelastic_model(
    lam: np.ndarray,
    stress_kpa: np.ndarray,
    *,
    model_name: str = "mooney-rivlin",
    n_folds: int = 5,
    seed: int = 42,
) -> FitResult:
    """Fit a hyperelastic model via ``least_squares``, estimating parameter SEs and K-fold CV R^2.

    Flags high Jacobian condition numbers or large relative standard errors as non-identifiable.
    """
    key = model_name.lower()
    if key not in _MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(_MODEL_SPECS)}")

    lam_arr = np.asarray(lam, dtype=np.float64)
    stress_arr = np.asarray(stress_kpa, dtype=np.float64)
    if np.any(lam_arr <= 0):
        raise ValueError("Stretch lambda must be strictly positive")
    if len(lam_arr) < 4:
        raise ValueError(f"Need at least 4 stress-strain points, got {len(lam_arr)}")

    names, fn, x0, bounds = _MODEL_SPECS[key]
    params_arr, se_arr, cond = _fit_once(lam_arr, stress_arr, fn, x0, bounds)
    pred_train = fn(lam_arr, *params_arr)
    r2_tr = float(r2_score(stress_arr, pred_train))
    rmse_tr = float(np.sqrt(np.mean((stress_arr - pred_train) ** 2)))

    k = min(n_folds, len(lam_arr))
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    preds_cv = np.zeros_like(stress_arr)
    for tr_idx, te_idx in kf.split(lam_arr):
        p_fold, _, _ = _fit_once(lam_arr[tr_idx], stress_arr[tr_idx], fn, x0, bounds)
        preds_cv[te_idx] = fn(lam_arr[te_idx], *p_fold)
    r2_cv = float(r2_score(stress_arr, preds_cv))
    rmse_cv = float(np.sqrt(np.mean((stress_arr - preds_cv) ** 2)))

    params_dict = {n: float(v) for n, v in zip(names, params_arr, strict=True)}
    se_dict = {n: float(v) for n, v in zip(names, se_arr, strict=True)}

    warning: str | None = None
    rel_se_max = max(
        (se_dict[n] / max(abs(params_dict[n]), 1e-6)) for n in names
    )
    if cond > 1000.0 or rel_se_max > 0.5:
        warning = (
            f"Poor parameter identifiability (cond={cond:.1f}, max_rel_SE={rel_se_max:.2f}); "
            "extend stretch range or prefer fewer parameters."
        )

    return FitResult(
        model_name=key,
        param_names=names,
        params=params_dict,
        param_se=se_dict,
        r2_train=r2_tr,
        rmse_train_kpa=rmse_tr,
        r2_cv=r2_cv,
        rmse_cv_kpa=rmse_cv,
        condition_number=cond,
        identifiability_warning=warning,
    )


def compare_hyperelastic_models(
    lam: np.ndarray,
    stress_kpa: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, FitResult]]:
    """Fit Neo-Hookean, Mooney-Rivlin, and Ogden models and return a comparison DataFrame."""
    results: dict[str, FitResult] = {}
    rows: list[dict[str, object]] = []
    for name in ("neo-hookean", "mooney-rivlin", "ogden"):
        res = fit_hyperelastic_model(lam, stress_kpa, model_name=name, n_folds=n_folds, seed=seed)
        results[name] = res
        param_str = ", ".join(
            f"{k}={res.params[k]:.2f}±{res.param_se[k]:.2f}" for k in res.param_names
        )
        rows.append(
            {
                "model": name,
                "r2_train": res.r2_train,
                "r2_cv": res.r2_cv,
                "rmse_cv_kpa": res.rmse_cv_kpa,
                "cond_number": res.condition_number,
                "params_kpa": param_str,
                "warning": res.identifiability_warning or "",
            }
        )
    return pd.DataFrame(rows), results


def generate_synthetic_stress_strain(
    *,
    c10_kpa: float = 22.0,
    c01_kpa: float = 5.0,
    lam_max: float = 2.8,
    n_points: int = 45,
    noise_kpa: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic uniaxial Mooney-Rivlin stress-strain data (SYNTHETIC)."""
    rng = np.random.default_rng(seed)
    lam = np.linspace(1.02, lam_max, n_points)
    clean = mooney_rivlin_stress(lam, c10_kpa, c01_kpa)
    noisy = clean + rng.normal(0.0, noise_kpa, size=n_points)
    return pd.DataFrame({"stretch_lambda": lam, "stress_kpa": noisy, "synthetic": True})


def plot_hyperelastic_fits(
    lam: np.ndarray,
    stress_kpa: np.ndarray,
    results: dict[str, FitResult],
    out_path: Path,
    *,
    synthetic: bool = True,
) -> Path:
    """Save a two-panel stress-strain fit and residual diagnostic figure."""
    lam_arr = np.asarray(lam, dtype=np.float64)
    stress_arr = np.asarray(stress_kpa, dtype=np.float64)
    lam_grid = np.linspace(float(lam_arr.min()), float(lam_arr.max()), 150)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    tag = "SYNTHETIC" if synthetic else "MEASURED"
    axes[0].scatter(lam_arr, stress_arr, s=18, color="#333333", label=f"Data ({tag})")

    for name, color in [("neo-hookean", "#7a4fa3"), ("mooney-rivlin", "#1f7a8c"), ("ogden", "#c98a00")]:
        res = results[name]
        fn = _MODEL_SPECS[name][1]
        p = [res.params[k] for k in res.param_names]
        axes[0].plot(
            lam_grid,
            fn(lam_grid, *p),
            color=color,
            linewidth=2,
            label=f"{name} (CV R²={res.r2_cv:.3f})",
        )
        resid = stress_arr - fn(lam_arr, *p)
        axes[1].scatter(lam_arr, resid, s=14, color=color, alpha=0.8, label=name)

    axes[0].set_xlabel("Stretch λ")
    axes[0].set_ylabel("Nominal stress (kPa)")
    axes[0].set_title(f"Hyperelastic Fits ({tag})")
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="#666666", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Stretch λ")
    axes[1].set_ylabel("Residual (kPa)")
    axes[1].set_title(f"Fit Residuals ({tag})")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
