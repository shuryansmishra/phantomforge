"""Gaussian-process recipe predictor and Bayesian optimization for silicone stiffness tuning."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

DEFAULT_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = (
    (0.0, 25.0),
    (60.0, 80.0),
)
MIN_ROWS_FOR_GP = 8


@dataclass(frozen=True)
class RecipeSuggestion:
    """Suggested silicone mix recipe with GP predicted modulus and uncertainty."""

    softener_pct: float
    cure_temp_c: float
    predicted_kpa: float
    uncertainty_kpa: float


def synthetic_hidden_lab_modulus(
    softener_pct: float,
    cure_temp_c: float,
    rng: np.random.Generator | None = None,
    noise_kpa: float = 0.5,
) -> float:
    """Synthetic surrogate response surface for benchmarking Bayesian optimization (SYNTHETIC)."""
    e_kpa = 120.0 * float(np.exp(-0.045 * softener_pct)) * (1.0 + 0.004 * (cure_temp_c - 25.0))
    if rng is not None and noise_kpa > 0:
        e_kpa += float(rng.normal(0.0, noise_kpa))
    return e_kpa


def _scale_inputs(
    x: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    return (x - lo) / (hi - lo)


def fit_recipe_gp(
    df: pd.DataFrame,
    *,
    bounds: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_BOUNDS,
    min_rows: int = MIN_ROWS_FOR_GP,
    seed: int = 42,
) -> GaussianProcessRegressor:
    """Fit a Matern-5/2 + WhiteKernel Gaussian process mapping recipe features to modulus (kPa).

    Refuses to fit when fewer than ``min_rows`` (default 8) measured batches are provided.
    """
    if len(df) < min_rows:
        raise ValueError(
            f"Refusing to fit GP on fewer than {min_rows} rows (got {len(df)}); "
            "collect more measured batches first."
        )
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    x = _scale_inputs(df[["softener_pct", "cure_temp_c"]].to_numpy(dtype=np.float64), lo, hi)
    y = df["modulus_kpa"].to_numpy(dtype=np.float64)

    kernel = ConstantKernel(1.0) * Matern(length_scale=[0.5, 0.5], nu=2.5) + WhiteKernel(
        noise_level=0.05
    )
    gp = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(x, y)
    return gp


def suggest_next_recipe(
    df: pd.DataFrame,
    *,
    target_kpa: float = 8.0,
    kappa: float = 1.0,
    n_cand: int = 4000,
    bounds: tuple[tuple[float, float], tuple[float, float]] = DEFAULT_BOUNDS,
    min_rows: int = MIN_ROWS_FOR_GP,
    seed: int = 42,
) -> RecipeSuggestion:
    """Select the next silicone recipe minimizing ``|mu(x) - target| - kappa * sigma(x)``."""
    gp = fit_recipe_gp(df, bounds=bounds, min_rows=min_rows, seed=seed)
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    rng = np.random.default_rng(seed)
    cand = rng.uniform(lo, hi, size=(n_cand, 2))
    mu, sd = gp.predict(_scale_inputs(cand, lo, hi), return_std=True)
    idx = int(np.argmin(np.abs(mu - target_kpa) - kappa * sd))
    return RecipeSuggestion(
        softener_pct=float(cand[idx, 0]),
        cure_temp_c=float(cand[idx, 1]),
        predicted_kpa=float(mu[idx]),
        uncertainty_kpa=float(sd[idx]),
    )


def benchmark_bo_vs_random(
    *,
    target_kpa: float = 8.0,
    n_init: int = 8,
    n_iter: int = 10,
    n_reps: int = 8,
    kappa: float = 1.0,
    out_plot: Path | None = None,
) -> pd.DataFrame:
    """Benchmark GP Bayesian optimization against random search on the synthetic surrogate."""
    lo = np.asarray(DEFAULT_BOUNDS[0], dtype=np.float64)
    hi = np.asarray(DEFAULT_BOUNDS[1], dtype=np.float64)
    bo_hist = np.zeros((n_reps, n_iter), dtype=np.float64)
    rs_hist = np.zeros((n_reps, n_iter), dtype=np.float64)

    for rep in range(n_reps):
        rng_bo = np.random.default_rng(100 + rep)
        x_init = rng_bo.uniform(lo, hi, size=(n_init, 2))
        y_init = [synthetic_hidden_lab_modulus(float(r[0]), float(r[1]), rng_bo) for r in x_init]
        df_bo = pd.DataFrame(
            {
                "softener_pct": x_init[:, 0],
                "cure_temp_c": x_init[:, 1],
                "modulus_kpa": y_init,
                "synthetic": True,
            }
        )
        for step in range(n_iter):
            sug = suggest_next_recipe(df_bo, target_kpa=target_kpa, kappa=kappa, seed=rep * 50 + step)
            y_new = synthetic_hidden_lab_modulus(sug.softener_pct, sug.cure_temp_c, rng_bo)
            df_bo = pd.concat(
                [
                    df_bo,
                    pd.DataFrame(
                        [
                            {
                                "softener_pct": sug.softener_pct,
                                "cure_temp_c": sug.cure_temp_c,
                                "modulus_kpa": y_new,
                                "synthetic": True,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            bo_hist[rep, step] = float(np.min(np.abs(df_bo["modulus_kpa"].to_numpy() - target_kpa)))

        rng_rs = np.random.default_rng(500 + rep)
        x_rs = rng_rs.uniform(lo, hi, size=(n_init + n_iter, 2))
        y_rs = np.array(
            [synthetic_hidden_lab_modulus(float(r[0]), float(r[1]), rng_rs) for r in x_rs]
        )
        for step in range(n_iter):
            rs_hist[rep, step] = float(np.min(np.abs(y_rs[: n_init + step + 1] - target_kpa)))

    batches = np.arange(n_init + 1, n_init + n_iter + 1)
    summary = pd.DataFrame(
        {
            "batch": batches,
            "bo_median_err_kpa": np.median(bo_hist, axis=0),
            "bo_iqr_kpa": np.percentile(bo_hist, 75, axis=0) - np.percentile(bo_hist, 25, axis=0),
            "random_median_err_kpa": np.median(rs_hist, axis=0),
            "random_iqr_kpa": np.percentile(rs_hist, 75, axis=0)
            - np.percentile(rs_hist, 25, axis=0),
            "synthetic": True,
        }
    )

    if out_plot is not None:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.plot(
            summary["batch"],
            summary["bo_median_err_kpa"],
            marker="o",
            color="#1f7a8c",
            label="GP Bayesian optimization",
        )
        ax.plot(
            summary["batch"],
            summary["random_median_err_kpa"],
            marker="s",
            color="#7a4fa3",
            label="Random search",
        )
        ax.set_xlabel("Number of casting batches")
        ax.set_ylabel(f"Best |E - {target_kpa:.1f}| (kPa)")
        ax.set_title(f"Recipe Search Convergence (Median over {n_reps} runs, SYNTHETIC)")
        ax.legend()
        fig.tight_layout()
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_plot, dpi=160)
        plt.close(fig)

    return summary
