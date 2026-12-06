"""Trace-wise layer classification and stiffness regression for needle-insertion force logs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOW_FEATURE_NAMES: tuple[str, ...] = (
    "mean_N",
    "std_N",
    "range_N",
    "slope_N_per_sample",
    "max_rise_N",
    "max_drop_N",
    "net_change_N",
)


@dataclass(frozen=True)
class NeedleEvalReport:
    """Held-out trace evaluation metrics for layer classification and stiffness regression."""

    classifier_metrics: pd.DataFrame
    regressor_metrics: pd.DataFrame
    confusion: np.ndarray
    sim_to_real_note: str


def extract_window_features(
    df: pd.DataFrame,
    *,
    window_samples: int = 24,
    step: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sliding-window force features without ``depth_mm`` to avoid positional memorization.

    Using shape-only statistics forces the classifier to recognize puncture/friction dynamics.
    """
    feats: list[list[float]] = []
    targets: list[int] = []
    groups: list[int] = []

    idx_x = np.arange(window_samples, dtype=np.float64)
    for tid, grp in df.groupby("trace_id", sort=True):
        f = grp["force_N"].to_numpy(dtype=np.float64)
        labels = grp["layer"].to_numpy(dtype=np.int64)
        for s in range(0, len(f) - window_samples, step):
            w = f[s : s + window_samples]
            dw = np.diff(w)
            slope = float(np.polyfit(idx_x, w, 1)[0])
            feats.append(
                [
                    float(w.mean()),
                    float(w.std()),
                    float(w.max() - w.min()),
                    slope,
                    float(dw.max()),
                    float(dw.min()),
                    float(w[-1] - w[0]),
                ]
            )
            targets.append(int(np.bincount(labels[s : s + window_samples]).argmax()))
            groups.append(int(tid))

    return np.asarray(feats, dtype=np.float64), np.asarray(targets, dtype=np.int64), np.asarray(
        groups, dtype=np.int64
    )


def extract_trace_features(
    df: pd.DataFrame,
    *,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate binned mean/max force and needle diameter per whole trace for stiffness regression."""
    feats: list[list[float]] = []
    targets: list[float] = []
    groups: list[int] = []

    for tid, grp in df.groupby("trace_id", sort=True):
        bins = np.array_split(grp["force_N"].to_numpy(dtype=np.float64), n_bins)
        diam = float(grp["diam_mm"].iloc[0]) if "diam_mm" in grp.columns else 0.9
        row = [float(b.mean()) for b in bins] + [float(b.max()) for b in bins] + [diam]
        feats.append(row)
        targets.append(float(grp["E_liver_kpa"].iloc[0]))
        groups.append(int(tid))

    return np.asarray(feats, dtype=np.float64), np.asarray(targets, dtype=np.float64), np.asarray(
        groups, dtype=np.int64
    )


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    window_samples: int = 24,
    step: int = 6,
    seed: int = 42,
) -> NeedleEvalReport:
    """Train baselines and gradient-boosted models on trace-disjoint train/test DataFrames.

    Enforces zero ``trace_id`` overlap between train and test splits to prevent temporal leakage.
    """
    train_ids = set(train_df["trace_id"].unique().tolist())
    test_ids = set(test_df["trace_id"].unique().tolist())
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("Train and test splits share trace_id values (data leakage).")

    x_tr, y_tr, _ = extract_window_features(train_df, window_samples=window_samples, step=step)
    x_te, y_te, _ = extract_window_features(test_df, window_samples=window_samples, step=step)

    clf_rows: list[dict[str, object]] = []
    maj_class = int(np.bincount(y_tr).argmax())
    maj_pred = np.full_like(y_te, maj_class)
    clf_rows.append(
        {
            "model": "majority_class",
            "accuracy": float(accuracy_score(y_te, maj_pred)),
            "macro_f1": float(f1_score(y_te, maj_pred, average="macro")),
        }
    )

    best_pred = maj_pred
    for name, clf in [
        ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("hist_gradient_boosting", HistGradientBoostingClassifier(random_state=seed)),
    ]:
        clf.fit(x_tr, y_tr)
        pred = clf.predict(x_te)
        clf_rows.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_te, pred)),
                "macro_f1": float(f1_score(y_te, pred, average="macro")),
            }
        )
        best_pred = pred

    conf = confusion_matrix(y_te, best_pred)

    xr_tr, yr_tr, _ = extract_trace_features(train_df)
    xr_te, yr_te, _ = extract_trace_features(test_df)
    reg_rows: list[dict[str, object]] = []
    for name, reg in [
        ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ("hist_gradient_boosting", HistGradientBoostingRegressor(random_state=seed)),
    ]:
        reg.fit(xr_tr, yr_tr)
        pred_r = reg.predict(xr_te)
        reg_rows.append(
            {
                "model": name,
                "mae_kpa": float(mean_absolute_error(yr_te, pred_r)),
                "r2": float(r2_score(yr_te, pred_r)),
            }
        )

    return NeedleEvalReport(
        classifier_metrics=pd.DataFrame(clf_rows),
        regressor_metrics=pd.DataFrame(reg_rows),
        confusion=conf,
        sim_to_real_note=(
            "Evaluated on domain-randomized SYNTHETIC traces only; "
            "sim-to-real transfer to physical phantoms/tissue is not guaranteed without lab fine-tuning."
        ),
    )
