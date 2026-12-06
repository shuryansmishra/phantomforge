"""Milestone M6 tests: synthetic needle-force traces, trace-wise splits, and ML baselines."""

from pathlib import Path

import pytest

from phantomforge.needle.classify import (
    WINDOW_FEATURE_NAMES,
    extract_window_features,
    train_and_evaluate,
)
from phantomforge.needle.simulate import generate_needle_dataset, plot_needle_trace


def test_needle_trace_wise_ml_and_plot(tmp_path: Path) -> None:
    train_df = generate_needle_dataset(120, seed=42, trace_id_offset=0)
    test_df = generate_needle_dataset(40, seed=99, trace_id_offset=1000)

    assert bool(train_df["synthetic"].all())
    assert "depth_mm" not in WINDOW_FEATURE_NAMES

    x_tr, _, g_tr = extract_window_features(train_df)
    assert x_tr.shape[1] == len(WINDOW_FEATURE_NAMES)
    assert set(g_tr).isdisjoint(set(test_df["trace_id"].unique()))

    report = train_and_evaluate(train_df, test_df, seed=42)
    clf_map = report.classifier_metrics.set_index("model")
    assert clf_map.loc["hist_gradient_boosting", "macro_f1"] > clf_map.loc["majority_class", "macro_f1"]
    assert clf_map.loc["hist_gradient_boosting", "accuracy"] > 0.65

    reg_map = report.regressor_metrics.set_index("model")
    assert reg_map.loc["hist_gradient_boosting", "r2"] > 0.70

    plot_path = tmp_path / "needle_trace_synthetic.png"
    plot_needle_trace(test_df, plot_path)
    assert plot_path.exists() and plot_path.stat().st_size > 1000


def test_trace_leakage_raises() -> None:
    df = generate_needle_dataset(20, seed=1, trace_id_offset=0)
    with pytest.raises(ValueError, match="leakage"):
        train_and_evaluate(df, df)
