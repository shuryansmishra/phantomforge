"""Milestone M0 scaffold smoke tests."""

from pathlib import Path

from typer.testing import CliRunner

from phantomforge.cli import app
from phantomforge.config import DEFAULT_CONFIG_PATH, MATERIALS_CONFIG_PATH, load_config


def test_configs_load() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    mat = load_config(MATERIALS_CONFIG_PATH)
    assert cfg["seed"] == 42
    assert "tissues" in mat
    assert Path(DEFAULT_CONFIG_PATH).exists()


def test_cli_version_and_demo() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert "phantomforge 0.1.0" in res.output
