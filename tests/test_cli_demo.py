"""Milestone M10 end-to-end CLI and demo pipeline tests."""

from pathlib import Path

from typer.testing import CliRunner

from phantomforge.cli import app


def test_cli_demo_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "demo_out"
    res = runner.invoke(app, ["demo", "--out", str(out_dir)])
    assert res.exit_code == 0, res.output
    assert "PhantomForge Demo Complete" in res.output
    assert (out_dir / "liver_synthetic.stl").exists()
    assert (out_dir / "molds" / "mold_top.stl").exists()
    assert (out_dir / "molds" / "mold_bottom.stl").exists()
    assert (out_dir / "hyperelastic_fits_synthetic.png").exists()
    assert (out_dir / "recipe_bo_synthetic.png").exists()
    assert (out_dir / "needle_trace_synthetic.png").exists()
    assert (out_dir / "ultrasound_silicone_synthetic.png").exists()
