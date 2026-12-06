"""Headless UI tests for PhantomForge Streamlit workbench using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_renders_cleanly() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("PhantomForge" in t.value for t in at.title)
    assert len(at.tabs) == 5
