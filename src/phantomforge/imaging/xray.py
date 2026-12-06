"""Optional gVirtualXray (gVXR) radiograph wrapper; fails gracefully if not installed."""

from __future__ import annotations

from pathlib import Path


def render_xray_projection(stl_path: Path, out_png: Path) -> Path:
    """Render a simulated X-ray radiograph from an STL mesh via optional gVXR."""
    try:
        from gvxrPython3 import gvxr  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "gVXR (gvxrPython3) is not installed; skipping optional X-ray simulation. "
            "Install `gVXR` if OpenGL radiographic simulation is needed."
        ) from exc
    raise NotImplementedError(f"gVXR scene configuration for {stl_path} -> {out_png} is optional.")
