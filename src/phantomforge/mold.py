"""Parametric two-part silicone casting mold generator backed by CadQuery's OpenCASCADE kernel (OCP)."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass(frozen=True)
class MoldReport:
    """Geometry, cavity-fidelity, and casting-feature report for a two-part mold."""

    mold_top_stl: Path
    mold_bottom_stl: Path
    organ_volume_ml: float
    cavity_volume_ml: float
    cavity_error_pct: float
    top_watertight: bool
    bottom_watertight: bool
    n_pins: int
    n_vents: int
    sprue_radius_mm: float
    vent_radius_mm: float
    box_dims_mm: tuple[float, float, float]


def _ocp_imports() -> dict[str, object]:
    """Import cadquery-ocp (OCP) BRep modules lazily, avoiding VTK GUI import stalls on macOS."""
    try:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
        from OCP.BRepGProp import BRepGProp
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from OCP.GProp import GProp_GProps
        from OCP.StlAPI import StlAPI_Reader, StlAPI_Writer
        from OCP.TopAbs import TopAbs_SHELL
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS, TopoDS_Shape
    except ImportError as exc:
        raise ImportError(
            "cadquery-ocp (OCP) is required for parametric mold generation. "
            "Install via `pip install cadquery` or `pip install cadquery-ocp`."
        ) from exc
    return {
        "Cut": BRepAlgoAPI_Cut,
        "Fuse": BRepAlgoAPI_Fuse,
        "MakeSolid": BRepBuilderAPI_MakeSolid,
        "Sewing": BRepBuilderAPI_Sewing,
        "BRepGProp": BRepGProp,
        "Mesh": BRepMesh_IncrementalMesh,
        "MakeBox": BRepPrimAPI_MakeBox,
        "MakeCyl": BRepPrimAPI_MakeCylinder,
        "gp_Ax2": gp_Ax2,
        "gp_Dir": gp_Dir,
        "gp_Pnt": gp_Pnt,
        "GProps": GProp_GProps,
        "Reader": StlAPI_Reader,
        "Writer": StlAPI_Writer,
        "TopAbs_SHELL": TopAbs_SHELL,
        "TopExp_Explorer": TopExp_Explorer,
        "TopoDS": TopoDS,
        "TopoDS_Shape": TopoDS_Shape,
    }


def _solid_volume_mm3(ocp: dict[str, object], shape: object) -> float:
    props = ocp["GProps"]()  # type: ignore[operator]
    ocp["BRepGProp"].VolumeProperties_s(shape, props)  # type: ignore[attr-defined]
    return float(props.Mass())


def _make_cylinder(
    ocp: dict[str, object],
    x: float,
    y: float,
    z0: float,
    radius: float,
    height: float,
) -> object:
    ax = ocp["gp_Ax2"](ocp["gp_Pnt"](x, y, z0), ocp["gp_Dir"](0.0, 0.0, 1.0))  # type: ignore[operator]
    return ocp["MakeCyl"](ax, float(radius), float(height)).Shape()  # type: ignore[operator]


def _boolean_cut(ocp: dict[str, object], base: object, tool: object) -> object:
    op = ocp["Cut"](base, tool)  # type: ignore[operator]
    op.Build()
    if not op.IsDone():
        raise RuntimeError("OpenCASCADE boolean cut failed")
    return op.Shape()


def _boolean_fuse(ocp: dict[str, object], a: object, b: object) -> object:
    op = ocp["Fuse"](a, b)  # type: ignore[operator]
    op.Build()
    if not op.IsDone():
        raise RuntimeError("OpenCASCADE boolean fuse failed")
    return op.Shape()


def _export_stl(ocp: dict[str, object], shape: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ocp["Mesh"](shape, 0.2, False, 0.5, True)  # type: ignore[operator]
    writer = ocp["Writer"]()  # type: ignore[operator]
    writer.ASCIIMode = False
    ok = writer.Write(shape, str(path))
    if not ok:
        raise RuntimeError(f"Failed to export STL to {path}")


def generate_two_part_mold(
    organ_stl: Path,
    out_dir: Path,
    *,
    wall_margin_mm: float = 12.0,
    sprue_radius_mm: float = 5.0,
    vent_radius_mm: float = 2.0,
    pin_radius_mm: float = 3.0,
    pin_height_mm: float = 6.0,
    clearance_mm: float = 0.25,
    max_cad_faces: int = 1500,
) -> MoldReport:
    """Build a parametric two-part silicone casting mold around an organ STL via OpenCASCADE.

    Subtracts the watertight organ solid from a bounding block, splits on the mid-Z parting plane,
    and adds a pour sprue, two high-point air vents, and four corner alignment pins/sockets.
    """
    ocp = _ocp_imports()
    mesh = trimesh.load_mesh(str(organ_stl))
    if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_watertight:
        raise ValueError(f"Organ mesh {organ_stl} must be a single watertight Trimesh")

    organ_vol_mm3 = float(abs(mesh.volume))
    organ_vol_ml = organ_vol_mm3 / 1000.0

    # Down-sample face count if dense so BRep boolean cut remains fast while preserving volume.
    cad_mesh = mesh
    if len(mesh.faces) > max_cad_faces and hasattr(mesh, "simplify_quadric_decimation"):
        try:
            cad_mesh = mesh.simplify_quadric_decimation(face_count=max_cad_faces)
            if not cad_mesh.is_watertight:
                cad_mesh = mesh
        except Exception:  # noqa: BLE001
            cad_mesh = mesh

    with tempfile.TemporaryDirectory() as tmp:
        cad_stl = Path(tmp) / "organ_cad.stl"
        cad_mesh.export(str(cad_stl))
        stl_shape = ocp["TopoDS_Shape"]()  # type: ignore[operator]
        reader = ocp["Reader"]()  # type: ignore[operator]
        if not reader.Read(stl_shape, str(cad_stl)):
            raise RuntimeError(f"StlAPI_Reader failed on {cad_stl}")

    sew = ocp["Sewing"](1e-2)  # type: ignore[operator]
    sew.Add(stl_shape)
    sew.Perform()
    sewed = sew.SewedShape()
    exp = ocp["TopExp_Explorer"](sewed, ocp["TopAbs_SHELL"])  # type: ignore[operator]
    if not exp.More():
        raise RuntimeError("Could not sew STL into a closed BRep shell")
    organ_solid = ocp["MakeSolid"](ocp["TopoDS"].Shell_s(exp.Current())).Solid()  # type: ignore[operator,attr-defined]

    bmin, bmax = mesh.bounds
    xmin, ymin, zmin = [float(v - wall_margin_mm) for v in bmin]
    xmax, ymax, zmax = [float(v + wall_margin_mm) for v in bmax]
    z_split = 0.5 * (float(bmin[2]) + float(bmax[2]))

    box_dims = (xmax - xmin, ymax - ymin, zmax - zmin)
    block = ocp["MakeBox"](  # type: ignore[operator]
        ocp["gp_Pnt"](xmin, ymin, zmin),  # type: ignore[operator]
        ocp["gp_Pnt"](xmax, ymax, zmax),  # type: ignore[operator]
    ).Shape()
    block_vol_mm3 = _solid_volume_mm3(ocp, block)
    mold_with_cavity = _boolean_cut(ocp, block, organ_solid)
    cavity_vol_mm3 = block_vol_mm3 - _solid_volume_mm3(ocp, mold_with_cavity)
    cavity_vol_ml = cavity_vol_mm3 / 1000.0
    cavity_err_pct = abs(cavity_vol_ml - organ_vol_ml) / max(organ_vol_ml, 1e-9) * 100.0

    # Split into top (z >= z_split) and bottom (z <= z_split) halves.
    pad = 5.0
    top_cutter = ocp["MakeBox"](  # type: ignore[operator]
        ocp["gp_Pnt"](xmin - pad, ymin - pad, zmin - pad),  # type: ignore[operator]
        ocp["gp_Pnt"](xmax + pad, ymax + pad, z_split),  # type: ignore[operator]
    ).Shape()
    bot_cutter = ocp["MakeBox"](  # type: ignore[operator]
        ocp["gp_Pnt"](xmin - pad, ymin - pad, z_split),  # type: ignore[operator]
        ocp["gp_Pnt"](xmax + pad, ymax + pad, zmax + pad),  # type: ignore[operator]
    ).Shape()
    mold_top = _boolean_cut(ocp, mold_with_cavity, top_cutter)
    mold_bottom = _boolean_cut(ocp, mold_with_cavity, bot_cutter)

    # Add pour sprue + two air vents through top mold half down into upper cavity region.
    cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    cy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    sprue_z0 = z_split + 0.25 * (float(bmax[2]) - z_split)
    sprue_h = (zmax - sprue_z0) + 2.0
    sprue = _make_cylinder(ocp, cx, cy, sprue_z0, sprue_radius_mm, sprue_h)
    mold_top = _boolean_cut(ocp, mold_top, sprue)

    vent_dx = max(0.35 * (float(bmax[0]) - float(bmin[0])), sprue_radius_mm + vent_radius_mm + 3.0)
    vent_dy = 0.0
    for sx in (-1.0, 1.0):
        vx = float(np.clip(cx + sx * vent_dx, float(bmin[0]) + vent_radius_mm + 1.0, float(bmax[0]) - vent_radius_mm - 1.0))
        vy = cy + vent_dy
        vent = _make_cylinder(ocp, vx, vy, sprue_z0, vent_radius_mm, sprue_h)
        mold_top = _boolean_cut(ocp, mold_top, vent)

    # Add 4 alignment pins on bottom parting face and oversized sockets in top parting face.
    pin_offset = max(wall_margin_mm * 0.5, pin_radius_mm + 2.0)
    pin_coords = [
        (xmin + pin_offset, ymin + pin_offset),
        (xmax - pin_offset, ymin + pin_offset),
        (xmin + pin_offset, ymax - pin_offset),
        (xmax - pin_offset, ymax - pin_offset),
    ]
    for px, py in pin_coords:
        pin = _make_cylinder(ocp, px, py, z_split - 0.5, pin_radius_mm, pin_height_mm + 0.5)
        mold_bottom = _boolean_fuse(ocp, mold_bottom, pin)
        socket = _make_cylinder(
            ocp, px, py, z_split - 0.5, pin_radius_mm + clearance_mm, pin_height_mm + clearance_mm + 0.5
        )
        mold_top = _boolean_cut(ocp, mold_top, socket)

    out_dir.mkdir(parents=True, exist_ok=True)
    top_stl = out_dir / "mold_top.stl"
    bot_stl = out_dir / "mold_bottom.stl"
    _export_stl(ocp, mold_top, top_stl)
    _export_stl(ocp, mold_bottom, bot_stl)

    top_mesh = trimesh.load_mesh(str(top_stl))
    bot_mesh = trimesh.load_mesh(str(bot_stl))

    return MoldReport(
        mold_top_stl=top_stl,
        mold_bottom_stl=bot_stl,
        organ_volume_ml=organ_vol_ml,
        cavity_volume_ml=cavity_vol_ml,
        cavity_error_pct=cavity_err_pct,
        top_watertight=bool(top_mesh.is_watertight),
        bottom_watertight=bool(bot_mesh.is_watertight),
        n_pins=len(pin_coords),
        n_vents=2,
        sprue_radius_mm=sprue_radius_mm,
        vent_radius_mm=vent_radius_mm,
        box_dims_mm=(float(box_dims[0]), float(box_dims[1]), float(box_dims[2])),
    )
