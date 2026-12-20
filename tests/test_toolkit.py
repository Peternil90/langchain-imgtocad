"""Unit and end-to-end integration tests for langchain-imgtocad."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import ezdxf
import pytest
from langchain_core.tools import BaseTool
from PIL import Image, ImageDraw

from langchain_imgtocad import (
    CADImagePreprocessTool,
    DXFScaleInspectTool,
    ImgToCADToolkit,
    RasterToDXFOutlineTool,
)


def _create_noisy_floorplan(path: Path) -> Path:
    """Create a synthetic rectangular floor-plan sketch with isolated noise pixels."""
    img = Image.new("RGB", (240, 180), (242, 238, 228))
    draw = ImageDraw.Draw(img)

    # Outer rectangular room walls (160x100 px outer box, wall thickness 6 px)
    draw.rectangle((40, 40, 200, 140), outline=(25, 25, 25), width=6)
    # Interior partition wall
    draw.line((120, 40, 120, 140), fill=(25, 25, 25), width=5)

    # Small isolated noise speckles (removed by 3x3 median filter)
    speckles = [(10, 10), (15, 22), (225, 160), (200, 15), (30, 165), (90, 85), (155, 95)]
    for sx, sy in speckles:
        draw.point((sx, sy), fill=(0, 0, 0))

    img.save(path, format="PNG")
    return path


def test_toolkit_exports_valid_base_tools() -> None:
    toolkit = ImgToCADToolkit()
    tools = toolkit.get_tools()

    assert len(tools) == 3
    for tool in tools:
        assert isinstance(tool, BaseTool)
        schema = tool.get_input_schema().model_json_schema()
        assert schema["type"] == "object"
        assert "input_path" in schema["properties"]

    names = [t.name for t in tools]
    assert names == [
        "cad_image_preprocess",
        "raster_to_dxf_outline",
        "dxf_scale_inspect",
    ]


def test_end_to_end_preprocess_vectorize_and_scale(tmp_path: Path) -> None:
    raw_png = _create_noisy_floorplan(tmp_path / "floorplan_raw.png")
    clean_png = tmp_path / "floorplan_clean.png"
    out_dxf = tmp_path / "floorplan_outline.dxf"
    out_svg = tmp_path / "floorplan_outline.svg"
    scaled_dxf = tmp_path / "floorplan_scaled_mm.dxf"

    # 1. Preprocess (sketch mode with despeckle)
    prep_tool = CADImagePreprocessTool()
    prep_res = json.loads(
        prep_tool.invoke(
            {
                "input_path": str(raw_png),
                "output_path": str(clean_png),
                "mode": "sketch",
                "despeckle": True,
            }
        )
    )
    assert prep_res["status"] == "ok"
    assert clean_png.exists()
    assert prep_res["input_size"] == {"width": 240, "height": 180}
    assert prep_res["output_size"] == {"width": 240, "height": 180}
    assert 0.0 < prep_res["foreground_ratio"] < 0.5

    # Verify binary output contains only 0 and 255
    with Image.open(clean_png) as img:
        values = set(img.getdata())
    assert values.issubset({0, 255})

    # 2. Extract 2D outlines to DXF and SVG
    vec_tool = RasterToDXFOutlineTool()
    vec_res = json.loads(
        vec_tool.invoke(
            {
                "input_path": str(clean_png),
                "output_dxf_path": str(out_dxf),
                "output_svg_path": str(out_svg),
            }
        )
    )
    assert vec_res["status"] == "ok"
    assert out_dxf.exists()
    assert out_svg.exists()
    assert vec_res["entity_count"] > 0
    assert vec_res["vertex_count"] >= 4
    assert vec_res["bbox"]["width"] > 100
    assert vec_res["bbox"]["height"] > 80

    # Verify SVG is well-formed XML
    tree = ET.parse(out_svg)
    root = tree.getroot()
    assert root.tag.endswith("svg")

    # 3. Inspect DXF and rescale by a known reference wall length
    inspect_tool = DXFScaleInspectTool()
    unscaled = json.loads(inspect_tool.invoke({"input_path": str(out_dxf)}))
    assert unscaled["status"] == "ok"
    assert unscaled["dxf_version"] == "AC1024"  # R2010
    assert unscaled["total_entities"] == vec_res["entity_count"]
    assert "WALLS" in unscaled["layers"]
    assert unscaled["bbox"]["width"] > 0
    assert unscaled["bbox"]["height"] > 0
    assert unscaled["scale_factor"] is None

    scale_ratio = 50.0  # 100 px -> 5000 mm
    scaled = json.loads(
        inspect_tool.invoke(
            {
                "input_path": str(out_dxf),
                "reference_pixel_distance": 100.0,
                "real_world_length": 5000.0,
                "unit": "mm",
                "output_scaled_dxf_path": str(scaled_dxf),
            }
        )
    )
    assert scaled["status"] == "ok"
    assert scaled_dxf.exists()
    assert scaled["scale_factor"] == pytest.approx(scale_ratio)

    # Read back scaled DXF independently with ezdxf
    doc = ezdxf.readfile(scaled_dxf)
    assert doc.header["$INSUNITS"] == 4  # mm
    entities = list(doc.modelspace())
    assert len(entities) == unscaled["total_entities"]

    orig_w = unscaled["bbox"]["width"]
    orig_h = unscaled["bbox"]["height"]
    scaled_w = scaled["scaled_bbox"]["width"]
    scaled_h = scaled["scaled_bbox"]["height"]
    assert scaled_w == pytest.approx(orig_w * scale_ratio, rel=1e-4)
    assert scaled_h == pytest.approx(orig_h * scale_ratio, rel=1e-4)


def test_preprocess_printed_mode_with_fixed_threshold(tmp_path: Path) -> None:
    raw_png = _create_noisy_floorplan(tmp_path / "printed.png")
    out_png = tmp_path / "printed_out.png"

    res = json.loads(
        CADImagePreprocessTool().invoke(
            {
                "input_path": str(raw_png),
                "output_path": str(out_png),
                "mode": "printed",
                "threshold": 140,
                "despeckle": False,
            }
        )
    )
    assert res["status"] == "ok"
    assert res["mode"] == "printed"
    assert res["threshold_used"] == 140
    assert res["despeckle"] is False
    assert out_png.exists()


def test_inspect_validation_errors(tmp_path: Path) -> None:
    dxf_path = tmp_path / "sample.dxf"
    doc = ezdxf.new("R2010")
    doc.modelspace().add_line((0, 0), (10, 0), dxfattribs={"layer": "WALLS"})
    doc.saveas(dxf_path)

    tool = DXFScaleInspectTool()
    with pytest.raises(ValueError, match="both reference_pixel_distance and real_world_length"):
        tool.invoke({"input_path": str(dxf_path), "reference_pixel_distance": 10.0})

    with pytest.raises(ValueError, match="requires reference_pixel_distance and real_world_length"):
        tool.invoke(
            {
                "input_path": str(dxf_path),
                "output_scaled_dxf_path": str(tmp_path / "out.dxf"),
            }
        )
