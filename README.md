# langchain-imgtocad

LangChain tools for local raster floor-plan preprocessing, 2D outline extraction to DXF/SVG, and CAD drawing scale inspection.

Zero GPU, zero OpenCV, and zero external API keys required for local workflows — built on `langchain-core`, `pydantic`, `Pillow`, and `ezdxf`.

## Installation

```bash
pip install langchain-imgtocad
```

## Included Tools

| Tool class | Tool `name` | Purpose |
| --- | --- | --- |
| `CADImagePreprocessTool` | `cad_image_preprocess` | Convert PNG/JPEG/BMP scans or sketches into clean binary PNGs with grayscale conversion, contrast/background normalization, optional despeckling, and Otsu or fixed thresholding. |
| `RasterToDXFOutlineTool` | `raster_to_dxf_outline` | Extract exposed 2D boundary outlines, merge collinear segments, trace polylines, and export standard R2010 `DXF` (`WALLS` / `OUTLINES` layers) plus optional `SVG`. |
| `DXFScaleInspectTool` | `dxf_scale_inspect` | Read any DXF file to report version, layers, entity counts, and exact 2D bounding box; optionally compute a real-world scale factor (`mm` / `cm` / `m`) and export a rescaled DXF. |

## Quickstart

```python
import json
from langchain_imgtocad import ImgToCADToolkit

toolkit = ImgToCADToolkit()
tools = {tool.name: tool for tool in toolkit.get_tools()}

# 1. Clean up a floor-plan scan or sketch
prep_out = json.loads(tools["cad_image_preprocess"].invoke({
    "input_path": "floorplan_raw.png",
    "output_path": "floorplan_clean.png",
    "mode": "sketch",
    "despeckle": True,
}))

# 2. Extract 2D outlines to DXF and SVG
vec_out = json.loads(tools["raster_to_dxf_outline"].invoke({
    "input_path": prep_out["output_path"],
    "output_dxf_path": "floorplan_outline.dxf",
    "output_svg_path": "floorplan_outline.svg",
}))

# 3. Inspect bounding box and rescale to millimeters
inspect_out = json.loads(tools["dxf_scale_inspect"].invoke({
    "input_path": vec_out["output_dxf_path"],
    "reference_pixel_distance": 100.0,
    "real_world_length": 5000.0,
    "unit": "mm",
    "output_scaled_dxf_path": "floorplan_scaled_mm.dxf",
}))

print(inspect_out["scaled_bbox"])
```

## LangGraph Example

```python
from langchain_imgtocad import ImgToCADToolkit
from langgraph.prebuilt import ToolNode

toolkit = ImgToCADToolkit()
tools = toolkit.get_tools()
tool_node = ToolNode(tools)

# Bind `tools` to any tool-calling chat model:
# llm_with_tools = llm.bind_tools(tools)
```

## Local Package vs. Web Studio

Use `langchain-imgtocad` locally when you need deterministic, scriptable preprocessing, grid-boundary outline extraction, and `ezdxf`-based scale inspection inside Python agents or CI pipelines.

For complex architectural scans requiring AI-assisted cleanup, interactive editing, or browser-based export without local Python setup, see the documentation and web studio at [imgtocad.com/docs/langchain](https://imgtocad.com/docs/langchain).

## License

MIT — Copyright (c) 2026 Peternil90
