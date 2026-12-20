"""LangChain BaseTool wrappers for ImgToCAD local CAD utilities."""

from __future__ import annotations

import json
from typing import Literal, Optional, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from .core import extract_raster_to_dxf, inspect_dxf_scale, preprocess_cad_image


class CADImagePreprocessInput(BaseModel):
    """Input schema for cad_image_preprocess."""

    input_path: str = Field(..., description="Path to the input raster image (PNG, JPEG, or BMP).")
    output_path: Optional[str] = Field(
        default=None,
        description="Optional destination path for the cleaned binary PNG. Defaults to <stem>_preprocessed.png.",
    )
    mode: Literal["printed", "sketch"] = Field(
        default="printed",
        description="Preprocessing profile: 'printed' for clean scans or 'sketch' for uneven-lit hand drawings.",
    )
    threshold: Optional[int] = Field(
        default=None,
        ge=0,
        le=255,
        description="Optional fixed binarization threshold (0-255). When omitted, Otsu's threshold is used.",
    )
    despeckle: bool = Field(
        default=True,
        description="Apply a 3x3 median filter to suppress isolated noise speckles before binarization.",
    )


class CADImagePreprocessTool(BaseTool):
    """Preprocess scanned floor plans or sketches into clean binary PNGs for vectorization."""

    name: str = "cad_image_preprocess"
    description: str = (
        "Preprocess a raster floor plan or sketch (PNG/JPEG/BMP) with grayscale conversion, "
        "background normalization or contrast stretching, optional despeckling, and binarization. "
        "Returns JSON with input/output dimensions, threshold used, foreground pixel ratio, and output path."
    )
    args_schema: Type[BaseModel] = CADImagePreprocessInput

    def _run(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        mode: Literal["printed", "sketch"] = "printed",
        threshold: Optional[int] = None,
        despeckle: bool = True,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        result = preprocess_cad_image(
            input_path=input_path,
            output_path=output_path,
            mode=mode,
            threshold=threshold,
            despeckle=despeckle,
        )
        return json.dumps(result)


class RasterToDXFOutlineInput(BaseModel):
    """Input schema for raster_to_dxf_outline."""

    input_path: str = Field(..., description="Path to a preprocessed or grayscale raster image.")
    output_dxf_path: Optional[str] = Field(
        default=None,
        description="Optional output path for the generated R2010 DXF file.",
    )
    output_svg_path: Optional[str] = Field(
        default=None,
        description="Optional output path to also export an SVG preview of the extracted outlines.",
    )
    threshold: int = Field(
        default=128,
        ge=0,
        le=255,
        description="Pixel intensity cutoff (0-255); pixels darker than this value are treated as foreground.",
    )
    min_segment_length: int = Field(
        default=3,
        ge=1,
        description="Minimum segment length in pixels kept after collinear merging.",
    )
    layer_walls: str = Field(default="WALLS", description="DXF layer name for long structural outlines.")
    layer_outlines: str = Field(default="OUTLINES", description="DXF layer name for secondary outlines.")
    merge_collinear: bool = Field(
        default=True,
        description="Merge contiguous collinear horizontal and vertical boundary edges.",
    )
    flip_y: bool = Field(
        default=True,
        description="Flip the Y-axis from image coordinates (down) to CAD coordinates (up).",
    )


class RasterToDXFOutlineTool(BaseTool):
    """Extract 2D vector outlines from a raster image and export standard R2010 DXF (and optional SVG)."""

    name: str = "raster_to_dxf_outline"
    description: str = (
        "Extract 2D boundary outlines from a binary or grayscale raster image, merge collinear segments, "
        "and export an R2010 DXF file with WALLS/OUTLINES layers plus an optional SVG file. "
        "Returns JSON with entity count, vertex count, bounding box, and output paths."
    )
    args_schema: Type[BaseModel] = RasterToDXFOutlineInput

    def _run(
        self,
        input_path: str,
        output_dxf_path: Optional[str] = None,
        output_svg_path: Optional[str] = None,
        threshold: int = 128,
        min_segment_length: int = 3,
        layer_walls: str = "WALLS",
        layer_outlines: str = "OUTLINES",
        merge_collinear: bool = True,
        flip_y: bool = True,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        result = extract_raster_to_dxf(
            input_path=input_path,
            output_dxf_path=output_dxf_path,
            output_svg_path=output_svg_path,
            threshold=threshold,
            min_segment_length=min_segment_length,
            layer_walls=layer_walls,
            layer_outlines=layer_outlines,
            merge_collinear=merge_collinear,
            flip_y=flip_y,
        )
        return json.dumps(result)


class DXFScaleInspectInput(BaseModel):
    """Input schema for dxf_scale_inspect."""

    input_path: str = Field(..., description="Path to an existing DXF file to inspect.")
    reference_pixel_distance: Optional[float] = Field(
        default=None,
        gt=0,
        description="Known drawing distance in DXF/pixel units corresponding to real_world_length.",
    )
    real_world_length: Optional[float] = Field(
        default=None,
        gt=0,
        description="Real-world measurement corresponding to reference_pixel_distance.",
    )
    unit: Literal["mm", "cm", "m"] = Field(
        default="mm",
        description="Target real-world unit for the computed scale factor and output DXF $INSUNITS.",
    )
    output_scaled_dxf_path: Optional[str] = Field(
        default=None,
        description="Optional path to write a uniformly rescaled copy of the DXF file.",
    )


class DXFScaleInspectTool(BaseTool):
    """Inspect layers, entity counts, and 2D bounding boxes in a DXF file, with optional rescaling."""

    name: str = "dxf_scale_inspect"
    description: str = (
        "Read a DXF file and return JSON summarizing its DXF version, layers, entity counts by type, "
        "and exact 2D bounding box. Optionally computes a real-world scale factor from a reference "
        "distance and writes a rescaled DXF file."
    )
    args_schema: Type[BaseModel] = DXFScaleInspectInput

    def _run(
        self,
        input_path: str,
        reference_pixel_distance: Optional[float] = None,
        real_world_length: Optional[float] = None,
        unit: Literal["mm", "cm", "m"] = "mm",
        output_scaled_dxf_path: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        result = inspect_dxf_scale(
            input_path=input_path,
            reference_pixel_distance=reference_pixel_distance,
            real_world_length=real_world_length,
            unit=unit,
            output_scaled_dxf_path=output_scaled_dxf_path,
        )
        return json.dumps(result)
