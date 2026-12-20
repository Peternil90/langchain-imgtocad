"""LangChain toolkit bundling local raster-to-CAD preprocessing, outline extraction, and DXF inspection tools."""

from __future__ import annotations

from langchain_core.tools import BaseTool, BaseToolkit

from .tools import CADImagePreprocessTool, DXFScaleInspectTool, RasterToDXFOutlineTool


class ImgToCADToolkit(BaseToolkit):
    """Toolkit providing deterministic local CAD preprocessing, vectorization, and inspection tools."""

    def get_tools(self) -> list[BaseTool]:
        """Return all ImgToCAD LangChain tools."""
        return [
            CADImagePreprocessTool(),
            RasterToDXFOutlineTool(),
            DXFScaleInspectTool(),
        ]
