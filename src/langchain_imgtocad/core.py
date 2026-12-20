"""Core pure-Python algorithms for raster preprocessing, outline extraction, and DXF inspection."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import ezdxf
from ezdxf import bbox as ezdxf_bbox
from ezdxf import transform as ezdxf_transform
from PIL import Image, ImageFilter, ImageOps

PreprocessMode = Literal["printed", "sketch"]
ScaleUnit = Literal["mm", "cm", "m"]

UNIT_TO_INSUNITS: dict[str, int] = {
    "mm": 4,
    "cm": 5,
    "m": 6,
}


def compute_otsu_threshold(histogram: list[int]) -> int:
    """Compute a global binary threshold from a 256-bin grayscale histogram using Otsu's method."""
    if len(histogram) != 256:
        raise ValueError("Histogram must contain exactly 256 bins.")

    total = sum(histogram)
    if total == 0:
        return 128

    sum_total = sum(i * count for i, count in enumerate(histogram))
    sum_bg = 0.0
    weight_bg = 0
    max_variance = -1.0
    best_first = 128
    best_last = 128

    for t in range(256):
        weight_bg += histogram[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += t * histogram[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

        if variance > max_variance + 1e-9:
            max_variance = variance
            best_first = t
            best_last = t
        elif abs(variance - max_variance) <= 1e-9:
            best_last = t

    return (best_first + best_last) // 2


def _normalize_sketch_background(gray: Image.Image) -> Image.Image:
    """Suppress uneven paper illumination by normalizing against a smoothed background estimate."""
    width, height = gray.size
    blur_radius = max(8, min(width, height) // 16)
    background = gray.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    src_pixels = gray.load()
    bg_pixels = background.load()
    out = Image.new("L", (width, height), 255)
    out_pixels = out.load()

    for y in range(height):
        for x in range(width):
            bg_val = max(bg_pixels[x, y], 1)
            normalized = int(min(255, max(0, (src_pixels[x, y] / bg_val) * 245.0)))
            out_pixels[x, y] = normalized

    return ImageOps.autocontrast(out, cutoff=1)


def preprocess_cad_image(
    input_path: str | Path,
    output_path: str | Path | None = None,
    mode: PreprocessMode = "printed",
    threshold: int | None = None,
    despeckle: bool = True,
) -> dict[str, Any]:
    """Convert a raster floor plan or sketch into a clean binary PNG suitable for outline extraction."""
    if mode not in ("printed", "sketch"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'printed' or 'sketch'.")
    if threshold is not None and not (0 <= threshold <= 255):
        raise ValueError("threshold must be between 0 and 255.")

    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input image not found: {src}")

    dst = Path(output_path) if output_path else src.with_name(f"{src.stem}_preprocessed.png")
    dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        input_width, input_height = img.size
        gray = img.convert("L")

    if mode == "sketch":
        normalized = _normalize_sketch_background(gray)
    else:
        normalized = ImageOps.autocontrast(gray, cutoff=1)

    if despeckle:
        normalized = normalized.filter(ImageFilter.MedianFilter(size=3))

    threshold_used = threshold if threshold is not None else compute_otsu_threshold(normalized.histogram())
    binary = normalized.point(lambda px: 0 if px < threshold_used else 255, mode="L")
    binary.save(dst, format="PNG")

    hist = binary.histogram()
    total_pixels = input_width * input_height
    fg_pixels = hist[0]
    foreground_ratio = round(fg_pixels / total_pixels, 6) if total_pixels > 0 else 0.0

    return {
        "status": "ok",
        "input_path": str(src),
        "output_path": str(dst),
        "mode": mode,
        "threshold_used": int(threshold_used),
        "despeckle": bool(despeckle),
        "input_size": {"width": input_width, "height": input_height},
        "output_size": {"width": binary.size[0], "height": binary.size[1]},
        "foreground_ratio": foreground_ratio,
    }


def _extract_grid_boundary_segments(
    binary: Image.Image,
    threshold: int,
    flip_y: bool,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Extract exposed unit boundary edges between foreground (< threshold) and background pixels."""
    width, height = binary.size
    pixels = binary.load()

    def is_fg(x: int, y: int) -> bool:
        if x < 0 or y < 0 or x >= width or y >= height:
            return False
        return pixels[x, y] < threshold

    def map_y(y: int) -> int:
        return (height - y) if flip_y else y

    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for y in range(height):
        for x in range(width):
            if not is_fg(x, y):
                continue
            y0 = map_y(y)
            y1 = map_y(y + 1)
            # Top edge
            if not is_fg(x, y - 1):
                segments.append(((x, y0), (x + 1, y0)))
            # Bottom edge
            if not is_fg(x, y + 1):
                segments.append(((x, y1), (x + 1, y1)))
            # Left edge
            if not is_fg(x - 1, y):
                segments.append(((x, y0), (x, y1)))
            # Right edge
            if not is_fg(x + 1, y):
                segments.append(((x + 1, y0), (x + 1, y1)))

    return segments


def _merge_collinear_axis_segments(
    segments: list[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Merge contiguous horizontal and vertical unit segments into maximal spans."""
    horizontals: dict[int, list[tuple[int, int]]] = defaultdict(list)
    verticals: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for (x1, y1), (x2, y2) in segments:
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            horizontals[y1].append((lo, hi))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            verticals[x1].append((lo, hi))

    merged: list[tuple[tuple[int, int], tuple[int, int]]] = []

    for y, spans in sorted(horizontals.items()):
        spans.sort()
        cur_start, cur_end = spans[0]
        for s, e in spans[1:]:
            if s <= cur_end:
                cur_end = max(cur_end, e)
            else:
                merged.append(((cur_start, y), (cur_end, y)))
                cur_start, cur_end = s, e
        merged.append(((cur_start, y), (cur_end, y)))

    for x, spans in sorted(verticals.items()):
        spans.sort()
        cur_start, cur_end = spans[0]
        for s, e in spans[1:]:
            if s <= cur_end:
                cur_end = max(cur_end, e)
            else:
                merged.append(((x, cur_start), (x, cur_end)))
                cur_start, cur_end = s, e
        merged.append(((x, cur_start), (x, cur_end)))

    return merged


def _segment_length(seg: tuple[tuple[int, int], tuple[int, int]]) -> float:
    (x1, y1), (x2, y2) = seg
    return float(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)


def _trace_polylines(
    segments: list[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[list[tuple[int, int]], bool]]:
    """Trace connected axis-aligned segments into open or closed polylines."""
    adj: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (a, b) in enumerate(segments):
        adj[a].append(idx)
        adj[b].append(idx)

    used = [False] * len(segments)
    polylines: list[tuple[list[tuple[int, int]], bool]] = []

    for start_idx, (a, b) in enumerate(segments):
        if used[start_idx]:
            continue
        used[start_idx] = True
        path = [a, b]

        # Extend forward from path[-1]
        while True:
            cur = path[-1]
            next_idx = next((i for i in adj[cur] if not used[i]), None)
            if next_idx is None:
                break
            used[next_idx] = True
            u, v = segments[next_idx]
            nxt = v if u == cur else u
            path.append(nxt)
            if nxt == path[0]:
                break

        # Extend backward from path[0] if not closed
        if path[-1] != path[0]:
            while True:
                cur = path[0]
                next_idx = next((i for i in adj[cur] if not used[i]), None)
                if next_idx is None:
                    break
                used[next_idx] = True
                u, v = segments[next_idx]
                prv = v if u == cur else u
                path.insert(0, prv)
                if prv == path[-1]:
                    break

        closed = len(path) >= 4 and path[0] == path[-1]
        if closed:
            path = path[:-1]
        polylines.append((path, closed))

    return polylines


def _simplify_collinear_points(
    points: list[tuple[int, int]],
    closed: bool,
) -> list[tuple[int, int]]:
    """Remove redundant intermediate vertices lying on the same horizontal or vertical line."""
    if len(points) <= 2:
        return points

    pts = list(points)
    changed = True
    while changed and len(pts) > (3 if closed else 2):
        changed = False
        new_pts: list[tuple[int, int]] = []
        n = len(pts)
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                new_pts.append(pts[i])
                continue
            prev_pt = pts[(i - 1) % n]
            curr_pt = pts[i]
            next_pt = pts[(i + 1) % n]
            collinear = (prev_pt[0] == curr_pt[0] == next_pt[0]) or (
                prev_pt[1] == curr_pt[1] == next_pt[1]
            )
            if collinear:
                changed = True
            else:
                new_pts.append(curr_pt)
        pts = new_pts

    return pts


def _write_svg(
    svg_path: Path,
    width: int,
    height: int,
    wall_polylines: list[tuple[list[tuple[int, int]], bool]],
    outline_polylines: list[tuple[list[tuple[int, int]], bool]],
    flip_y: bool,
) -> None:
    """Write extracted polylines to a clean SVG file."""
    def fmt_pt(pt: tuple[int, int]) -> str:
        x, y = pt
        sy = (height - y) if flip_y else y
        return f"{x},{sy}"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '  <g id="WALLS" fill="none" stroke="#111827" stroke-width="1.5">',
    ]
    for pts, closed in wall_polylines:
        coord_str = " ".join(fmt_pt(p) for p in pts)
        tag = "polygon" if closed else "polyline"
        lines.append(f'    <{tag} points="{coord_str}" />')
    lines.append("  </g>")
    lines.append('  <g id="OUTLINES" fill="none" stroke="#4b5563" stroke-width="1">')
    for pts, closed in outline_polylines:
        coord_str = " ".join(fmt_pt(p) for p in pts)
        tag = "polygon" if closed else "polyline"
        lines.append(f'    <{tag} points="{coord_str}" />')
    lines.append("  </g>")
    lines.append("</svg>")
    svg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bbox_from_points(points: list[tuple[float, float]]) -> dict[str, float]:
    if not points:
        return {
            "min_x": 0.0,
            "min_y": 0.0,
            "max_x": 0.0,
            "max_y": 0.0,
            "width": 0.0,
            "height": 0.0,
        }
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return {
        "min_x": round(float(min_x), 4),
        "min_y": round(float(min_y), 4),
        "max_x": round(float(max_x), 4),
        "max_y": round(float(max_y), 4),
        "width": round(float(max_x - min_x), 4),
        "height": round(float(max_y - min_y), 4),
    }


def extract_raster_to_dxf(
    input_path: str | Path,
    output_dxf_path: str | Path | None = None,
    output_svg_path: str | Path | None = None,
    threshold: int = 128,
    min_segment_length: int = 3,
    layer_walls: str = "WALLS",
    layer_outlines: str = "OUTLINES",
    merge_collinear: bool = True,
    flip_y: bool = True,
) -> dict[str, Any]:
    """Extract 2D vector outlines from a raster image and write an R2010 DXF (and optional SVG)."""
    if not (0 <= threshold <= 255):
        raise ValueError("threshold must be between 0 and 255.")
    if min_segment_length < 1:
        raise ValueError("min_segment_length must be >= 1.")

    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input image not found: {src}")

    dxf_dst = Path(output_dxf_path) if output_dxf_path else src.with_suffix(".dxf")
    dxf_dst.parent.mkdir(parents=True, exist_ok=True)

    svg_dst: Path | None = None
    if output_svg_path:
        svg_dst = Path(output_svg_path)
        svg_dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        width, height = img.size
        gray = img.convert("L")

    raw_segments = _extract_grid_boundary_segments(gray, threshold=threshold, flip_y=flip_y)
    segments = _merge_collinear_axis_segments(raw_segments) if merge_collinear else raw_segments
    filtered_segments = [s for s in segments if _segment_length(s) >= min_segment_length]

    traced = _trace_polylines(filtered_segments)
    wall_polylines: list[tuple[list[tuple[int, int]], bool]] = []
    outline_polylines: list[tuple[list[tuple[int, int]], bool]] = []

    for pts, closed in traced:
        simplified = _simplify_collinear_points(pts, closed=closed)
        if len(simplified) < 2:
            continue
        xs = [p[0] for p in simplified]
        ys = [p[1] for p in simplified]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if span >= max(min_segment_length * 4, 16):
            wall_polylines.append((simplified, closed))
        else:
            outline_polylines.append((simplified, closed))

    doc = ezdxf.new("R2010")
    if layer_walls not in doc.layers:
        doc.layers.add(layer_walls, color=7)
    if layer_outlines not in doc.layers:
        doc.layers.add(layer_outlines, color=8)

    msp = doc.modelspace()
    all_points: list[tuple[float, float]] = []
    entity_count = 0
    vertex_count = 0
    layer_counts: Counter[str] = Counter()

    def add_group(group: list[tuple[list[tuple[int, int]], bool]], layer: str) -> None:
        nonlocal entity_count, vertex_count
        for pts, closed in group:
            float_pts = [(float(x), float(y)) for x, y in pts]
            all_points.extend(float_pts)
            vertex_count += len(float_pts)
            if len(float_pts) == 2 and not closed:
                msp.add_line(float_pts[0], float_pts[1], dxfattribs={"layer": layer})
            else:
                msp.add_lwpolyline(float_pts, close=closed, dxfattribs={"layer": layer})
            entity_count += 1
            layer_counts[layer] += 1

    add_group(wall_polylines, layer_walls)
    add_group(outline_polylines, layer_outlines)
    doc.saveas(dxf_dst)

    if svg_dst is not None:
        _write_svg(svg_dst, width, height, wall_polylines, outline_polylines, flip_y=flip_y)

    return {
        "status": "ok",
        "input_path": str(src),
        "output_dxf_path": str(dxf_dst),
        "output_svg_path": str(svg_dst) if svg_dst is not None else None,
        "entity_count": entity_count,
        "vertex_count": vertex_count,
        "layer_counts": dict(sorted(layer_counts.items())),
        "bbox": _bbox_from_points(all_points),
    }


def _compute_dxf_bbox(doc: ezdxf.document.Drawing) -> dict[str, float]:
    """Compute exact 2D bounding box of modelspace entities."""
    msp = doc.modelspace()
    ext = ezdxf_bbox.extents(msp)
    if ext.has_data:
        min_x, min_y = float(ext.extmin.x), float(ext.extmin.y)
        max_x, max_y = float(ext.extmax.x), float(ext.extmax.y)
        return {
            "min_x": round(min_x, 4),
            "min_y": round(min_y, 4),
            "max_x": round(max_x, 4),
            "max_y": round(max_y, 4),
            "width": round(max_x - min_x, 4),
            "height": round(max_y - min_y, 4),
        }

    # Fallback vertex scan
    points: list[tuple[float, float]] = []
    for entity in msp:
        dxftype = entity.dxftype()
        if dxftype == "LINE":
            points.append((entity.dxf.start.x, entity.dxf.start.y))
            points.append((entity.dxf.end.x, entity.dxf.end.y))
        elif dxftype == "LWPOLYLINE":
            for x, y, *_ in entity.get_points():
                points.append((float(x), float(y)))
        elif dxftype == "POINT":
            points.append((entity.dxf.location.x, entity.dxf.location.y))
    return _bbox_from_points(points)


def inspect_dxf_scale(
    input_path: str | Path,
    reference_pixel_distance: float | None = None,
    real_world_length: float | None = None,
    unit: ScaleUnit = "mm",
    output_scaled_dxf_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect DXF layers, entity counts, bounding box, and optionally rescale to real-world units."""
    if unit not in UNIT_TO_INSUNITS:
        raise ValueError(f"Unsupported unit '{unit}'. Expected one of {sorted(UNIT_TO_INSUNITS)}.")

    has_ref = reference_pixel_distance is not None
    has_len = real_world_length is not None
    if has_ref != has_len:
        raise ValueError("Provide both reference_pixel_distance and real_world_length, or neither.")

    scale_factor: float | None = None
    if has_ref and has_len:
        assert reference_pixel_distance is not None and real_world_length is not None
        if reference_pixel_distance <= 0:
            raise ValueError("reference_pixel_distance must be > 0.")
        if real_world_length <= 0:
            raise ValueError("real_world_length must be > 0.")
        scale_factor = float(real_world_length) / float(reference_pixel_distance)

    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"DXF file not found: {src}")

    doc = ezdxf.readfile(src)
    msp = doc.modelspace()

    entity_counts: Counter[str] = Counter()
    active_layers: set[str] = set()
    for entity in msp:
        entity_counts[entity.dxftype()] += 1
        active_layers.add(entity.dxf.layer)

    all_layers = sorted(active_layers)
    bbox = _compute_dxf_bbox(doc)

    scaled_path_str: str | None = None
    scaled_bbox: dict[str, float] | None = None
    if output_scaled_dxf_path is not None:
        if scale_factor is None:
            raise ValueError(
                "output_scaled_dxf_path requires reference_pixel_distance and real_world_length."
            )
        dst = Path(output_scaled_dxf_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        ezdxf_transform.scale_uniform(msp, scale_factor)
        doc.header["$INSUNITS"] = UNIT_TO_INSUNITS[unit]
        doc.saveas(dst)
        scaled_path_str = str(dst)
        scaled_doc = ezdxf.readfile(dst)
        scaled_bbox = _compute_dxf_bbox(scaled_doc)

    return {
        "status": "ok",
        "input_path": str(src),
        "dxf_version": doc.dxfversion,
        "layers": all_layers,
        "entity_counts": dict(sorted(entity_counts.items())),
        "total_entities": int(sum(entity_counts.values())),
        "bbox": bbox,
        "unit": unit,
        "scale_factor": round(scale_factor, 6) if scale_factor is not None else None,
        "output_scaled_dxf_path": scaled_path_str,
        "scaled_bbox": scaled_bbox,
    }
