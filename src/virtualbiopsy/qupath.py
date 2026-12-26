"""QuPath-compatible GeoJSON exporter for VirtualBiopsy TMA punching & spatial ROI planning.

Produces standards-compliant GeoJSON FeatureCollections directly importable into
QuPath (v0.4+/v0.5+) with pixel coordinates, physical micrometer metadata, 64-vertex
circular punch ROIs, and tissue boundary contours.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _circle_ring(cx: float, cy: float, r: float, n_verts: int = 64) -> list[list[float]]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_verts, endpoint=False)
    ring = [[round(float(cx + r * math.cos(a)), 2), round(float(cy + r * math.sin(a)), 2)] for a in angles]
    ring.append(ring[0])
    return ring


def _hex_to_rgb(hex_color: str) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def export_cores_to_qupath_geojson(
    out_path: str | Path,
    slide_id: str,
    core_centers_px: np.ndarray,
    core_radius_px: float,
    um_per_px: float,
    method_name: str,
    color_hex: str = "#C83E37",
    tissue_bbox_px: tuple[float, float, float, float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export planned multi-core punch coordinates to a QuPath GeoJSON FeatureCollection."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rgb = _hex_to_rgb(color_hex)
    features: list[dict[str, Any]] = []

    if tissue_bbox_px is not None:
        x0, y0, x1, y1 = [round(float(v), 2) for v in tissue_bbox_px]
        features.append({
            "type": "Feature",
            "id": f"{slide_id}_{method_name}_tissue_bbox",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
            },
            "properties": {
                "objectType": "annotation",
                "name": f"{slide_id} Tissue Bounds",
                "classification": {"name": "TissueBounds", "color": [148, 163, 184]},
                "isLocked": True,
                "slide_id": slide_id,
                "um_per_px": round(float(um_per_px), 4),
            },
        })

    core_diam_mm = 2.0 * float(core_radius_px) * float(um_per_px) / 1000.0
    for idx, (cx, cy) in enumerate(np.asarray(core_centers_px, dtype=float), 1):
        features.append({
            "type": "Feature",
            "id": f"{slide_id}_{method_name}_core_{idx}",
            "geometry": {
                "type": "Polygon",
                "coordinates": [_circle_ring(cx, cy, core_radius_px, n_verts=64)],
            },
            "properties": {
                "objectType": "annotation",
                "name": f"{method_name}_Core{idx}",
                "classification": {"name": f"VirtualBiopsy_{method_name}", "color": rgb},
                "isLocked": False,
                "measurements": {
                    "center_x_px": round(float(cx), 2),
                    "center_y_px": round(float(cy), 2),
                    "center_x_um": round(float(cx * um_per_px), 1),
                    "center_y_um": round(float(cy * um_per_px), 1),
                    "radius_px": round(float(core_radius_px), 2),
                    "diameter_mm": round(core_diam_mm, 3),
                },
                "slide_id": slide_id,
                "method": method_name,
                "core_index": idx,
                **(metadata or {}),
            },
        })

    fc = {
        "type": "FeatureCollection",
        "metadata": {
            "generator": "VirtualBiopsy QuPath TMA/ROI Exporter",
            "slide_id": slide_id,
            "method": method_name,
            "um_per_px": round(float(um_per_px), 4),
            "n_cores": int(len(core_centers_px)),
            "core_diameter_mm": round(core_diam_mm, 3),
            **(metadata or {}),
        },
        "features": features,
    }
    out_p.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    validate_qupath_geojson(out_p)
    return out_p


def validate_qupath_geojson(path: str | Path) -> dict[str, Any]:
    """Validate schema and geometry for an exported QuPath GeoJSON file."""
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    assert obj.get("type") == "FeatureCollection", f"Invalid GeoJSON type in {p}"
    feats = obj.get("features", [])
    assert len(feats) >= 1, f"Empty features in {p}"
    n_cores = 0
    for f in feats:
        assert f.get("type") == "Feature"
        geom = f["geometry"]
        assert geom["type"] == "Polygon"
        ring = geom["coordinates"][0]
        assert ring[0] == ring[-1], f"Unclosed polygon ring in {p}"
        arr = np.asarray(ring, dtype=float)
        assert np.isfinite(arr).all(), f"Non-finite coordinates in {p}"
        assert (arr >= 0.0).all(), f"Negative pixel coordinates in {p}"
        props = f["properties"]
        assert props.get("objectType") == "annotation"
        if "core_index" in props:
            n_cores += 1
            m = props["measurements"]
            assert m["diameter_mm"] > 0 and m["radius_px"] > 0
    assert n_cores >= 1, f"No core ROIs found in {p}"
    return {"file": p.name, "n_features": len(feats), "n_cores": n_cores, "status": "VALID"}
