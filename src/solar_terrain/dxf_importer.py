"""Importação de faces 3DFACE de um arquivo DXF para um TIN métrico."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import math

import ezdxf
import numpy as np

from .mesh import TerrainMesh

# Unidades DXF segundo $INSUNITS. Unidade desconhecida exige confirmação.
INSUNITS = {1: "in", 2: "ft", 4: "mm", 5: "cm", 6: "m", 7: "km"}
UNIT_TO_METERS = {"m": 1.0, "cm": 0.01, "mm": 0.001,
                  "ft": 0.3048, "in": 0.0254, "km": 1000.0}


class DXFImportError(ValueError):
    pass


def inspect_dxf(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    entities = Counter(e.dxftype() for e in msp)
    layer_faces = Counter(e.dxf.layer for e in msp if e.dxftype() == "3DFACE")
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    return {"file": str(path), "file_size_bytes": path.stat().st_size,
            "insunits_code": code, "declared_units": INSUNITS.get(code, "unknown"),
            "entities": dict(entities), "face_layers": dict(layer_faces)}


def _face_xyz(entity) -> list[np.ndarray]:
    points = [np.array(getattr(entity.dxf, f"vtx{k}"), dtype=np.float64) for k in range(4)]
    # Uma 3DFACE triangular pode repetir vtx0 ou vtx3. Preservar ordem cíclica.
    unique = []
    for point in points:
        if not any(np.allclose(point, previous, rtol=0, atol=1e-9) for previous in unique):
            unique.append(point)
    return unique


def import_dxf(path: str | Path, *, units: str = "m", layer: str | None = None,
               vertex_tolerance_m: float = 1e-4,
               crs: str | None = None) -> TerrainMesh:
    """Importa 3DFACE (triângulos/quadriláteros) sem inferir unidades a partir das coordenadas.

    units='auto' respeita $INSUNITS somente quando definido e conhecido.
    Outros valores sobrepõem os metadados do DXF. CRS não é inferido.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not (math.isfinite(vertex_tolerance_m) and vertex_tolerance_m > 0):
        raise DXFImportError("A tolerância de vértice deve ser positiva e finita")
    doc = ezdxf.readfile(path)
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    declared = INSUNITS.get(code, "unknown")
    actual = declared if units == "auto" else units
    if actual not in UNIT_TO_METERS:
        raise DXFImportError(f"Unidade '{actual}' desconhecida. Especifique m, mm, cm, ft, in ou km.")
    factor = UNIT_TO_METERS[actual]
    vertex_map: dict[tuple[int, int, int], int] = {}
    vertices: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    handles: list[str] = []
    counters = Counter()
    seen_faces: set[tuple[int, int, int]] = set()

    def index(point: np.ndarray) -> int:
        # Quantização em metros. A tolerância governa a consolidação aproximada.
        key = tuple(np.rint(point / vertex_tolerance_m).astype(np.int64))
        if key not in vertex_map:
            vertex_map[key] = len(vertices)
            vertices.append(point.copy())
        return vertex_map[key]

    for entity in doc.modelspace():
        if entity.dxftype() != "3DFACE" or (layer is not None and entity.dxf.layer != layer):
            continue
        counters["source_faces"] += 1
        raw = _face_xyz(entity)
        if len(raw) not in (3, 4):
            counters["bad_face_vertices"] += 1
            continue
        idx = [index(point * factor) for point in raw]
        pieces = [(idx[0], idx[1], idx[2])]
        if len(idx) == 4:
            pieces.append((idx[0], idx[2], idx[3]))
            counters["quad_faces"] += 1
        for a, b, c in pieces:
            pa, pb, pc = vertices[a], vertices[b], vertices[c]
            projected = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if len({a, b, c}) < 3 or abs(float(projected)) <= 1e-10:
                counters["degenerate_triangles"] += 1
                continue
            if projected < 0:
                b, c = c, b
            key = tuple(sorted((a, b, c)))
            if key in seen_faces:
                counters["duplicate_triangles"] += 1
                continue
            seen_faces.add(key)
            faces.append((a, b, c))
            handles.append(str(entity.dxf.handle))
    if not faces:
        raise DXFImportError(
            "Nenhuma face 3DFACE válida encontrada. Verifique a camada ou use um DXF "
            "com a superfície triangulada. Importação de curvas de nível ainda não implementada."
        )
    vert = np.array(vertices, dtype=np.float64)
    face = np.array(faces, dtype=np.int32)
    # Remover vértices descartados por faces degeneradas/duplicadas.
    used, inverse = np.unique(face, return_inverse=True)
    vert = vert[used]
    face = inverse.reshape(-1, 3).astype(np.int32)
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    metadata = {
        "source_name": path.name,
        "source_sha256": sha256.hexdigest(),
        "format": "DXF/3DFACE",
        "source_layer": layer or "all_3DFACE_layers",
        "dxf_insunits": code,
        "dxf_declared_units": declared,
        "interpreted_source_units": actual,
        "unit_scale_to_m": factor,
        "units_internal": "m",
        "horizontal_crs": crs or None,
        "vertical_datum": "not_specified",
        "vertex_tolerance_m": vertex_tolerance_m,
        "import_stats": dict(counters),
        "warning": ("Metadados DXF diferem da unidade escolhida. Confirme com o levantamento."
                    if declared not in ("unknown", actual) else None),
    }
    result = TerrainMesh(vert, face, metadata=metadata, source_handles=handles)
    result.compute_attributes()
    return result
