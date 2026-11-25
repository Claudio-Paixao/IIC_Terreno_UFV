"""Recorte planar exato de uma TIN 2,5D por limites DXF, com cotas interpoladas.

A malha e o DXF de origem nunca são modificados. Nenhum triângulo pode ser
retriangulado fora do plano do triângulo original.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math

import ezdxf
import numpy as np
from shapely import constrained_delaunay_triangles, coverage_is_valid
from shapely.geometry import GeometryCollection, Point, Polygon, MultiPolygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .dxf_importer import INSUNITS, UNIT_TO_METERS
from .mesh import TerrainMesh


class BoundaryError(ValueError):
    """Limite DXF ausente, ambíguo ou geometricamente inválido."""


@dataclass(frozen=True)
class ClipBoundary:
    geometry: Polygon | MultiPolygon
    metadata: dict = field(default_factory=dict)
    exterior_rings: tuple = ()
    exclusion_rings: tuple = ()


def inspect_boundary_dxf(path: str | Path) -> dict:
    """Lista as camadas e tipos de polilinhas candidatas ao recorte."""
    doc = ezdxf.readfile(path)
    layers = defaultdict(Counter)
    for ent in doc.modelspace():
        if ent.dxftype() in ("LWPOLYLINE", "POLYLINE"):
            layers[ent.dxf.layer][ent.dxftype()] += 1
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    return {"layers": {k: dict(v) for k, v in sorted(layers.items())},
            "insunits_code": code, "declared_units": INSUNITS.get(code, "unknown")}


def _ring(ent, factor: float) -> np.ndarray:
    typ = ent.dxftype()
    if typ == "LWPOLYLINE":
        if not ent.closed:
            raise BoundaryError(f"Polilinha aberta na camada '{ent.dxf.layer}', handle {ent.dxf.handle}")
        if any(abs(b) > 1e-12 for _, _, b in ent.get_points("xyb")):
            raise BoundaryError("Arcos (bulge) devem ser discretizados em segmentos antes do recorte")
        height = float(ent.dxf.get("elevation", 0))
        ocs = ent.ocs()
        points = [ocs.to_wcs((x, y, height)) for x, y in ent.get_points("xy")]
    elif typ == "POLYLINE":
        if not ent.is_closed:
            raise BoundaryError(f"Polilinha aberta na camada '{ent.dxf.layer}', handle {ent.dxf.handle}")
        if any(abs(float(v.dxf.get("bulge", 0))) > 1e-12 for v in ent.vertices):
            raise BoundaryError("Arcos (bulge) devem ser discretizados em segmentos antes do recorte")
        if ent.is_polygon_mesh or ent.is_poly_face_mesh:
            raise BoundaryError("POLYLINE do tipo malha não é um limite poligonal")
        points = [v.dxf.location for v in ent.vertices]
    else:
        raise BoundaryError(f"Entidade {typ} não é uma polilinha compatível")
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[0] < 3 or not np.all(np.isfinite(xyz)):
        raise BoundaryError("Polilinha com menos de três pontos ou coordenadas inválidas")
    xyz *= factor
    if np.linalg.norm(xyz[0, :2] - xyz[-1, :2]) <= 1e-9:
        xyz = xyz[:-1]
    if len(xyz) < 3 or len({tuple(p) for p in xyz[:, :2]}) < 3:
        raise BoundaryError("Polilinha com menos de três vértices XY distintos")
    polygon = Polygon(xyz[:, :2])
    if not polygon.is_valid or polygon.area <= 1e-10:
        raise BoundaryError(f"Polilinha inválida (autointerseção ou área nula) na camada '{ent.dxf.layer}'")
    return xyz[:, :2].copy()


def import_boundary_dxf(path: str | Path, *, exterior_layers: list[str] | tuple[str, ...],
                        exclusion_layers: list[str] | tuple[str, ...] = (),
                        units: str = "m", crs: str | None = None) -> ClipBoundary:
    """Importa perímetros e exclusões a partir de camadas explicitamente escolhidas."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    exterior_layers = tuple(x.strip() for x in exterior_layers if x.strip())
    exclusion_layers = tuple(x.strip() for x in exclusion_layers if x.strip())
    if not exterior_layers or set(exterior_layers) & set(exclusion_layers):
        raise BoundaryError("Selecione camadas externas e de exclusão distintas")
    doc = ezdxf.readfile(path)
    code = int(doc.header.get("$INSUNITS", 0) or 0)
    declared = INSUNITS.get(code, "unknown")
    interpreted = declared if units == "auto" else units
    if interpreted not in UNIT_TO_METERS:
        raise BoundaryError("Unidade desconhecida no DXF de limites; escolha uma unidade explícita")
    factor = UNIT_TO_METERS[interpreted]
    outer, holes = [], []
    handles = []
    selected_layers = set(exterior_layers) | set(exclusion_layers)
    for ent in doc.modelspace():
        layer = ent.dxf.layer
        if layer not in selected_layers or ent.dxftype() not in ("LWPOLYLINE", "POLYLINE"):
            continue
        ring = _ring(ent, factor)
        (outer if layer in exterior_layers else holes).append(ring)
        handles.append(str(ent.dxf.handle))
    if not outer:
        raise BoundaryError("Nenhuma polilinha externa fechada foi encontrada nas camadas selecionadas")
    exterior_polys = [Polygon(x) for x in outer]
    exterior = unary_union(exterior_polys)
    if sum(p.area for p in exterior_polys) - exterior.area > 1e-8:
        raise BoundaryError("Poligonais externas se sobrepõem; corrija o DXF")
    if not exterior.is_valid:
        raise BoundaryError("União das poligonais externas é inválida")
    hole_polys = [Polygon(x) for x in holes]
    for hole in hole_polys:
        if not exterior.contains(hole) or exterior.boundary.intersects(hole):
            raise BoundaryError("Exclusão fora do perímetro ou tangente à borda externa")
    geometry = exterior.difference(unary_union(hole_polys)) if hole_polys else exterior
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 1e-10:
        raise BoundaryError("O limite resultante está vazio ou é inválido")
    if geometry.geom_type not in ("Polygon", "MultiPolygon"):
        raise BoundaryError("Limites tangentes ou conectados em pontos geraram geometria ambígua")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ClipBoundary(geometry, {
        "source_name": path.name, "source_sha256": digest,
        "exterior_layers": list(exterior_layers), "exclusion_layers": list(exclusion_layers),
        "exterior_polygons": len(outer), "exclusion_polygons": len(holes),
        "dxf_insunits": code, "interpreted_source_units": interpreted,
        "unit_scale_to_m": factor, "units_internal": "m", "horizontal_crs": crs,
        "valid_area_xy_m2": float(geometry.area),
        "source_handles": handles,
    }, tuple(outer), tuple(holes))


def _parts(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for item in geom.geoms:
            yield from _parts(item)


def _key(point: np.ndarray, tol: float) -> tuple[int, int]:
    return (round(float(point[0]) / tol), round(float(point[1]) / tol))


def _conform_edges(vertices: list[np.ndarray], faces: list[tuple[int, int, int]],
                   handles: list[str], tol: float):
    """Divide arestas com pontos internos existentes para eliminar junções em T."""
    tree = STRtree([Point(float(v[0]), float(v[1])) for v in vertices])
    for _ in range(4):
        counts = Counter(tuple(sorted((a, b))) for a, b, c in faces
                         for a, b in ((a, b), (b, c), (c, a)))
        updated = []
        updated_handles = []
        changes = 0
        for face, handle in zip(faces, handles):
            a, b, c = face
            cut = False
            for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
                if counts[tuple(sorted((u, v)))] != 1:
                    continue
                xy0, xy1 = vertices[u][:2], vertices[v][:2]
                segment = xy1 - xy0
                length_sq = float(segment @ segment)
                if length_sq <= tol * tol:
                    continue
                hits = []
                query = box(float(min(xy0[0], xy1[0]) - tol),
                            float(min(xy0[1], xy1[1]) - tol),
                            float(max(xy0[0], xy1[0]) + tol),
                            float(max(xy0[1], xy1[1]) + tol))
                for j in tree.query(query):
                    j = int(j)
                    if j in (u, v, opposite):
                        continue
                    point = vertices[j]
                    t = float((point[:2] - xy0) @ segment / length_sq)
                    if not (tol / math.sqrt(length_sq) < t < 1 - tol / math.sqrt(length_sq)):
                        continue
                    distance = abs(float(np.linalg.det(np.stack((segment, point[:2] - xy0))))) / math.sqrt(length_sq)
                    if distance <= tol:
                        zexpected = vertices[u][2] + t * (vertices[v][2] - vertices[u][2])
                        if abs(float(point[2] - zexpected)) > max(tol * 10, 1e-6):
                            raise BoundaryError("Cotas incompatíveis na mesma aresta XY")
                        hits.append((t, j))
                if hits:
                    sequence = [u] + [j for _, j in sorted(hits)] + [v]
                    updated.extend((sequence[k], sequence[k + 1], opposite)
                                   for k in range(len(sequence) - 1))
                    updated_handles.extend([handle] * (len(sequence) - 1))
                    changes += 1
                    cut = True
                    break
            if not cut:
                updated.append(face)
                updated_handles.append(handle)
        faces, handles = updated, updated_handles
        if not changes:
            return faces, handles
    raise BoundaryError("Não foi possível eliminar junções em T após o recorte")


def clip_mesh(mesh: TerrainMesh, boundary: ClipBoundary, *, tolerance_m: float = 1e-7) -> TerrainMesh:
    """Interseção XY; cotas dadas pelo plano de cada face da TIN de entrada."""
    if not (math.isfinite(tolerance_m) and 0 < tolerance_m <= 1e-3):
        raise BoundaryError("Tolerância de junção deve ser positiva e até 1 mm")
    if not boundary.geometry.is_valid:
        raise BoundaryError("Poligonal de recorte inválida")
    source_crs = mesh.metadata.get("horizontal_crs")
    boundary_crs = boundary.metadata.get("horizontal_crs")
    if source_crs and boundary_crs and source_crs != boundary_crs:
        raise BoundaryError("CRS do terreno e das poligonais diferem; reprojete antes do recorte")
    if mesh.metadata.get("units_internal", "m") != "m":
        raise BoundaryError("A TIN precisa estar em metros")
    if not mesh.attributes:
        mesh.compute_attributes()
    if mesh.metadata.get("validation", {}).get("non_manifold_edges", 0):
        raise BoundaryError("A TIN de entrada possui arestas não-manifold")
    if not boundary.geometry.intersects(box(*mesh.vertices[:, :2].min(axis=0),
                                         *mesh.vertices[:, :2].max(axis=0))):
        raise BoundaryError("Poligonal não intercepta a extensão XY da topografia; verifique unidades/CRS")
    vertices: list[np.ndarray] = []
    keys: dict[tuple[int, int], list[int]] = defaultdict(list)
    faces: list[tuple[int, int, int]] = []
    handles: list[str] = []
    fragmented = 0
    clipped_area = 0.0
    for i, face in enumerate(mesh.faces):
        pts = mesh.vertices[face]
        tri = Polygon(pts[:, :2])
        if tri.area <= 1e-10:
            raise BoundaryError("Triângulo de entrada degenerado")
        if not boundary.geometry.intersects(tri):
            continue
        intersection = tri if boundary.geometry.covers(tri) else tri.intersection(boundary.geometry)
        if intersection.is_empty or intersection.area <= 1e-10:
            continue
        if not boundary.geometry.covers(tri):
            fragmented += 1
        u, v = pts[1] - pts[0], pts[2] - pts[0]
        determinant = u[0] * v[1] - u[1] * v[0]
        ax = (u[2] * v[1] - v[2] * u[1]) / determinant
        ay = (v[2] * u[0] - u[2] * v[0]) / determinant
        source_handle = (mesh.source_handles[i] if len(mesh.source_handles) == mesh.n_faces else "")
        face_area = 0.0
        for polygon in _parts(intersection):
            triangulation = (GeometryCollection([polygon]) if len(polygon.exterior.coords) == 4 and not polygon.interiors
                             else constrained_delaunay_triangles(polygon))
            for piece in _parts(triangulation):
                coords = np.asarray(piece.exterior.coords[:-1], dtype=np.float64)
                if len(coords) != 3:
                    raise BoundaryError("A triangulação restrita retornou um polígono não triangular")
                area = float(piece.area)
                if area <= 1e-10:
                    raise BoundaryError("Recorte gerou triângulo degenerado; revise a precisão dos limites")
                nodes = []
                for xy in coords:
                    xyz = np.array((xy[0], xy[1],
                                    pts[0, 2] + ax * (xy[0] - pts[0, 0]) + ay * (xy[1] - pts[0, 1])),
                                   dtype=np.float64)
                    k = _key(xyz, tolerance_m)
                    found = None
                    for dk in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                        for j in keys.get((k[0] + dk[0], k[1] + dk[1]), ()):
                            if np.linalg.norm(vertices[j][:2] - xyz[:2]) <= tolerance_m:
                                if abs(float(vertices[j][2] - xyz[2])) > max(10 * tolerance_m, 1e-6):
                                    raise BoundaryError("Superfície sobreposta com cotas conflitantes em XY")
                                found = j
                                break
                        if found is not None:
                            break
                    if found is None:
                        found = len(vertices)
                        vertices.append(xyz)
                        keys[k].append(found)
                    nodes.append(found)
                if len(set(nodes)) != 3:
                    raise BoundaryError("Dois vértices foram consolidados pela tolerância; reduza-a")
                if np.linalg.det(np.array([
                    vertices[nodes[1]][:2] - vertices[nodes[0]][:2],
                    vertices[nodes[2]][:2] - vertices[nodes[0]][:2],
                ])) < 0:
                    nodes[1], nodes[2] = nodes[2], nodes[1]
                faces.append(tuple(nodes))
                handles.append(source_handle)
                face_area += area
        if not math.isclose(face_area, intersection.area, rel_tol=1e-9, abs_tol=1e-7):
            raise BoundaryError("Falha na conservação de área durante a triangulação de um fragmento")
        clipped_area += face_area
    if not faces:
        raise BoundaryError("Nenhuma face da TIN foi preservada após o recorte")
    faces, handles = _conform_edges(vertices, faces, handles, tolerance_m)
    face_array = np.asarray(faces, dtype=np.int32)
    used, inverse = np.unique(face_array, return_inverse=True)
    new_mesh = TerrainMesh(np.asarray(vertices, dtype=np.float64)[used],
                           inverse.reshape(-1, 3), metadata=deepcopy(mesh.metadata),
                           source_handles=handles)
    new_mesh.metadata.pop("validation", None)
    new_mesh.metadata.setdefault("processing_history", []).append({
        "operation": "clip_polygon_xy", "boundary": deepcopy(boundary.metadata),
        "source_faces": mesh.n_faces, "clipped_source_faces": fragmented,
        "retained_faces": len(faces), "intersection_area_xy_m2": clipped_area,
        "tolerance_m": tolerance_m,
    })
    new_mesh.compute_attributes()
    if new_mesh.metadata["validation"]["non_manifold_edges"]:
        raise BoundaryError("O recorte resultou em arestas não-manifold")
    # Auditoria da cobertura: detecta sobreposições e arestas não conformes que
    # não são identificadas apenas por contagem de arestas e componentes.
    output_polygons = [Polygon(new_mesh.vertices[face, :2]) for face in new_mesh.faces]
    if not coverage_is_valid(output_polygons):
        raise BoundaryError("Triângulos resultantes se sobrepõem ou formam junções não conformes")
    if not math.isclose(new_mesh.metadata["validation"]["area_xy_total_m2"],
                        clipped_area, rel_tol=1e-9, abs_tol=1e-7):
        raise BoundaryError("A área da malha resultante diverge da interseção geométrica")
    return new_mesh
