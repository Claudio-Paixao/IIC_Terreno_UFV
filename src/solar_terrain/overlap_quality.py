"""Auditoria e resolução explícita de conflitos entre faces da TIN em XY.

Uma TIN 2,5D deve fornecer apenas um z para cada (x,y). Faces cuja
interseção tem área positiva não podem coexistir. Este módulo NUNCA altera
a TIN original: produz uma variante filtrada com proveniência e salvaguardas.

safe: remove apenas ilhas praticamente isoladas diante de uma região
      topologicamente mais sustentada. Se houver ambiguidade, interrompe.
heuristic: cobre os conflitos com uma escolha determinística orientada a
           conectividade, mas NÃO garante que a superfície escolhida seja
           a topografia fisicamente correta. Requer ativação explícita.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from collections import Counter
import math

import numpy as np
import shapely
from shapely import STRtree

from .mesh import TerrainMesh


class OverlapResolutionError(ValueError):
    """Não foi possível produzir uma superfície XY unívoca sob as salvaguardas."""


@dataclass(frozen=True)
class Conflict:
    a: int
    b: int
    area_m2: float
    dz_m: float


def _polygons(mesh: TerrainMesh):
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    triangles = vertices[np.asarray(mesh.faces, dtype=np.int32)]
    if not np.all(np.isfinite(triangles)):
        raise OverlapResolutionError("TIN contém coordenadas não finitas")
    origin = vertices[:, :2].min(axis=0)
    poly = shapely.polygons(triangles[:, :, :2] - origin)
    good = np.asarray(shapely.is_valid(poly))
    if not np.all(good):
        raise OverlapResolutionError(
            f"TIN possui {np.count_nonzero(~good)} polígonos XY inválidos")
    return triangles, poly, origin


def _z(tri: np.ndarray, local_xy: np.ndarray) -> float:
    p, q, r = tri
    u, v = q[:2] - p[:2], r[:2] - p[:2]
    d = local_xy - p[:2]
    det = u[0]*v[1] - u[1]*v[0]
    if abs(det) <= 1e-12:
        raise OverlapResolutionError("TIN contém triângulos degenerados em XY")
    alpha = (d[0]*v[1] - d[1]*v[0])/det
    beta = (u[0]*d[1] - u[1]*d[0])/det
    return float(p[2] + alpha*(q[2]-p[2]) + beta*(r[2]-p[2]))


def find_overlap_conflicts(mesh: TerrainMesh, *, batch_size: int = 1024
                           ) -> list[Conflict]:
    """Retorna cada par com interseção XY de área positiva, sem duplicações."""
    if batch_size < 1:
        raise ValueError("batch_size deve ser positivo")
    triangles, poly, origin = _polygons(mesh)
    areas = np.asarray(shapely.area(poly))
    tree = STRtree(poly)
    results: list[Conflict] = []
    for start in range(0, mesh.n_faces, batch_size):
        a, b = tree.query(poly[start:start+batch_size], predicate="intersects")
        a = a + start
        use = a < b
        a, b = a[use], b[use]
        if not len(a):
            continue
        geometries = shapely.intersection(poly[a], poly[b])
        overlap = np.asarray(shapely.area(geometries))
        # Idêntica tolerância geométrica usada pela E01A.
        threshold = np.maximum(1e-12, np.minimum(areas[a], areas[b])*1e-9)
        for j in np.flatnonzero(overlap > threshold):
            i0, i1 = int(a[j]), int(b[j])
            xy = np.asarray(shapely.get_coordinates(
                shapely.point_on_surface(geometries[j]))[0]) + origin
            results.append(Conflict(i0, i1, float(overlap[j]),
                                    abs(_z(triangles[i0], xy)
                                        - _z(triangles[i1], xy))))
    return sorted(results, key=lambda p: (-p.area_m2, p.a, p.b))


def overlap_summary(mesh: TerrainMesh, conflicts: list[Conflict] | None = None
                    ) -> dict:
    """Resumo somente leitura, apropriado ao diálogo da GUI."""
    pairs = find_overlap_conflicts(mesh) if conflicts is None else conflicts
    affected = {f for p in pairs for f in (p.a, p.b)}
    handles = mesh.source_handles if len(mesh.source_handles)==mesh.n_faces else []
    return {
        "face_count": mesh.n_faces,
        "conflict_pairs": len(pairs),
        "affected_faces": len(affected),
        "max_overlap_area_m2": max((p.area_m2 for p in pairs),default=0.),
        "max_abs_z_difference_m": max((p.dz_m for p in pairs),default=0.),
        "example": ({
            "a": pairs[0].a, "b": pairs[0].b,
            "handle_a": handles[pairs[0].a] if handles else None,
            "handle_b": handles[pairs[0].b] if handles else None,
        } if pairs else None),
    }


def _neighbor_info(mesh: TerrainMesh):
    if not mesh.attributes or "neighbors" not in mesh.attributes:
        mesh.compute_attributes()
    neighbors = np.asarray(mesh.attributes["neighbors"])
    components = np.asarray(mesh.attributes["component_id"])
    count = np.bincount(components)
    comp_area = np.bincount(components,
                           weights=np.asarray(mesh.attributes["area_xy_m2"]),
                           minlength=len(count))
    return neighbors, components, count, comp_area


def resolve_overlaps_xy(mesh: TerrainMesh, *,
                        policy: str = "safe",
                        max_removed_fraction: float = .15,
                        max_domain_loss_fraction: float = .03) -> TerrainMesh:
    """Retira faces conflitantes mediante critérios de conectividade verificáveis.

    policy="safe": somente decisões claras de ilha versus superfície principal.
    policy="heuristic": faz seleção determinística por conectividade, sem
      pretensão de certificar a topografia verdadeira. Exige consentimento.

    Reprova a operação se exceder qualquer limite ou restar interseção XY.
    O domínio XY é medido pela UNIÃO geométrica, não soma de áreas duplicadas.
    """
    if policy not in ("safe", "heuristic"):
        raise ValueError("policy deve ser safe ou heuristic")
    for name, value in (("max_removed_fraction",max_removed_fraction),
                        ("max_domain_loss_fraction",max_domain_loss_fraction)):
        if not math.isfinite(value) or value < 0 or value >= 1:
            raise ValueError(f"{name} deve pertencer a [0,1)")
    if mesh.n_faces == 0:
        raise OverlapResolutionError("TIN sem triângulos")
    conflicts = find_overlap_conflicts(mesh)
    neighbors, component, sizes, comp_areas = _neighbor_info(mesh)
    active = np.ones(mesh.n_faces, dtype=bool)
    count = Counter()
    for p in conflicts:
        count[p.a] += 1
        count[p.b] += 1

    def support(idx: int):
        linked = neighbors[idx]
        linked = linked[linked >= 0]
        return int(active[linked].sum())

    removed: list[int] = []
    trace: list[dict] = []
    for conflict in conflicts:
        a,b = conflict.a,conflict.b
        if not (active[a] and active[b]):
            continue
        na,nb = support(a),support(b)
        ca,cb = int(sizes[component[a]]),int(sizes[component[b]])
        aa,ab = float(comp_areas[component[a]]),float(comp_areas[component[b]])
        if policy=="safe":
            # Não aceitar pontuação arbitrária entre faces com suporte
            # semelhante: o resultado deve permanecer sem solução automática.
            if na==0 and nb>=2 and cb>=8:
                loser=a
                why="isolated_face_vs_connected_mesh"
            elif nb==0 and na>=2 and ca>=8:
                loser=b
                why="isolated_face_vs_connected_mesh"
            elif component[a]!=component[b] and ca>=10*cb and na>=2:
                loser=b
                why="small_component_vs_dominant_component"
            elif component[a]!=component[b] and cb>=10*ca and nb>=2:
                loser=a
                why="small_component_vs_dominant_component"
            else:
                raise OverlapResolutionError(
                    f"Conflito XY ambíguo entre faces {a} e {b}, "
                    f"interseção {conflict.area_m2:.6g} m² e "
                    f"diferença de cota {conflict.dz_m:.4g} m. "
                    "O filtro conservador não decide sem evidências suficientes. "
                    "Revise a TIN ou selecione explicitamente a opção "
                    "'Heurístico experimental', com limites de perda.")
        else:
            # Prioridade à continuidade no componente principal, seguida
            # pelo suporte de arestas remanescente, área de cobertura e
            # número de conflitos que uma exclusão resolverá.
            utility_a = (aa,ca,na,-count[a],float(mesh.attributes["area_xy_m2"][a]),-a)
            utility_b = (ab,cb,nb,-count[b],float(mesh.attributes["area_xy_m2"][b]),-b)
            loser=a if utility_a < utility_b else b
            why="connectivity_heuristic"
        active[loser]=False
        removed.append(loser)
        trace.append({
            "removed_face":int(loser),
            "conflict_pair":[a,b],
            "conflict_area_m2":conflict.area_m2,
            "delta_z_m":conflict.dz_m,
            "criterion":why,
        })
        if len(removed)/mesh.n_faces > max_removed_fraction:
            raise OverlapResolutionError(
                f"Remoção proposta de {len(removed)} faces "
                f"({len(removed)/mesh.n_faces:.2%}) excede limite "
                f"{max_removed_fraction:.2%}. Nenhuma alteração exportada.")

    if not active.any():
        raise OverlapResolutionError("Filtro removeria toda a malha")
    faces = np.asarray(mesh.faces)[active]
    used, inverse = np.unique(faces, return_inverse=True)
    metadata=deepcopy(mesh.metadata)
    metadata.pop("validation",None)
    _, source_polys, _ = _polygons(mesh)
    source_area=float(shapely.area(shapely.union_all(source_polys)))
    retained_polys=source_polys[active]
    final_area=float(shapely.area(shapely.union_all(retained_polys)))
    loss=max(0.,source_area-final_area)
    loss_fraction=loss/source_area if source_area else 0.
    if loss_fraction > max_domain_loss_fraction+1e-12:
        raise OverlapResolutionError(
            f"Perda geométrica proposta de {loss:.3f} m² "
            f"({loss_fraction:.2%}) excede limite "
            f"{max_domain_loss_fraction:.2%}. "
            "Nenhuma alteração exportada.")
    handles=([mesh.source_handles[i] for i in np.flatnonzero(active)]
             if len(mesh.source_handles)==mesh.n_faces else [])
    metadata.setdefault("processing_history",[]).append({
        "operation":"resolve_overlaps_xy",
        "policy":policy,
        "max_removed_fraction":max_removed_fraction,
        "max_domain_loss_fraction":max_domain_loss_fraction,
        "source_faces":int(mesh.n_faces),
        "conflict_pairs_before":len(conflicts),
        "removed_faces":len(removed),
        "removed_indices":[int(i) for i in removed],
        "removed_source_handles":([
            mesh.source_handles[i] for i in removed]
            if len(mesh.source_handles)==mesh.n_faces else []),
        "reason_trace":trace,
        "source_domain_area_xy_m2":source_area,
        "retained_domain_area_xy_m2":final_area,
        "lost_domain_area_xy_m2":loss,
        "lost_domain_fraction":loss_fraction,
        "max_z_conflict_m":max((p.dz_m for p in conflicts),default=0.),
    })
    filtered=TerrainMesh(np.asarray(mesh.vertices)[used].copy(),
                         inverse.reshape(-1,3).astype(np.int32),
                         metadata=metadata,source_handles=handles)
    filtered.compute_attributes()
    if filtered.metadata["validation"]["non_manifold_edges"]:
        raise OverlapResolutionError("Filtro produziria arestas não-manifold; operação recusada")
    remaining=find_overlap_conflicts(filtered)
    if remaining:
        raise OverlapResolutionError(
            f"Restam {len(remaining)} pares de faces sobrepostas; "
            "nenhuma TIN modificada foi exportada")
    return filtered
