"""Auditoria e filtragem opcional de triângulos com arestas horizontais longas.

A importação original nunca é alterada. Limiares são definidos pelo usuário;
o resultado filtrado mantém a proveniência e a malha permanece em metros.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np

from .mesh import TerrainMesh


def max_edge_xy_m(mesh: TerrainMesh) -> np.ndarray:
    """Maior distância horizontal entre vértices de cada face, em metros."""
    if not mesh.n_faces:
        return np.empty(0, dtype=np.float64)
    xy = mesh.vertices[mesh.faces, :2]
    return np.maximum.reduce((
        np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1),
        np.linalg.norm(xy[:, 2] - xy[:, 1], axis=1),
        np.linalg.norm(xy[:, 0] - xy[:, 2], axis=1),
    ))


def _threshold(threshold_m: float) -> float:
    try:
        limit = float(threshold_m)
    except (TypeError, ValueError) as exc:
        raise ValueError("Informe um limite numérico de aresta horizontal em metros") from exc
    if not (math.isfinite(limit) and limit > 0):
        raise ValueError("O limite de aresta deve ser positivo e finito")
    return limit


def long_edge_summary(mesh: TerrainMesh, threshold_m: float | None = None) -> dict:
    """Resumo sem alteração da geometria; limiar opcional para quantificar suspeitas."""
    values = max_edge_xy_m(mesh)
    if not len(values):
        raise ValueError("A malha não contém triângulos")
    result = {
        "faces": mesh.n_faces,
        "median_max_edge_xy_m": float(np.median(values)),
        "p95_max_edge_xy_m": float(np.quantile(values, 0.95)),
        "p99_max_edge_xy_m": float(np.quantile(values, 0.99)),
        "max_edge_xy_m": float(np.max(values)),
    }
    if threshold_m is not None:
        limit = _threshold(threshold_m)
        flagged = values > limit
        if not mesh.attributes:
            mesh.compute_attributes()
        result.update({
            "threshold_m": limit,
            "flagged_faces": int(flagged.sum()),
            "flagged_area_xy_m2": float(mesh.attributes["area_xy_m2"][flagged].sum()),
        })
    return result


def flag_long_edges(mesh: TerrainMesh, threshold_m: float) -> np.ndarray:
    """Máscara True para faces com alguma aresta horizontal acima do limite."""
    return max_edge_xy_m(mesh) > _threshold(threshold_m)


def filter_long_edges(mesh: TerrainMesh, threshold_m: float) -> TerrainMesh:
    """Cria nova TIN sem as faces sinalizadas; não modifica a TIN de origem.

    Não promete separar componentes: a conectividade restante é recalculada.
    """
    limit = _threshold(threshold_m)
    flagged = flag_long_edges(mesh, limit)
    keep = ~flagged
    if not np.any(keep):
        raise ValueError("O limite excluiria todos os triângulos da TIN")
    retained = mesh.faces[keep]
    used, inverse = np.unique(retained, return_inverse=True)
    metadata = deepcopy(mesh.metadata)
    metadata.pop("validation", None)
    meta = {
        "operation": "filter_long_edges_xy",
        "threshold_m": limit,
        "source_faces": int(mesh.n_faces),
        "removed_faces": int(flagged.sum()),
        "retained_faces": int(keep.sum()),
    }
    if not mesh.attributes:
        mesh.compute_attributes()
    meta["removed_area_xy_m2"] = float(mesh.attributes["area_xy_m2"][flagged].sum())
    metadata.setdefault("processing_history", []).append(meta)
    handles = ([mesh.source_handles[i] for i in np.flatnonzero(keep)]
               if len(mesh.source_handles) == mesh.n_faces else [])
    filtered = TerrainMesh(
        mesh.vertices[used].copy(), inverse.reshape(-1, 3).astype(np.int32),
        metadata=metadata, source_handles=handles,
    )
    filtered.compute_attributes()
    return filtered
