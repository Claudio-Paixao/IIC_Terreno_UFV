"""Cobertura geométrica por células (incluindo células parciais).

A superfície de referência permanece a TIN. A grade apenas particiona XY;
nenhuma cota é extrapolada para a parte externa ao levantamento.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import shapely


@dataclass
class SpatialCoverage:
    active_area_m2: np.ndarray
    cell_class: np.ndarray  # 0 exterior, 1 interior geométrico, 2 parcial
    domain_area_m2: float
    represented_area_m2: float
    domain_coverage: float
    full_cells: int
    partial_cells: int
    outside_cells: int
    partial_area_m2: float

    def summary(self) -> dict:
        return {"domain_area_m2": self.domain_area_m2,
                "represented_area_m2": self.represented_area_m2,
                "domain_coverage": self.domain_coverage,
                "full_cells": self.full_cells,
                "partial_cells": self.partial_cells,
                "outside_cells": self.outside_cells,
                "partial_area_m2": self.partial_area_m2,
                "area_method": "intersection_exact_xy_tin_union"}


def calculate_domain_coverage(mesh, grid, *, batch_size: int = 4000) -> SpatialCoverage:
    """Interseção exata XY de células com a união das faces da TIN.

    Todas as faces são consideradas como polígonos planimétricos. Domínio com
    lacunas ou múltiplas componentes é respeitado. Não substitui nem altera a TIN.
    Chamado apenas após a seleção de h, evitando dissolver faces em cada candidato.
    """
    from shapely import area, box, intersection, intersects, union_all, prepare

    if batch_size < 1:
        raise ValueError("batch_size deve ser positivo")
    vertices = np.asarray(mesh.vertices, float)
    faces = np.asarray(mesh.faces, np.int64)
    origin = np.array([grid.x_origin_m, grid.y_origin_m])
    local = vertices[:, :2] - origin
    # Shapely não tem operação específica para transformar N triângulos em
    # polígonos; a dissolução única é realizada somente na grade final.
    polygons = [shapely.Polygon(local[tri]) for tri in faces]
    if not polygons:
        raise ValueError("A TIN não contém faces")
    domain = union_all(polygons)
    if domain.is_empty or not domain.is_valid:
        raise ValueError("Domínio inválido: verifique sobreposições e limites da TIN")
    domain_area = float(area(domain))
    if domain_area <= 0:
        raise ValueError("A TIN não possui área horizontal positiva")
    prepare(domain)

    ny, nx = grid.ny, grid.nx
    full = np.asarray(grid.valid_cells, dtype=bool)
    active = np.zeros((ny, nx), np.float64)
    active[full] = grid.h_m ** 2
    # Os quadrados estritamente interiores não precisam de interseção.
    remaining = np.flatnonzero(~full.ravel())
    flat_area = active.ravel()
    h = grid.h_m
    for start in range(0, remaining.size, batch_size):
        ids = remaining[start:start + batch_size]
        rows, cols = np.divmod(ids, nx)
        x0 = cols.astype(float) * h
        y0 = rows.astype(float) * h
        squares = box(x0, y0, x0 + h, y0 + h)
        inside = intersects(domain, squares)
        if np.any(inside):
            inter = intersection(domain, squares[inside])
            flat_area[ids[inside]] = area(inter)
    # Arredondamentos na interseção não devem produzir frações >1.
    active = np.maximum(0., np.minimum(active, h*h))
    tolerance = max(h*h*1e-9, 1e-12)
    cell_class = np.zeros((ny, nx), dtype=np.uint8)
    cell_class[active >= h*h-tolerance] = 1
    cell_class[(active > tolerance) & (active < h*h-tolerance)] = 2
    represented = float(active.sum())
    # A grade cobre todo o bbox. Diferenças minúsculas podem vir de arredondamento.
    coverage = min(1., max(0., represented/domain_area))
    return SpatialCoverage(active, cell_class, domain_area, represented, coverage,
                           int((cell_class == 1).sum()),
                           int((cell_class == 2).sum()),
                           int((cell_class == 0).sum()),
                           float(active[cell_class == 2].sum()))