"""Localizador alternativo para faces de TIN válidas em XY.

O TriFinder do Matplotlib pode rejeitar algumas topologias importadas de CAD
mesmo quando os triângulos são disjuntos em área (por exemplo, costuras
exportadas com índices de vértices diferentes). Esse localizador usa STRtree
e valida explicitamente interseções com área positiva ANTES de consultar z.

Nunca resolve uma sobreposição escolhendo arbitrariamente a face superior.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely import STRtree


class InvalidXYSurface(ValueError):
    """A projeção XY não representa uma superfície TIN unívoca."""


class SpatialTinFinder:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray,
                 origin: np.ndarray, *, batch_size: int = 2048):
        local_xy = np.asarray(vertices, dtype=float)[:, :2] - origin
        triangles = local_xy[np.asarray(faces, dtype=np.int32)]
        self.polygons = shapely.polygons(triangles)
        self.tree = STRtree(self.polygons)
        self.n_faces = len(faces)

        valid = np.asarray(shapely.is_valid(self.polygons))
        if not np.all(valid):
            raise InvalidXYSurface(
                f"{int(np.count_nonzero(~valid))} faces têm polígonos XY inválidos")

        # Teste em blocos: triângulos que apenas compartilham aresta/vértice
        # podem se tocar; somente interseção de área positiva é incompatível.
        face_area = np.asarray(shapely.area(self.polygons))
        for start in range(0, self.n_faces, batch_size):
            src, dst = self.tree.query(
                self.polygons[start:start + batch_size], predicate="intersects")
            src = src + start
            forward = src < dst
            if not np.any(forward):
                continue
            left, right = src[forward], dst[forward]
            overlapping_area = np.asarray(shapely.area(
                shapely.intersection(self.polygons[left], self.polygons[right])))
            # Tol. numérica relativa à menor face, com piso em metros quadrados.
            tolerance = np.maximum(1e-12,
                                   np.minimum(face_area[left], face_area[right])*1e-9)
            bad = overlapping_area > tolerance
            if np.any(bad):
                k = int(np.flatnonzero(bad)[0])
                raise InvalidXYSurface(
                    f"TIN com faces sobrepostas em XY: índices {int(left[k])} e "
                    f"{int(right[k])}; área de interseção={overlapping_area[k]:.6g} m². "
                    "Filtrar arestas longas não necessariamente remove sobreposições; "
                    "revise a malha de origem ou aplique um recorte apropriado.")

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float),
                                   np.asarray(y, dtype=float))
        shape = x.shape
        result = np.full(x.size, -1, dtype=np.int32)
        if x.size:
            pts = shapely.points(x.ravel(), y.ravel())
            pair = self.tree.query(pts, predicate="intersects")
            if pair.shape[1]:
                # Pontos em arestas podem pertencer a mais de um triângulo,
                # mas as células que tocam bordas são mascaradas a jusante.
                result[pair[0]] = pair[1]
        result = result.reshape(shape)
        return int(result) if not shape else result
