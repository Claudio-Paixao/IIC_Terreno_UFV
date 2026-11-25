"""Métrica e topologia de superfícies TIN (coordenadas internas em metros)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict, deque
import json

import numpy as np


@dataclass
class TerrainMesh:
    vertices: np.ndarray
    faces: np.ndarray
    attributes: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    source_handles: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices deve possuir formato (N, 3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces deve possuir formato (M, 3)")
        if len(self.faces) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("As faces contêm referências inválidas a vértices")

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    def compute_attributes(self) -> None:
        if not self.n_faces:
            raise ValueError("O terreno não contém triângulos")
        p = self.vertices[self.faces]
        # Centro local para evitar cancelamento numérico em coordenadas UTM grandes.
        u = p[:, 1, :] - p[:, 0, :]
        v = p[:, 2, :] - p[:, 0, :]
        n = np.cross(u, v)
        cross_xy = n[:, 2]
        areas_xy = np.abs(cross_xy) * 0.5
        areas_3d = np.linalg.norm(n, axis=1) * 0.5
        if np.any(areas_xy <= 1e-10):
            raise ValueError("Há faces com projeção horizontal degenerada")
        # O importador já ordena as faces CCW; orientação não é pressuposta aqui.
        a = -n[:, 0] / cross_xy
        b = -n[:, 1] / cross_xy
        slope = np.hypot(a, b)
        # Eixo X = leste, eixo Y = norte. Azimute CW do norte, rumo de DESCIDA.
        aspect = (np.rad2deg(np.arctan2(-a, -b)) + 360) % 360
        aspect[slope < 1e-12] = np.nan  # Sem orientação física em superfícies planas.
        normals = n / np.linalg.norm(n, axis=1)[:, None]
        normals *= np.sign(normals[:, 2])[:, None]
        neighbors, component, nonmanifold, boundary = topology(self.faces)
        self.attributes = {
            "area_xy_m2": areas_xy,
            "area_3d_m2": areas_3d,
            "centroid_xyz_m": p.mean(axis=1),
            "z_min_m": p[:, :, 2].min(axis=1),
            "z_max_m": p[:, :, 2].max(axis=1),
            "normal_xyz": normals,
            "slope_percent": slope * 100,
            "slope_deg": np.rad2deg(np.arctan(slope)),
            "aspect_deg": aspect,
            "neighbors": neighbors,
            "component_id": component,
        }
        self.metadata.setdefault("validation", {}).update({
            "connected_components": int(component.max()) + 1,
            "boundary_edges": boundary,
            "non_manifold_edges": nonmanifold,
            "area_xy_total_m2": float(areas_xy.sum()),
            "elevation_min_m": float(self.vertices[:, 2].min()),
            "elevation_max_m": float(self.vertices[:, 2].max()),
        })

    def save(self, folder: str | Path, *, stem: str | None = None) -> None:
        """Exporta o par NPZ/JSON. Sem stem preserva os nomes legados."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        npz_name = f"{stem}.npz" if stem is not None else "mesh.npz"
        json_name = f"{stem}.json" if stem is not None else "metadata.json"
        if not self.attributes:
            self.compute_attributes()
        arrays = {"vertices": self.vertices, "faces": self.faces,
                  "source_handles": np.asarray(self.source_handles, dtype="U32")}
        arrays.update(self.attributes)
        np.savez_compressed(folder / npz_name, **arrays)
        (folder / json_name).write_text(
            json.dumps({"schema_version": "1.0", **self.metadata},
                       indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path, *, stem: str | None = None) -> "TerrainMesh":
        """Lê par NPZ/JSON padronizado ou os arquivos legados."""
        folder = Path(folder)
        npz_name = f"{stem}.npz" if stem is not None else "mesh.npz"
        json_name = f"{stem}.json" if stem is not None else "metadata.json"
        with np.load(folder / npz_name, allow_pickle=False) as data:
            attrs = {k: data[k] for k in data.files
                     if k not in {"vertices", "faces", "source_handles"}}
            handles = data["source_handles"].tolist() if "source_handles" in data else []
            mesh = cls(data["vertices"], data["faces"], attrs,
                       json.loads((folder / json_name).read_text(encoding="utf-8")),
                       handles)
        return mesh


def topology(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Adjacência por aresta: -1 indica fronteira ou ligação não-manifold."""
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(faces):
        for k, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            edges[tuple(sorted((int(u), int(v))))].append((i, k))
    neighbors = np.full((len(faces), 3), -1, dtype=np.int32)
    nonmanifold = 0
    boundary = 0
    for shared in edges.values():
        if len(shared) == 2:
            (f0, k0), (f1, k1) = shared
            neighbors[f0, k0] = f1
            neighbors[f1, k1] = f0
        elif len(shared) == 1:
            boundary += 1
        else:
            nonmanifold += 1
    components = np.full(len(faces), -1, dtype=np.int32)
    cid = 0
    for start in range(len(faces)):
        if components[start] != -1:
            continue
        components[start] = cid
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for nxt in neighbors[current]:
                if nxt >= 0 and components[nxt] == -1:
                    components[nxt] = cid
                    queue.append(int(nxt))
        cid += 1
    return neighbors, components, nonmanifold, boundary
