"""Visualização interativa com Matplotlib: sem dependência de AutoCAD ou Revit."""
from __future__ import annotations

from matplotlib import colormaps, colors
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .mesh import TerrainMesh
from .clip import ClipBoundary

LAYERS = {
    "Elevação (m)": ("z", "terrain"),
    "Declividade (%)": ("slope_percent", "magma"),
    "Declividade (graus)": ("slope_deg", "magma"),
    "Orientação (graus)": ("aspect_deg", "twilight"),
    "Área do triângulo (m²)": ("area_xy_m2", "viridis"),
}


def plot_terrain(mesh: TerrainMesh, fig, *, mode: str = "Elevação (m)",
                 three_d: bool = True, show_edges: bool = False,
                 exaggeration: float = 1.0, selected_faces: np.ndarray | None = None,
                 flagged_faces: np.ndarray | None = None,
                 max_draw_faces: int = 50000,
                 boundary: ClipBoundary | None = None):
    """Plota a superfície. A subamostragem afeta só o desenho, não os cálculos."""
    fig.clear()
    ax = fig.add_subplot(111, projection="3d" if three_d else None)
    if not mesh.attributes:
        mesh.compute_attributes()
    idx = np.arange(mesh.n_faces)
    if len(idx) > max_draw_faces:
        idx = idx[::int(np.ceil(len(idx) / max_draw_faces))]
    points = mesh.vertices[mesh.faces[idx]]
    origin = mesh.vertices.min(axis=0)
    local = points - origin
    key, cmap_name = LAYERS[mode]
    values = mesh.attributes[key][idx] if key != "z" else points[:, :, 2].mean(axis=1)
    finite = values[np.isfinite(values)]
    lower = float(finite.min()) if len(finite) else 0
    upper = float(finite.max()) if len(finite) else 1
    if lower == upper:
        upper = lower + 1
    norm = colors.Normalize(vmin=lower, vmax=upper)
    cmap = colormaps[cmap_name]
    face_colors = cmap(norm(np.nan_to_num(values, nan=lower)))
    if selected_faces is not None:
        selected = np.asarray(selected_faces, dtype=bool)
        if selected.shape != (mesh.n_faces,):
            raise ValueError("selected_faces deve conter um valor por face")
        face_colors[selected[idx]] = colors.to_rgba("limegreen", alpha=0.96)
    if flagged_faces is not None:
        flagged = np.asarray(flagged_faces, dtype=bool)
        if flagged.shape != (mesh.n_faces,):
            raise ValueError("flagged_faces deve conter um valor por face")
        face_colors[flagged[idx]] = colors.to_rgba("#ef7d00", alpha=0.96)
    if three_d:
        poly = Poly3DCollection(local, facecolors=face_colors,
                                linewidths=0.25 if show_edges else 0,
                                edgecolors="#333333" if show_edges else "none")
        ax.add_collection3d(poly)
        span = np.ptp(local.reshape(-1, 3), axis=0)
        mins = local.reshape(-1, 3).min(axis=0)
        maxs = local.reshape(-1, 3).max(axis=0)
        for j, lim in enumerate(((mins[0], maxs[0]), (mins[1], maxs[1]), (mins[2], maxs[2]))):
            getattr(ax, ["set_xlim", "set_ylim", "set_zlim"][j])(*lim)
        ax.set_box_aspect((max(span[0], 1), max(span[1], 1),
                           max(span[2] * exaggeration, 1)))
        ax.view_init(elev=34, azim=-65)
        ax.set_zlabel(f"Cota relativa a {origin[2]:.2f} m")
    else:
        poly = PolyCollection(local[:, :, :2], facecolors=face_colors,
                              linewidths=0.35 if show_edges else 0,
                              edgecolors="#333333" if show_edges else "none")
        ax.add_collection(poly)
        flat = local[:, :, :2].reshape(-1, 2)
        ax.set_xlim(float(flat[:, 0].min()), float(flat[:, 0].max()))
        ax.set_ylim(float(flat[:, 1].min()), float(flat[:, 1].max()))
        ax.set_aspect("equal", adjustable="box")
    # Limites são exibidos em planta ou projetados sobre z=0 relativo em 3D.
    # A linha em 3D não representa uma cota levantada da poligonal.
    if boundary is not None:
        for rings, color, label in (
            (boundary.exterior_rings, "#1261ad", "Perímetro"),
            (boundary.exclusion_rings, "#bd2727", "Exclusão"),
        ):
            for j, ring in enumerate(rings):
                coords = np.vstack((ring, ring[0])) - origin[:2]
                if three_d:
                    ax.plot(coords[:, 0], coords[:, 1],
                            np.zeros(len(coords)), color=color, linewidth=2.1,
                            label=label if j == 0 else None)
                else:
                    ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2.1,
                            label=label if j == 0 else None)
        ax.legend(loc="upper right")
    ax.set_xlabel(f"Leste relativo a {origin[0]:.2f} m")
    ax.set_ylabel(f"Norte relativo a {origin[1]:.2f} m")
    ax.set_title(f"{mode} | {len(idx):,} de {mesh.n_faces:,} faces".replace(",", "."))
    import matplotlib.cm as cm
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.68, pad=0.12 if three_d else 0.03, label=mode)
    fig.tight_layout()
    return ax
