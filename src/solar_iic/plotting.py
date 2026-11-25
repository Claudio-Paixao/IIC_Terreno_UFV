"""Visualização da reconstrução E01A sem alterar a TIN original."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # CLI e worker da GUI não devem iniciar backend Tk.
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize

from .resolution import RegularSurface


def plot_comparison(mesh, surface: RegularSurface, output: str | Path,
                    max_draw_faces: int = 100_000) -> Path:
    """Salva comparação 2D (cotas relativas) entre TIN e grade mascarada."""
    if max_draw_faces < 1:
        raise ValueError("max_draw_faces deve ser positivo")
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    origin = np.array([surface.x_origin_m, surface.y_origin_m, float(vertices[:, 2].min())])
    zmin, zmax = float(vertices[:, 2].min()), float(vertices[:, 2].max())
    if zmax == zmin:
        zmax = zmin+1
    norm = Normalize(zmin, zmax)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), constrained_layout=True,
                             sharex=True, sharey=True)
    ids = np.arange(0, len(faces), max(1, int(np.ceil(len(faces)/max_draw_faces))))
    points = vertices[faces[ids]]
    mesh_poly = PolyCollection(points[:, :, :2]-origin[:2],
                               array=points[:, :, 2].mean(axis=1),
                               cmap="viridis", norm=norm, linewidths=0)
    axes[0].add_collection(mesh_poly)
    axes[0].set_title(f"TIN de referência ({len(faces)} faces)")
    elev = np.ma.masked_invalid(surface.cell_center_elevations())
    axes[1].imshow(elev, origin="lower", cmap="viridis", norm=norm,
                   interpolation="none",
                   extent=(0, surface.nx*surface.h_m,
                           0, surface.ny*surface.h_m))
    axes[1].set_title(f"Grade bilinear h={surface.h_m:.4g} m\n"
                      f"{int(surface.valid_cells.sum())}/{surface.nx*surface.ny} células completas")
    for ax in axes:
        ax.set_xlim(0, float(vertices[:, 0].max()-origin[0]))
        ax.set_ylim(0, float(vertices[:, 1].max()-origin[1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Leste relativo (m)")
        ax.set_ylabel("Norte relativo (m)")
    color = fig.colorbar(mesh_poly, ax=axes, shrink=0.79, pad=.02)
    color.set_label("Elevação (m)")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, facecolor="white")
    plt.close(fig)
    return target