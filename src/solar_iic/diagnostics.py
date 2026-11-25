"""Mapa de cobertura geométrica e distribuição espacial de erros (E01A)."""
from __future__ import annotations
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm


def plot_diagnostics(grid, samples, spatial, output: str | Path) -> Path:
    from matplotlib.colors import Normalize
    predicted, covered = grid.interpolate(samples.xy_m, samples.components)
    error = np.abs(predicted[covered] - samples.z_m[covered])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True,
                             sharex=True, sharey=True)
    cmap = ListedColormap(["#eceff2", "#2d9980", "#efa34b"])
    classification = spatial.cell_class
    axes[0].imshow(classification, origin="lower", interpolation="none", cmap=cmap,
                   norm=BoundaryNorm([-.5,.5,1.5,2.5], 3),
                   extent=(0,grid.nx*grid.h_m,0,grid.ny*grid.h_m))
    axes[0].set_title("Domínio XY | cinza: exterior | verde: integral | laranja: parcial")
    points = samples.xy_m - np.array([grid.x_origin_m, grid.y_origin_m])
    if np.any(~covered):
        axes[1].scatter(points[~covered,0], points[~covered,1],
                        s=1.3, c="#bababa", label="sem interpolação bilinear")
    if error.size:
        sc = axes[1].scatter(points[covered,0],points[covered,1],
                             c=error,s=3.5,cmap="inferno",norm=Normalize(0,max(float(error.max()),1e-8)))
        fig.colorbar(sc,ax=axes[1],shrink=.76,label="Erro altimétrico absoluto (m)")
    axes[1].set_title("Erro bilinear na amostra fixa (pontos não cobertos em cinza)")
    for ax in axes:
        ax.set_xlim(0,grid.nx*grid.h_m)
        ax.set_ylim(0,grid.ny*grid.h_m)
        ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("Leste relativo (m)")
        ax.set_ylabel("Norte relativo (m)")
    target=Path(output)
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=140,facecolor="white")
    plt.close(fig)
    return target