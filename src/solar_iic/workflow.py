"""API sem interface gráfica para executar E01A, inclusive em outros módulos.

Uma chamada com todas as opções roda sem Tkinter. O módulo IIC pode importar
run_e01a diretamente sem iniciar janela ou depender de um processo externo.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import platform
import sys
import os
from typing import Callable

import numpy as np

from solar_terrain.dataset import load_dataset, read_manifest
from .plotting import plot_comparison
from .resolution import (ReconstructionError, ResolutionConfig, ResolutionResult,
                         TinReference, measure_candidate, reconstruct, select_resolution)
from .spatial import calculate_domain_coverage


@dataclass(frozen=True)
class RunRequest:
    manifest: Path | str
    out: Path | str
    config: ResolutionConfig
    mode: str = "auto"  # auto | fixed | budget
    fixed_h_m: float | None = None
    artifact: str | None = None

    def __post_init__(self):
        if self.mode not in ("auto", "fixed", "budget"):
            raise ValueError("Modo deve ser auto, fixed ou budget")
        if self.mode == "fixed" and (self.fixed_h_m is None or
                                     not np.isfinite(self.fixed_h_m) or self.fixed_h_m <= 0):
            raise ValueError("Modo fixed exige fixed_h_m positivo")


@dataclass
class RunOutput:
    report: dict
    report_path: Path
    csv_path: Path
    grid_path: Path | None
    figure_path: Path | None
    diagnostic_path: Path | None
    exit_code: int
    _started_perf: float | None = field(default=None, repr=False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fd:
        for chunk in iter(lambda: fd.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL,
                                       timeout=5).strip()
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None



def budget_resolution(extent_m, max_cells: int) -> float:
    """Menor h que produz ceil(Lx/h)*ceil(Ly/h) <= max_cells.

    Explora os pontos de quebra de floor(B/n), O(sqrt(B)), em vez de
    assumir uma aproximacao de area ou usar tolerancias altimetricas.
    """
    import math
    lx, ly = (float(v) for v in extent_m)
    if not all(math.isfinite(v) and v > 0 for v in (lx, ly)):
        raise ReconstructionError("Extensões XY devem ser finitas e positivas")
    if max_cells < 1:
        raise ReconstructionError("Orçamento de células deve ser positivo")
    root = math.isqrt(max_cells)
    best = float("inf")
    for k in range(1, root + 1):
        other = max_cells // k
        best = min(best, max(lx / k, ly / other),
                   max(lx / other, ly / k))
    # Proteção contra arredondamento flutuante em limites de ceil.
    while math.ceil(lx / best) * math.ceil(ly / best) > max_cells:
        best = math.nextafter(best, math.inf)
    return best


def _run_selection(mesh, cfg, mode, h, on_evaluation=None):
    if mode == "auto":
        return select_resolution(mesh, cfg, on_evaluation=on_evaluation)
    ref = TinReference(mesh)
    if mode == "budget":
        h = budget_resolution(ref.extent, cfg.max_cells)
    samples = ref.validation_samples(cfg)
    metric = measure_candidate(ref, cfg, samples, float(h))
    if on_evaluation is not None:
        on_evaluation(1, 1)
    grid = None
    if metric.rmse_m is not None:
        grid = reconstruct(ref, float(h), cfg.max_cells, cfg.batch_size)
    status = (f"{mode}_feasible" if metric.feasible
              else f"{mode}_not_feasible")
    result = ResolutionResult(cfg, [metric], metric, status, None,
                              len(samples.z_m))
    return result, grid


def _csv_result(candidates, destination):
    columns = ("h_m", "nx", "ny", "total_cells", "valid_cells", "covered_samples",
               "total_samples", "coverage", "component_coverage", "rmse_m",
               "p99_abs_error_m", "max_abs_error_m", "feasible", "reason",
               "elapsed_s", "peak_tracemalloc_bytes", "estimated_grid_bytes")
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for candidate in candidates:
            data = asdict(candidate)
            data["component_coverage"] = json.dumps(data["component_coverage"], ensure_ascii=False)
            writer.writerow({k: data[k] for k in columns})


def run_e01a(request: RunRequest, *, progress: Callable[[str], None] | None = None,
             render_plots: bool = True,
             progress_update: Callable[[int, str], None] | None = None) -> RunOutput:
    """Carrega conjunto TIN, avalia h, exporta métricas e visualizações.

    Exceções são propagadas ao chamador; nenhuma janela é criada nesta função.
    Dados de origem e manifesto são estritamente somente leitura.
    """
    started_perf=time.perf_counter()
    started_utc=datetime.now(timezone.utc).isoformat()
    checkpoints={}
    def mark(name):
        checkpoints[name]=round(time.perf_counter()-started_perf,6)
    def notify(msg: str):
        if progress is not None:
            progress(msg)
    def update(pct: int, msg: str):
        if progress_update is not None:
            progress_update(max(0,min(100,int(pct))),msg)

    update(0,"Iniciando E01A: verificando manifesto...")
    manifest = Path(request.manifest)
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifesto TIN não encontrado: {manifest}")
    info = read_manifest(manifest)
    notify("Carregando TIN e verificando hashes do manifesto...")
    mesh = load_dataset(manifest, artifact=request.artifact)
    mark("load_tin")
    update(12,"TIN carregada: iniciando análise de resolução")
    notify("Avaliando resolução e tolerâncias da TIN...")
    def evaluation_done(done,maximum):
        pct=12+int(55*done/max(1,maximum))
        update(pct,f"Avaliação de resoluções: {done}/{maximum} candidatos (limite superior)")
    result, grid = _run_selection(mesh, request.config, request.mode,
                                  request.fixed_h_m, on_evaluation=evaluation_done)
    mark("resolution")
    update(70,"Busca de resolução concluída")
    out = Path(request.out)
    out.mkdir(parents=True, exist_ok=True)
    spatial = None
    grid_path = figure_path = diagnostic_path = None
    if grid is not None:
        notify("Calculando áreas das células parciais por interseção com a TIN...")
        update(72,"Calculando cobertura geométrica das células")
        spatial = calculate_domain_coverage(mesh, grid)
        mark("spatial")
        grid_path = out / "e01a_regular_surface.npz"
        np.savez_compressed(grid_path,
                            x_origin_m=grid.x_origin_m, y_origin_m=grid.y_origin_m,
                            h_m=grid.h_m, z_nodes_m=grid.z_nodes_m,
                            component_nodes=grid.component_nodes,
                            valid_cells=grid.valid_cells,
                            active_area_m2=spatial.active_area_m2,
                            cell_class=spatial.cell_class)
        update(82,"Grade regular e área de suporte exportadas")
        if render_plots:
            notify("Gerando gráficos comparativos e mapa de erros...")
            update(85,"Gerando visualizações da grade")
            figure_path = plot_comparison(mesh, grid, out / "e01a_comparison.png")
            from .diagnostics import plot_diagnostics
            ref = TinReference(mesh)
            samples = ref.validation_samples(request.config)
            diagnostic_path = plot_diagnostics(grid, samples, spatial,
                                               out / "e01a_diagnostics.png")
            mark("plots")
    else:
        mark("spatial")
    update(93,"Salvando métricas e relatórios")
    report = result.to_dict()
    report.update({
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": info["dataset_id"],
        "artifact": request.artifact or info["selected_for_analysis"],
        "manifest_sha256": _sha256(manifest),
        "source_fingerprint": info.get("source_fingerprint"),
        "git_commit": _git_sha(),
        "units_internal": info.get("units_internal"),
        "horizontal_crs": info.get("horizontal_crs"),
        "mode": request.mode,
        "fixed_h_m": request.fixed_h_m,
        "selection_policy": ("finest_h_within_cell_budget" if request.mode == "budget" else
                             "evaluate_exact_h" if request.mode == "fixed" else
                             "largest_observed_feasible_h"),
        "selected_h_is_feasible": bool(result.selected and result.selected.feasible),
        "coverage_target_is_bilinear": True,
        "domain_coverage": spatial.summary() if spatial else None,
        "execution": {
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter()-started_perf,6),
            "checkpoints_elapsed_s": checkpoints.copy(),
            "duration_scope": "E01A incluindo visualizacoes se render_plots=True; exclui publicacao do historico",
            "render_plots": bool(render_plots),
            "environment": {
                "python":sys.version.split()[0],
                "numpy":np.__version__,
                "os":platform.system(),
                "os_release":platform.release(),
                "cpu_logical":os.cpu_count(),
            },
        },
    })
    report_path = out / "e01a_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                      allow_nan=False), encoding="utf-8")
    csv_path = out / "e01a_candidates.csv"
    _csv_result(result.candidates, csv_path)
    mark("report_csv")
    report["execution"]["elapsed_s"]=round(time.perf_counter()-started_perf,6)
    report["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
    report["execution"]["checkpoints_elapsed_s"]=checkpoints.copy()
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                      allow_nan=False), encoding="utf-8")
    notify("Processamento numérico finalizado.")
    update(97 if render_plots else 93,"E01A numérica concluída; finalizando resultados")
    accepted = result.selected is not None and result.selected.feasible and (
        result.search_status not in ("budget_limited", "target_unmet", "target_unmet_no_grid"))
    output = RunOutput(report, report_path, csv_path, grid_path, figure_path,
                       diagnostic_path, 0 if accepted else 2, started_perf)
    if render_plots and accepted and grid_path is not None:
        from .history import save_last_valid
        save_last_valid(request, output)
    if render_plots:
        update(100,"E01A concluída")
    return output


def render_output_figures(request: RunRequest, output: RunOutput,
                          progress_update: Callable[[int, str], None] | None = None) -> RunOutput:
    """Renderiza PNGs na thread chamadora (na GUI, sempre a thread principal).

    A carga numerica e a exportacao NPZ/JSON ja terminaram; o plot usa somente
    os artefatos produzidos e rele a TIN sem modificar o manifesto.
    """
    if output.grid_path is None:
        return output
    if progress_update is not None:
        progress_update(94,"Preparando figuras da E01A")
    plot_start=time.perf_counter()
    from types import SimpleNamespace
    from .resolution import RegularSurface
    from .diagnostics import plot_diagnostics
    mesh = load_dataset(Path(request.manifest), artifact=request.artifact)
    with np.load(output.grid_path, allow_pickle=False) as item:
        grid = RegularSurface(float(item["x_origin_m"]), float(item["y_origin_m"]),
                              float(item["h_m"]), item["z_nodes_m"].copy(),
                              item["component_nodes"].copy(), item["valid_cells"].copy())
        spatial = SimpleNamespace(cell_class=item["cell_class"].copy())
    out = Path(request.out)
    output.figure_path = plot_comparison(mesh, grid, out / "e01a_comparison.png")
    if progress_update is not None:
        progress_update(96,"Preparando mapa de cobertura e erro")
    ref = TinReference(mesh)
    samples = ref.validation_samples(request.config)
    output.diagnostic_path = plot_diagnostics(grid, samples, spatial,
                                               out / "e01a_diagnostics.png")
    execution=output.report.setdefault("execution",{})
    execution["render_figures_s"]=round(time.perf_counter()-plot_start,6)
    if output._started_perf is not None:
        execution["elapsed_s"]=round(time.perf_counter()-output._started_perf,6)
    execution["finished_utc"]=datetime.now(timezone.utc).isoformat()
    execution["duration_scope"]="E01A numérica e visualizações; exclui publicação do histórico"
    output.report_path.write_text(
        json.dumps(output.report,indent=2,ensure_ascii=False,allow_nan=False),
        encoding="utf-8")
    if progress_update is not None:
        progress_update(99,"Figuras e relatório atualizados")
    if output.exit_code == 0:
        from .history import save_last_valid
        save_last_valid(request, output)
    if progress_update is not None:
        progress_update(100,"E01A concluída")
    return output
