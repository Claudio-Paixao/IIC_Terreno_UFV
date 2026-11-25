"""E02: execucao auditavel, novas pastas imutaveis e base para a E03."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable
from uuid import uuid4

import numpy as np

from .features import MINIMAL_PREDICTORS
from .labels import (LabelConfig, LabelMaps, FAVORABLE, UNFAVORABLE, UNKNOWN,
                     FAIL_NAMES, MISSING_NAMES, generate_labels)
from .labels_sources import LabelSources, resolve_sources, sha256


@dataclass(frozen=True)
class LabelRequest:
    manifest: str | Path
    config: LabelConfig
    out: str | Path | None = None
    e01b_run: str | Path | None = None
    e01a_dir: str | Path | None = None
    e01a_report: str | Path | None = None
    e01a_grid: str | Path | None = None
    tin_validation_candidates: int = 0
    tin_validation_grid: int = 9
    tin_validation_seed: int = 2026


@dataclass(frozen=True)
class LabelRun:
    directory: Path
    report_path: Path
    labels_path: Path
    maps_path: Path
    e03_path: Path
    figure_path: Path | None


def _commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=3, check=True)
        value = completed.stdout.strip()
        return value if len(value) == 40 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _scenario_id(config: LabelConfig, feature_config: dict, grid_hash: str) -> str:
    payload = json.dumps({
        "labels": config.as_dict(),
        "table": feature_config,
        "grid_sha256": grid_hash,
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _csv_value(value):
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return int(value)
    try:
        scalar = float(value)
    except (ValueError, TypeError):
        return ""
    return scalar if np.isfinite(scalar) else ""


def _explain(mask: int, names: dict[int, str]) -> str:
    return ";".join(name for bit, name in names.items() if mask & bit)


def _write_labels(path: Path, upstream: dict[str, np.ndarray],
                  result: LabelMaps, dataset_id: str, scenario_id: str) -> None:
    a = result.arrays
    names = ("dataset_id", "scenario_id", "cell_id", "row", "col",
             "x_center_m", "y_center_m", "cell_class", "component_id",
             "status_code", "label_binary", "failure_mask", "missing_mask",
             "failure_reasons", "missing_reasons", "s4_valid_fraction",
             "s4_grade_length_abs_pct", "s4_grade_width_abs_pct",
             "s4_local_max_longitudinal_pct", "s4_local_max_transverse_pct",
             "s4_local_max_north_rise_pct", "s4_local_max_south_rise_pct",
             "s4_grade_north_signed_pct", "s4_ground_north_angle_deg",
             "s4_table_relative_north_angle_deg",
             "s4_plane_roughness_rmse_m", "s4_plane_max_abs_residual_m",
             "s4_panel_min_clearance_m", "s4_axis_height_required_no_contact_m",
             "s4_angle_diagnostic_mask")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        mask = np.flatnonzero(np.asarray(upstream["active_area_m2"]).ravel() > 0)
        upstream_flat = {k: np.asarray(v).ravel() for k, v in upstream.items()}
        label_flat = {k: np.asarray(v).ravel() for k, v in a.items()}
        for index in mask:
            state = int(label_flat["status_code"][index])
            fails = int(label_flat["failure_mask"][index])
            missing = int(label_flat["missing_mask"][index])
            writer.writerow((
                dataset_id, scenario_id,
                *(_csv_value(upstream_flat[k][index]) for k in
                  ("cell_id", "row", "col", "x_center_m", "y_center_m",
                   "cell_class", "component_id")),
                state, state if state >= 0 else "", fails, missing,
                _explain(fails, FAIL_NAMES), _explain(missing, MISSING_NAMES),
                _csv_value(upstream_flat["s4_valid_fraction"][index]),
                _csv_value(label_flat["s4_grade_length_abs_pct"][index]),
                _csv_value(label_flat["s4_grade_width_abs_pct"][index]),
                *(_csv_value(label_flat[k][index]) for k in
                  ("s4_local_max_longitudinal_pct",
                   "s4_local_max_transverse_pct",
                   "s4_local_max_north_rise_pct",
                   "s4_local_max_south_rise_pct",
                   "s4_grade_north_signed_pct",
                   "s4_ground_north_angle_deg",
                   "s4_table_relative_north_angle_deg")),
                _csv_value(upstream_flat["s4_plane_roughness_rmse_m"][index]),
                _csv_value(label_flat["s4_plane_max_abs_residual_m"][index]),
                _csv_value(label_flat["s4_panel_min_clearance_m"][index]),
                _csv_value(label_flat["s4_axis_height_required_no_contact_m"][index]),
                _csv_value(label_flat["s4_angle_diagnostic_mask"][index]),
            ))


def _write_e03(path: Path, upstream: dict[str, np.ndarray],
               result: LabelMaps, dataset_id: str, scenario_id: str) -> dict:
    """Nao imputa valores, nao divide treino/teste nem treina modelos."""
    direct = ("s4_grade_length_abs_pct", "s4_grade_width_abs_pct",
              "s4_grade_north_signed_pct", "s4_ground_north_angle_deg",
              "s4_table_relative_north_angle_deg",
              "s4_plane_roughness_rmse_m", "s4_plane_max_abs_residual_m",
              "s4_panel_min_clearance_m", "s4_axis_height_required_no_contact_m")
    diagnostic_only = ("s4_local_max_longitudinal_pct",
                       "s4_local_max_transverse_pct",
                       "s4_local_max_north_rise_pct",
                       "s4_local_max_south_rise_pct")
    indirect = tuple(MINIMAL_PREDICTORS)
    predictors = tuple(dict.fromkeys(indirect + direct + diagnostic_only))
    indirect_only = tuple(name for name in indirect if not name.startswith("s4_"))
    a = result.arrays
    idx = np.flatnonzero(np.asarray(a["status_code"]).ravel() >= 0)
    metadata = ("dataset_id", "scenario_id", "cell_id", "row", "col",
                "x_center_m", "y_center_m", "component_id")
    columns = metadata + predictors + ("label_binary",)
    upstream_flat = {k: np.asarray(v).ravel() for k, v in upstream.items()}
    label_flat = {k: np.asarray(v).ravel() for k, v in a.items()}
    for key in indirect:
        if key not in upstream_flat:
            raise ValueError(f"Preditor previsto no esquema E01B ausente: {key}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for k in idx:
            writer.writerow((
                dataset_id, scenario_id,
                *(_csv_value(upstream_flat[col][k]) for col in metadata[2:]),
                *(_csv_value((label_flat if col in label_flat else upstream_flat)[col][k])
                  for col in predictors),
                int(label_flat["label_binary"][k]),
            ))
    return {
        "schema": "e02_e03_dataset/1.0",
        "records_labeled": int(len(idx)),
        "direct_rule_metrics": list(direct),
        "diagnostic_only_metrics_not_used_in_labels": list(diagnostic_only),
        "e01b_minimal_predictors": list(indirect),
        "experiment_B_indirect_predictors": list(indirect_only),
        "all_exported_predictors": list(predictors),
        "metadata_not_predictors": list(metadata),
        "target": "label_binary",
        "target_values": {"0": "unfavorable", "1": "favorable"},
        "experiment_A": "Indicadores diretamente envolvidos nas regras; avalia reproducao das regras",
        "experiment_B": "Selecionar subconjuntos indiretos; nao incluir automaticamente indicadores de regra",
        "missing_predictor_policy": "preservar ausentes; decidir imputacao somente dentro de cada treino",
        "spatial_validation": "evitar divisao aleatoria de celulas e sobreposicao de janelas entre treino/teste",
        "labels_are_engineering_rules_not_independent_ground_truth": True,
    }


def _write_descriptive(path: Path, upstream: dict, result: LabelMaps) -> None:
    indicators = {
        "s4_grade_length_abs_pct": result.arrays["s4_grade_length_abs_pct"],
        "s4_grade_width_abs_pct": result.arrays["s4_grade_width_abs_pct"],
        "s4_local_max_longitudinal_pct": result.arrays["s4_local_max_longitudinal_pct"],
        "s4_local_max_transverse_pct": result.arrays["s4_local_max_transverse_pct"],
        "s4_local_max_north_rise_pct": result.arrays["s4_local_max_north_rise_pct"],
        "s4_local_max_south_rise_pct": result.arrays["s4_local_max_south_rise_pct"],
        "s4_grade_north_signed_pct": result.arrays["s4_grade_north_signed_pct"],
        "s4_table_relative_north_angle_deg": result.arrays["s4_table_relative_north_angle_deg"],
        "s4_plane_roughness_rmse_m": upstream["s4_plane_roughness_rmse_m"],
        "s4_plane_max_abs_residual_m": result.arrays["s4_plane_max_abs_residual_m"],
        "s4_panel_min_clearance_m": result.arrays["s4_panel_min_clearance_m"],
        "s4_axis_height_required_no_contact_m": result.arrays[
            "s4_axis_height_required_no_contact_m"],
        "s4_valid_fraction": upstream["s4_valid_fraction"],
    }
    evaluable = result.arrays["status_code"] >= 0
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("indicator", "n", "mean", "std", "min", "p50", "p95", "max"))
        for name, arr in indicators.items():
            values = np.asarray(arr, dtype=float)[evaluable]
            values = values[np.isfinite(values)]
            if len(values):
                writer.writerow((name, len(values), float(values.mean()),
                                 float(values.std()), float(values.min()),
                                 float(np.median(values)), float(np.percentile(values,95)),
                                 float(values.max())))
            else:
                writer.writerow((name, 0, "", "", "", "", "", ""))


def _plot(upstream: dict, result: LabelMaps, path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig = Figure(figsize=(12, 8), dpi=115, layout="constrained")
    FigureCanvasAgg(fig)
    state = result.arrays["status_code"]
    with_clearance = np.isfinite(
        result.arrays["s4_panel_min_clearance_m"]).any()
    middle = ("s4_panel_min_clearance_m" if with_clearance
              else "s4_plane_max_abs_residual_m")
    title = ("Menor folga modulo/solo (m)" if with_clearance
             else "Desvio maximo S4 (m)")
    panels = [
        (np.ma.masked_where(state == -2, state), "Classificacao E02", "status"),
        (np.ma.masked_invalid(result.arrays[middle]), title, None),
        (np.ma.masked_where(state < 0, result.arrays["failure_mask"]),
         "Mascara de restricoes violadas", None),
        (np.ma.masked_invalid(upstream["s4_valid_fraction"]),
         "Cobertura bilinear da mesa", None),
    ]
    for ax, (value, title, kind) in zip(fig.subplots(2, 2).flat, panels):
        if kind == "status":
            cmap = ListedColormap(["#969696", "#d95f02", "#1b9e77"])
            image = ax.imshow(value, origin="lower", interpolation="nearest",
                              cmap=cmap, norm=BoundaryNorm([-1.5,-0.5,0.5,1.5],3))
            fig.colorbar(image, ax=ax, ticks=[-1, 0, 1], shrink=0.8)
        else:
            image = ax.imshow(value, origin="lower", interpolation="nearest")
            fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xlabel("Coluna")
        ax.set_ylabel("Linha")
    fig.savefig(path)
    fig.clear()


def run_e02(
    request: LabelRequest, *,
    progress: Callable[[int, str], None] | None = None,
    render_plots: bool = True,
) -> LabelRun:
    start = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    phases: dict[str, float] = {}
    checkpoint = start
    def mark(name: str) -> None:
        nonlocal checkpoint
        now = time.perf_counter()
        phases[name] = round(now-checkpoint, 6)
        checkpoint = now
    def notify(pct: int, message: str) -> None:
        if progress:
            progress(int(pct), message)

    notify(0, "Localizando e verificando E01A/E01B")
    source = resolve_sources(
        request.manifest, e01b_run=request.e01b_run,
        e01a_dir=request.e01a_dir, e01a_report=request.e01a_report,
        e01a_grid=request.e01a_grid)
    if (request.config.clearance_mode and source.e01b_info.get(
            "s4_s5_integration_method") != "clipped_bilinear_gauss2x2_v2"):
        raise ValueError(
            "E01B antiga: execute novamente a E01B com o codigo atualizado "
            "(quadratura Gauss 2x2) antes de avaliar folga de mesas na E02")
    with np.load(source.e01b_maps, allow_pickle=False) as data:
        upstream = {name: data[name].copy() for name in data.files}
    with np.load(source.e01a_grid, allow_pickle=False) as data:
        grid = {name: data[name].copy() for name in data.files}
    mark("verify_and_load_s")
    notify(12, "Calculando rotulos sobre a mesa virtual")
    def cell_progress(done: int, total: int) -> None:
        notify(12+int(72*done/max(1,total)),
               f"Mesas virtuais: {done}/{total}")
    result = generate_labels(
        upstream, grid, source.e01b_info["feature_config"], request.config,
        progress_update=cell_progress)
    mark("labeling_s")
    notify(85, "Preparando arquivos E02")
    out = (Path(request.out) if request.out is not None else
           source.e01b_run.parent.parent.parent / "e02")
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".e02_tmp_", dir=out))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = stamp + "_" + uuid4().hex[:8]
    dest = out / "runs" / run_id
    scenario = _scenario_id(request.config, source.e01b_info["feature_config"],
                            sha256(source.e01a_grid))
    files = {
        "labels": "e02_labels.csv",
        "maps": "e02_maps.npz",
        "report": "e02_report.json",
        "configuration": "e02_configuration.json",
        "descriptive": "e02_descriptive.csv",
        "e03": "e02_e03_dataset.csv",
        "e03_schema": "e02_e03_schema.json",
        "figure": "e02_diagnostics.png",
        "tin_validation": "e02_tin_validation.csv",
    }
    try:
        _write_labels(tmp/files["labels"], upstream, result, source.dataset_id, scenario)
        _write_descriptive(tmp/files["descriptive"], upstream, result)
        e03_schema = _write_e03(tmp/files["e03"], upstream, result, source.dataset_id, scenario)
        (tmp/files["e03_schema"]).write_text(
            json.dumps(e03_schema, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(tmp/files["maps"], **result.arrays)
        tin_validation = None
        if request.tin_validation_candidates:
            from .labels_validation import validate_tin_sample
            notify(90, "Auditando amostras independentes da TIN")
            tin_validation = validate_tin_sample(
                source, upstream, result, request.config,
                tmp/files["tin_validation"],
                sample_count=request.tin_validation_candidates,
                samples_per_axis=request.tin_validation_grid,
                seed=request.tin_validation_seed)
        mark("tables_and_maps_s")
        notify(93, "Exportando relatorio e diagnosticos")
        if render_plots:
            _plot(upstream, result, tmp/files["figure"])
        mark("plotting_s")
        provenance = {
            "manifest": sha256(source.manifest),
            "e01b_report": sha256(source.e01b_report),
            "e01b_maps": sha256(source.e01b_maps),
            "e01a_report": sha256(source.e01a_report),
            "e01a_grid": sha256(source.e01a_grid),
            "tin_mesh": source.e01b_info["tin_mesh_sha256"],
        }
        config_export = {
            "schema": "e02_configuration/1.0",
            "scenario_id": scenario,
            "label_config": request.config.as_dict(),
            "feature_config": source.e01b_info["feature_config"],
            "tin_validation_request": {
                "candidates": request.tin_validation_candidates,
                "samples_per_axis": request.tin_validation_grid,
                "seed": request.tin_validation_seed,
            },
            "definitions": {
                "slopes": "100*abs(gradient projected along/transverse to table axes), percent",
                "panel_clearance": ("Axis H is above bilinear E01A ground at table center; "
                    "physical W projects to W*cos(beta), north edge falls W*sin(beta)/2. "
                    "Exact min vertical panel-ground difference over vertices of bilinear "
                    "subcells of projected footprint. When H supplied, clearance strictly "
                    "greater than required_min_clearance replaces angular rejection; "
                    "longitudinal and roughness limits remain active."),
                "directional_transverse": ("Only when E01B azimuth=90 and +Y confirmed north: "
                    "gamma=atan(plane_gy), beta=panel_tilt_deg, delta=gamma+beta in degrees; "
                    "violate if delta>atan(north_pct/100) or delta<-atan(south_pct/100). "
                    "Limits express angle mismatch against panel plane, not terrain-only grades. "
                    "Level terrain has delta=beta: limits below beta reject level terrain."),
                "local_maxima": ("Analytical maximum absolute longitudinal/transverse partial "
                    "derivatives of bilinear E01A over the nominal table footprint; "
                    "diagnostics only and never used for acceptance/rejection"),
                "rmse": "E01B area-weighted, sampled WLS plane RMS in meters",
                "max_abs_residual": "exact vertices of clipped bilinear cells against same WLS plane, meters",
                "coverage": "fraction of full nominal table footprint with valid bilinear support",
            },
        }
        (tmp/files["configuration"]).write_text(
            json.dumps(config_export, ensure_ascii=False, indent=2), encoding="utf-8")
        report = {
            "schema": "e02/1.0",
            "dataset_id": source.dataset_id,
            "artifact": source.artifact,
            "run_id": run_id,
            "scenario_id": scenario,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_runs": {
                "e01b_run_id": source.e01b_run.name,
                "e01b_run_utc": source.e01b_info.get("run_utc"),
                "e01a_run_utc": source.e01a_info.get("run_utc"),
                "e01a_mode": source.e01a_info.get("mode"),
            },
            "horizontal_crs": source.e01b_info.get("horizontal_crs"),
            "azimuth_reference": source.e01b_info.get("azimuth_reference"),
            "reconstruction_metadata": source.e01b_info.get("reconstruction_metadata"),
            "counts": result.counts,
            "classification_rule": ("panel_ground_min_clearance" if request.config.clearance_mode
                                    else ("directional_panel_relative" if request.config.directional
                                          else "legacy_absolute_transverse")),
            "panel_projected_width_m": (
                float(source.e01b_info["feature_config"]["table_width_m"] *
                      np.cos(np.deg2rad(request.config.table_tilt_deg)))
                if request.config.clearance_mode else None),
            "e01b_integration_method": source.e01b_info.get("s4_s5_integration_method"),
            "panel_orientation_assumption": (
                "+Y north and panel falls toward +Y; E01B 90 along X"
                if request.config.directional else None),
            "evaluable_count": result.counts["favorable"]+result.counts["unfavorable"],
            "provenance_sha256": provenance,
            "e01a_selected_h_m": float(source.e01b_info["e01a_selected_h_m"]),
            "table_resolution_ratio": {
                "length_over_h": float(source.e01b_info["feature_config"]["table_length_m"] /
                                       source.e01b_info["e01a_selected_h_m"]),
                "width_over_h": float(source.e01b_info["feature_config"]["table_width_m"] /
                                      source.e01b_info["e01a_selected_h_m"]),
            },
            "data_policy": "raw terrain; strict full S4 bilinear coverage; no missing-data imputation",
            "tin_validation": tin_validation,
            "methodology_warning": "Labels reproduce geometric rules; not independent physical installation evidence",
            "output_files": files,
            "execution": {
                "started_utc": started_utc,
                "finished_utc": None,
                "elapsed_s": None,
                "phase_elapsed_s": {},
                "environment": {
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                    "os": platform.system(),
                    "release": platform.release(),
                    "cpu_logical": os.cpu_count(),
                    "git_commit": _commit(),
                },
                "duration_scope": "includes label computation, tables, plots; excludes final report publication",
            },
        }
        mark("configuration_and_metadata_s")
        report["execution"].update({
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter()-start, 6),
            "phase_elapsed_s": phases,
        })
        (tmp/files["report"]).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8")
        hashes = {key: sha256(tmp/name) for key, name in files.items()
                  if (tmp/name).is_file()}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(dest)
        pointer = {
            "schema": "e02_latest/1.0",
            "relative_run": dest.relative_to(out).as_posix(),
            "run_utc": report["generated_utc"],
            "manifest_sha256": provenance["manifest"],
            "checksums": hashes,
        }
        pointer_temp = out / (".latest_"+uuid4().hex+".tmp")
        pointer_temp.write_text(
            json.dumps(pointer, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(pointer_temp, out/"latest.json")
        notify(100, "E02 concluida e publicada")
        return LabelRun(
            dest, dest/files["report"], dest/files["labels"],
            dest/files["maps"], dest/files["e03"],
            dest/files["figure"] if render_plots else None)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
