"""E01B: execução reprodutível, integridade de entradas e exportação sem sobrescrita."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import platform
import sys
from typing import Callable
from uuid import uuid4

import numpy as np

from solar_terrain.dataset import load_dataset, read_manifest
from .features import (FEATURE_COLUMNS, MINIMAL_PREDICTORS, SUPPORT_COLUMNS,
                       FeatureConfig, FeatureMaps, extract_features)


@dataclass(frozen=True)
class FeatureRequest:
    manifest: Path | str
    e01a_report: Path | str
    e01a_grid: Path | str
    out: Path | str
    config: FeatureConfig
    artifact: str | None = None


@dataclass
class FeatureRun:
    directory: Path
    csv_path: Path
    maps_path: Path
    report_path: Path
    figure_path: Path | None
    descriptive_path: Path
    predictor_sets_path: Path
    omo_path: Path


def _hash(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_stats(array: np.ndarray) -> dict:
    data=np.asarray(array,dtype=float)
    v=data[np.isfinite(data)]
    if not len(v):
        return {"n":0, "mean":None,"std":None,"min":None,"q25":None,
                "median":None,"q75":None,"max":None}
    return {"n":int(len(v)), "mean":float(np.mean(v)), "std":float(np.std(v)),
            "min":float(np.min(v)), "q25":float(np.percentile(v,25)),
            "median":float(np.median(v)), "q75":float(np.percentile(v,75)),
            "max":float(np.max(v))}


def _write_csv(maps: FeatureMaps, path: Path) -> None:
    arrays=maps.arrays
    auxiliary=("cell_id","row","col","x_center_m","y_center_m",
               "active_area_m2","cell_coverage","cell_class","component_id",
               "feature_valid","s1_aspect_defined")
    names=auxiliary+FEATURE_COLUMNS+SUPPORT_COLUMNS
    ids=np.flatnonzero(arrays["active_area_m2"].ravel()>0)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(names)
        flats={name:np.asarray(arrays[name]).ravel() for name in names}
        for idx in ids:
            record=[]
            for name in names:
                value=flats[name][idx]
                if isinstance(value,(np.bool_,bool)):
                    record.append(int(value))
                elif isinstance(value,(np.integer,int)):
                    record.append(int(value))
                else:
                    record.append(float(value) if np.isfinite(value) else "")
            writer.writerow(record)


def _write_descriptive(maps: FeatureMaps, path: Path) -> dict:
    names=FEATURE_COLUMNS+SUPPORT_COLUMNS
    statistics={}
    valid=maps.arrays["feature_valid"]
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(("attribute","n_valid","missing_on_valid","mean","std",
                         "min","q25","median","q75","max"))
        for name in names:
            values=maps.arrays[name][valid]
            summary=_finite_stats(values)
            statistics[name]={"valid":summary["n"],
                              "missing_on_valid":int(len(values)-summary["n"])}
            writer.writerow((name,summary["n"],len(values)-summary["n"],
                             *(summary[k] if summary[k] is not None else ""
                               for k in ("mean","std","min","q25","median","q75","max"))))
    return statistics


def _write_omo_edges(mesh, destination: Path) -> dict:
    """Guarda apenas pares de faces adjacentes e ângulo; não duplica a TIN."""
    if not mesh.attributes:
        mesh.compute_attributes()
    nbr=np.asarray(mesh.attributes["neighbors"],dtype=int)
    normals=np.asarray(mesh.attributes["normal_xyz"],dtype=float)
    pairs=[]
    for f, row in enumerate(nbr):
        for g in row:
            if g>f:
                pairs.append((f,int(g)))
    edges=np.asarray(pairs,dtype=np.int32).reshape(-1,2)
    if len(edges):
        cos=np.clip(np.einsum("ij,ij->i",normals[edges[:,0]],normals[edges[:,1]]),-1,1)
        degrees=np.rad2deg(np.arccos(cos))
    else:
        degrees=np.empty(0,dtype=np.float64)
    np.savez_compressed(destination,face_pairs=edges,angle_deg=degrees)
    return {"adjacent_face_pairs":int(len(edges)),
            "max_angle_deg":float(np.max(degrees)) if len(degrees) else None}


def _plot(maps: FeatureMaps, destination: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(11,8),dpi=120,layout="constrained")
    FigureCanvasAgg(fig)
    panels=(
        ("s1_slope_pct","S1 — Declividade (%)"),
        ("s4_plane_roughness_rmse_m","S4 — Rugosidade residual (m)"),
        ("s5_slope_mean_pct","S5 — Declividade regional (%)"),
        ("s5_valid_fraction","S5 — Fração de suporte"),
    )
    for ax,(key,title) in zip(fig.subplots(2,2).flat,panels):
        values=np.ma.masked_invalid(maps.arrays[key])
        im=ax.imshow(values,origin="lower",interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("Coluna da grade")
        ax.set_ylabel("Linha da grade")
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.savefig(destination)
    fig.clear()


def _validate_inputs(request: FeatureRequest):
    manifest,report_path,grid_path=(Path(request.manifest),Path(request.e01a_report),
                                    Path(request.e01a_grid))
    for p in (manifest,report_path,grid_path):
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo de entrada não encontrado: {p}")
    info=read_manifest(manifest)
    mesh=load_dataset(manifest,artifact=request.artifact)
    report=json.loads(report_path.read_text(encoding="utf-8"))
    expected_artifact=request.artifact or info["selected_for_analysis"]
    if report.get("manifest_sha256") != _hash(manifest):
        raise ValueError("E01A pertence a outro estado do manifesto TIN")
    if report.get("dataset_id") != info["dataset_id"]:
        raise ValueError("Terreno do relatório E01A incompatível")
    if report.get("artifact") != expected_artifact:
        raise ValueError("Artefato da E01A diferente da TIN selecionada")
    if not report.get("selected_h_is_feasible") or not report.get("selected"):
        raise ValueError("E01A não possui resolução aprovada")
    with np.load(grid_path,allow_pickle=False) as src:
        grid={key:src[key].copy() for key in src.files}
    h=float(grid["h_m"])
    chosen=float(report["selected"]["h_m"])
    if not np.isclose(h,chosen,rtol=1e-10,atol=1e-10):
        raise ValueError("Resolução da grade difere da selecionada na E01A")
    xy=np.asarray(mesh.vertices[:,:2],dtype=float)
    origin=np.array([float(grid["x_origin_m"]),float(grid["y_origin_m"])])
    if not np.allclose(origin,np.min(xy,axis=0),atol=1e-6,rtol=0):
        raise ValueError("Origem XY da grade incompatível com a TIN")
    return manifest,report_path,grid_path,info,mesh,report,grid,expected_artifact


def run_e01b(request: FeatureRequest, *,
             progress: Callable[[str],None] | None = None,
             render_plots: bool = True,
             progress_update: Callable[[int,str],None] | None = None) -> FeatureRun:
    """Processa e publica snapshot novo somente depois de todas as saídas.

    Entradas permanecem em somente leitura; um erro não atualiza latest.json.
    """
    started_perf=time.perf_counter()
    started_utc=datetime.now(timezone.utc).isoformat()
    phase_elapsed_s={}
    mark_time=started_perf
    def mark(phase):
        nonlocal mark_time
        now=time.perf_counter()
        phase_elapsed_s[phase]=round(now-mark_time,6)
        mark_time=now
    def notify(message):
        if progress is not None:
            progress(message)
    def update(pct,message):
        if progress_update is not None:
            progress_update(max(0,min(100,int(pct))),message)
    update(0,"Validando entradas da E01A")
    notify("Verificando manifesto, hashes e grade da E01A...")
    (manifest,report_path,grid_path,info,mesh,report,grid,artifact)=_validate_inputs(request)
    mark("validation_s")
    update(18,"Entradas verificadas: iniciando S1-S5")
    notify("Calculando atributos S1–S5 e respectivas coberturas...")
    def cell_progress(done,total):
        update(18+int(68*done/max(1,total)),
               f"Atributos S3-S5: {done}/{total} células válidas")
    features=extract_features(grid,request.config,progress_update=cell_progress)
    mark("feature_extraction_s")
    update(86,"Atributos calculados; exportando resultados")
    out=Path(request.out)
    out.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".e01b_tmp_",dir=out))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id=stamp+"_"+uuid4().hex[:8]
    dest=out/"runs"/run_id
    files={
        "table":"e01b_features.csv","maps":"e01b_maps.npz",
        "report":"e01b_report.json","figure":"e01b_diagnostics.png",
        "descriptive":"e01b_descriptive.csv",
        "predictors":"e01b_predictor_sets.json",
        "omo":"e01b_omo_edges.npz",
    }
    try:
        notify("Exportando tabelas, matrizes e estatísticas...")
        _write_csv(features,tmp/files["table"])
        mark("csv_s")
        update(89,"CSV exportado")
        np.savez_compressed(tmp/files["maps"],**features.arrays)
        mark("npz_s")
        update(91,"Matrizes NPZ exportadas")
        stats=_write_descriptive(features,tmp/files["descriptive"])
        mark("descriptive_s")
        (tmp/files["predictors"]).write_text(json.dumps({
            "schema":"e01b_predictor_sets/1.0",
            "minimal":MINIMAL_PREDICTORS,
            "all_candidates":FEATURE_COLUMNS,
            "support_auxiliary":SUPPORT_COLUMNS,
            "azimuth_encoding":"sin_cos_of_downhill_direction",
            "labels_included":False,
        },indent=2,ensure_ascii=False),encoding="utf-8")
        omo_summary=_write_omo_edges(mesh,tmp/files["omo"])
        mark("geometry_omo_s")
        update(94,"Exportação geométrica concluída")
        if render_plots:
            notify("Preparando mapas diagnósticos...")
            _plot(features,tmp/files["figure"])
        mark("diagnostic_plot_s")
        update(97,"Gerando relatório com dados de desempenho")
        coverage=np.asarray(features.arrays["active_area_m2"])
        masks=np.asarray(features.arrays["cell_class"])
        report_out={
            "schema":"e01b/1.0",
            "run_utc":datetime.now(timezone.utc).isoformat(),
            "dataset_id":info["dataset_id"],"artifact":artifact,
            "manifest_schema_version":info.get("schema_version"),
            "manifest_sha256":_hash(manifest),
            "tin_mesh_sha256":info["artifacts"][artifact]["mesh_sha256"],
            "e01a_report_sha256":_hash(report_path),
            "e01a_grid_sha256":_hash(grid_path),
            "e01a_selected_h_m":float(grid["h_m"]),
            "horizontal_crs":info.get("horizontal_crs"),
            "azimuth_reference":"grid_xy; geographic only if axes verified",
            "feature_config":request.config.as_dict(),
            "s4_s5_integration_method":"clipped_bilinear_gauss2x2_v2",
            "medium_size_m":request.config.medium_size_m(float(grid["h_m"])),
            "table_azimuth_sin":float(np.sin(np.deg2rad(request.config.table_azimuth_deg))),
            "table_azimuth_cos":float(np.cos(np.deg2rad(request.config.table_azimuth_deg))),
            "counts":{"cells_with_area":int(np.count_nonzero(coverage>0)),
                      "valid_bilinear":int(np.count_nonzero(features.arrays["feature_valid"])),
                      "full_domain":int(np.count_nonzero(masks==1)),
                      "partial_domain":int(np.count_nonzero(masks==2))},
            "attribute_missingness":stats,
            "reconstruction_metadata":info["artifacts"][artifact].get("processing",{}).get("reconstruction"),
            "omo_adjacency":omo_summary,
            "data_policy":"no favorability labels, no imputation, partial TIN cells retained without bilinear features",
            "output_files":files,
            "execution":{
                "started_utc":started_utc,
                "finished_utc":datetime.now(timezone.utc).isoformat(),
                "elapsed_s":round(time.perf_counter()-started_perf,6),
                "phase_elapsed_s":phase_elapsed_s.copy(),
                "work_units":{"bilinear_valid_cells":int(np.count_nonzero(
                    features.arrays["feature_valid"]))},
                "duration_scope":"validacao, atributos e exportacao ate elaboracao do relatorio; exclui publicacao atomica",
                "render_plots":bool(render_plots),
                "environment":{
                    "python":sys.version.split()[0],
                    "numpy":np.__version__,
                    "os":platform.system(),
                    "os_release":platform.release(),
                    "cpu_logical":os.cpu_count(),
                },
            },
        }
        mark("report_preparation_s")
        report_out["execution"]["phase_elapsed_s"]=phase_elapsed_s.copy()
        report_out["execution"]["elapsed_s"]=round(time.perf_counter()-started_perf,6)
        report_out["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        (tmp/files["report"]).write_text(
            json.dumps(report_out,indent=2,ensure_ascii=False,allow_nan=False),
            encoding="utf-8")
        checksums={name:_hash(tmp/filename) for name,filename in files.items()
                   if (tmp/filename).is_file()}
        notify("Publicando execução íntegra...")
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp.rename(dest)
        pointer={"schema":"e01b_latest/1.0", "relative_run":str(dest.relative_to(out).as_posix()),
                 "run_utc":report_out["run_utc"],"manifest_sha256":report_out["manifest_sha256"],
                 "checksums":checksums}
        p_tmp=out/(".latest_"+uuid4().hex+".tmp")
        p_tmp.write_text(json.dumps(pointer,ensure_ascii=False,indent=2),encoding="utf-8")
        os.replace(p_tmp,out/"latest.json")
        update(100,"E01B concluída")
        notify("E01B concluída.")
        return FeatureRun(dest,dest/files["table"],dest/files["maps"],
                          dest/files["report"],
                          dest/files["figure"] if render_plots else None,
                          dest/files["descriptive"],dest/files["predictors"],
                          dest/files["omo"])
    finally:
        if tmp.exists():
            shutil.rmtree(tmp,ignore_errors=True)
