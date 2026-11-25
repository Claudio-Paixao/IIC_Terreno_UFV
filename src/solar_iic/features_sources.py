"""Localização segura dos resultados E01A a partir de um manifesto TIN.

Prioriza snapshots aprovados, íntegros e vinculados ao hash do manifesto.
Não usa busca recursiva nem admite report/grade de execuções diferentes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
from zipfile import BadZipFile

import numpy as np

from solar_terrain.dataset import read_manifest
from .history import load_last_valid


@dataclass(frozen=True)
class E01ASource:
    report: Path
    grid: Path
    mode: str
    origin: str
    e01a_dir: Path


def _output_root_from_manifest(manifest: Path) -> Path | None:
    """Localiza o diretório data/output que contém o manifesto."""
    for parent in manifest.resolve().parents:
        if parent.name.casefold() == "output" and parent.parent.name.casefold() == "data":
            return parent
    return None


def default_e01a_dir(manifest: str | Path) -> Path:
    """Caminho convencional do módulo E01A; não cria diretórios."""
    manifest=Path(manifest)
    dataset=read_manifest(manifest)["dataset_id"]
    output_root=_output_root_from_manifest(manifest)
    if output_root is None:
        output_root=(Path.cwd()/"data"/"output").resolve()
    return output_root/"iic"/dataset/"e01a"


def default_e01b_dir(manifest: str | Path) -> Path:
    return default_e01a_dir(manifest).parent/"e01b"


def _legacy_candidate(root: Path, manifest: Path, dataset: str,
                      artifact: str, manifest_sha: str) -> E01ASource | None:
    report_path=root/"e01a_report.json"
    grid_path=root/"e01a_regular_surface.npz"
    if not report_path.is_file() or not grid_path.is_file():
        return None
    try:
        report=json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("manifest_sha256")!=manifest_sha or
                report.get("dataset_id")!=dataset or
                report.get("artifact")!=artifact or
                not report.get("selected_h_is_feasible") or
                not report.get("selected")):
            return None
        with np.load(grid_path,allow_pickle=False) as grid:
            h=float(grid["h_m"])
            if not np.isclose(h,float(report["selected"]["h_m"]),
                              atol=1e-10,rtol=1e-10):
                return None
            # Verifica campos obrigatórios antes de passar à E01B.
            for key in ("z_nodes_m","valid_cells","component_nodes",
                        "active_area_m2","cell_class","x_origin_m","y_origin_m"):
                if key not in grid.files:
                    return None
    except (OSError,ValueError,KeyError,TypeError,OverflowError,EOFError,BadZipFile):
        return None
    return E01ASource(report_path,grid_path,
                      str(report.get("mode","legado")),"direto",root)


def discover_e01a(manifest: str | Path, *,
                  artifact: str | None = None,
                  e01a_dir: str | Path | None = None) -> E01ASource:
    """Encontra a E01A aprovada e compatível, sem jamais recomputar a grade.

    Se houver snapshots íntegros, seleciona o mais recente por run_utc.
    Arquivos diretos só são usados na ausência de snapshot compatível.
    Uma entrada obsoleta ou corrompida resulta em erro explicativo.
    """
    manifest=Path(manifest).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifesto TIN não encontrado: {manifest}")
    info=read_manifest(manifest)
    dataset=info["dataset_id"]
    chosen=artifact or info["selected_for_analysis"]
    if chosen not in info["artifacts"]:
        raise ValueError(f"Artefato '{chosen}' não consta no manifesto.")
    root=Path(e01a_dir).resolve() if e01a_dir is not None else default_e01a_dir(manifest)
    manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
    options=[]
    for mode in ("auto","fixed","budget"):
        approved=load_last_valid(root,manifest,mode)
        if approved is None or approved.report.get("artifact")!=chosen:
            continue
        options.append((str(approved.report.get("run_utc","")),mode,approved))
    if options:
        _,mode,approved=max(options,key=lambda item:item[0])
        return E01ASource(approved.report_path,approved.grid_path,mode,"snapshot",root)
    fallback=_legacy_candidate(root,manifest,dataset,chosen,manifest_sha)
    if fallback is not None:
        return fallback
    raise FileNotFoundError(
        "Não foi encontrada uma E01A aprovada, íntegra e compatível com "
        f"o manifesto atual e o artefato '{chosen}'.\n"
        f"Pasta examinada: {root}\n"
        "Execute novamente a E01A para esse manifesto e selecione uma "
        "resolução aprovada; depois retorne à E01B. Não reutilize a "
        "grade de um manifesto anterior.")
