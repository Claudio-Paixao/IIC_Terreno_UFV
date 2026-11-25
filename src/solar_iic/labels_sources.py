"""E02: localizacao de execucoes E01B/E01A sem misturar manifestos ou hashes."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from solar_terrain.dataset import read_manifest
from .features_sources import default_e01a_dir, default_e01b_dir
from .history import load_last_valid


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON nao e objeto: {path}")
    return value


@dataclass(frozen=True)
class LabelSources:
    manifest: Path
    e01b_run: Path
    e01b_report: Path
    e01b_maps: Path
    e01a_report: Path
    e01a_grid: Path
    dataset_id: str
    artifact: str
    e01b_info: dict
    e01a_info: dict
    manifest_info: dict


def _inside(directory: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError("Ponteiro para arquivo invalido")
    target = (directory / relative).resolve()
    if not target.is_relative_to(directory.resolve()):
        raise ValueError("Ponteiro escapa do diretorio de resultados")
    return target


def _matching_e01a(
    manifest: Path, report_b: dict, root: Path,
    explicit_report: Path | None, explicit_grid: Path | None,
) -> tuple[Path, Path, dict]:
    if (explicit_report is None) != (explicit_grid is None):
        raise ValueError("Informe E01A report e grid juntos")
    candidates: list[tuple[Path, Path]] = []
    if explicit_report is not None and explicit_grid is not None:
        candidates.append((explicit_report, explicit_grid))
    else:
        # Ponteiros aprovados, arquivos diretos e snapshots historicos
        # (todos sob a pasta E01A informada ou convencional).
        for mode in ("auto", "fixed", "budget"):
            snapshot = load_last_valid(root, manifest, mode)
            if snapshot is not None:
                candidates.append((snapshot.report_path, snapshot.grid_path))
        candidates.append((root / "e01a_report.json", root / "e01a_regular_surface.npz"))
        for mode in ("auto", "fixed", "budget"):
            folder = root / "modes" / mode / "snapshots"
            if folder.is_dir():
                for run in sorted(folder.iterdir(), reverse=True):
                    if run.is_dir():
                        candidates.append((run / "e01a_report.json",
                                           run / "e01a_regular_surface.npz"))
    expected_report = report_b.get("e01a_report_sha256")
    expected_grid = report_b.get("e01a_grid_sha256")
    for report_path, grid_path in candidates:
        if not report_path.is_file() or not grid_path.is_file():
            continue
        if sha256(report_path) != expected_report or sha256(grid_path) != expected_grid:
            continue
        info = json_file(report_path)
        if (info.get("manifest_sha256") != report_b["manifest_sha256"]
                or info.get("dataset_id") != report_b["dataset_id"]
                or info.get("artifact") != report_b["artifact"]
                or not info.get("selected_h_is_feasible")
                or not info.get("selected")):
            raise ValueError("E01A encontrada por hash, mas relatorio incompativel")
        with np.load(grid_path, allow_pickle=False) as source:
            if not np.isclose(float(source["h_m"]),
                              float(info["selected"]["h_m"]), atol=1e-10, rtol=1e-10):
                raise ValueError("Resolucao da grade E01A diferente do relatorio")
        return report_path.resolve(), grid_path.resolve(), info
    raise FileNotFoundError(
        "Nao existe E01A de hashes identicos aos utilizados pela execucao E01B. "
        "Informe --e01a-report e --e01a-grid originais, ou reexecute E01B "
        "sobre uma E01A aprovada e atualizada."
    )


def resolve_sources(
    manifest: str | Path, *,
    e01b_run: str | Path | None = None,
    e01a_dir: str | Path | None = None,
    e01a_report: str | Path | None = None,
    e01a_grid: str | Path | None = None,
) -> LabelSources:
    manifest = Path(manifest).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifesto nao encontrado: {manifest}")
    information = read_manifest(manifest)
    manifest_hash = sha256(manifest)
    root_b = default_e01b_dir(manifest)
    if e01b_run is None:
        pointer_file = root_b / "latest.json"
        if not pointer_file.is_file():
            raise FileNotFoundError(
                "Nenhuma E01B concluida foi encontrada. Execute a interface E01B "
                "para esse manifesto antes de gerar rotulos."
            )
        pointer = json_file(pointer_file)
        if pointer.get("schema") != "e01b_latest/1.0":
            raise ValueError("Esquema latest E01B nao suportado")
        if pointer.get("manifest_sha256") != manifest_hash:
            raise ValueError("Ponteiro E01B pertence a outra versao do manifesto")
        run = _inside(root_b, pointer.get("relative_run", ""))
        authenticated = pointer
    else:
        run = Path(e01b_run).resolve()
        authenticated = None
        pointer_file = run.parent.parent / "latest.json"
        if pointer_file.is_file():
            possible = json_file(pointer_file)
            if possible.get("schema") == "e01b_latest/1.0":
                try:
                    if _inside(pointer_file.parent, possible.get("relative_run", "")) == run:
                        authenticated = possible
                except ValueError:
                    pass
    report_path = run / "e01b_report.json"
    report_b = json_file(report_path)
    if report_b.get("schema") != "e01b/1.0":
        raise ValueError("Versao de relatorio E01B nao suportada")
    if report_b.get("dataset_id") != information.get("dataset_id"):
        raise ValueError("Terreno E01B diferente do manifesto")
    if report_b.get("manifest_sha256") != manifest_hash:
        raise ValueError("E01B e manifesto de versoes diferentes")
    artifact = report_b.get("artifact")
    if artifact not in information.get("artifacts", {}):
        raise ValueError("Artefato TIN da E01B nao existe no manifesto")
    if report_b.get("tin_mesh_sha256") != information["artifacts"][artifact]["mesh_sha256"]:
        raise ValueError("Hash do artefato TIN difere da E01B")
    map_name = report_b.get("output_files", {}).get("maps")
    if not isinstance(map_name, str):
        raise ValueError("E01B nao informa arquivo de mapas")
    map_path = _inside(run, map_name)
    if not map_path.is_file():
        raise FileNotFoundError(f"Arquivo de atributos E01B inexistente: {map_path}")
    if authenticated is not None:
        hashes = authenticated.get("checksums", {})
        for key, path in (("report", report_path), ("maps", map_path)):
            expected = hashes.get(key)
            if not expected or sha256(path) != expected:
                raise ValueError(f"Hash E01B nao confere com latest: {key}")
    if not isinstance(report_b.get("feature_config"), dict):
        raise ValueError("Configuracao S4 inexistente no relatorio E01B")
    root_a = Path(e01a_dir).resolve() if e01a_dir is not None else default_e01a_dir(manifest)
    report_a_path, grid_path, report_a = _matching_e01a(
        manifest, report_b, root_a,
        Path(e01a_report).resolve() if e01a_report is not None else None,
        Path(e01a_grid).resolve() if e01a_grid is not None else None)
    if not np.isclose(float(report_b["e01a_selected_h_m"]),
                      float(report_a["selected"]["h_m"]), atol=1e-10, rtol=1e-10):
        raise ValueError("h da E01B nao corresponde a E01A")
    return LabelSources(
        manifest, run, report_path, map_path,
        report_a_path, grid_path, information["dataset_id"], artifact,
        report_b, report_a, information)
