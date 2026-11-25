"""E03: planejamento seguro e orquestracao seletiva E01A -> E01B -> E02.

O plano nao escreve arquivos. A execucao usa somente APIs de processamento
existentes e nao inicia as GUIs dos modulos predecessores.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path
from typing import Callable
from zipfile import BadZipFile

import numpy as np

from .e03_experiment import Experiment
from .e03_profiles import normalize_profiles
from .features_sources import default_e01a_dir, default_e01b_dir
from .resolution import ResolutionConfig
from .features import FeatureConfig
from .labels import LabelConfig

STAGE_NAMES = ("e01a", "e01b", "e02")
ALGORITHM_A = "e01a_bilinear_tin_strict_boundary_v1"
ALGORITHM_B = "clipped_bilinear_gauss2x2_v2"
VERSION = "solar_iic/e03_plan/1.0"


def file_sha256(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            dig.update(block)
    return dig.hexdigest()


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON de resultado invalido: " + str(path))
    return obj


def _valid_npz(path: Path, required: tuple[str, ...]) -> bool:
    try:
        with np.load(path, allow_pickle=False) as arrays:
            if not all(name in arrays.files for name in required):
                return False
            for name in required:
                arr = arrays[name]
                if arr.size == 0 or (arr.ndim == 2 and 0 in arr.shape):
                    return False
        return True
    except (OSError, ValueError, BadZipFile, EOFError, KeyError):
        return False


def _header(path: Path, columns: set[str]) -> bool:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            line = next(csv.reader(handle))
            return columns.issubset(line)
    except (OSError, StopIteration, UnicodeError, csv.Error):
        return False


def _is_inside(root: Path, file: Path) -> bool:
    return file.resolve().is_relative_to(root.resolve())


def _pointer_checks(root: Path, run: Path, filenames: dict) -> bool | None:
    """Confere hashes publicados pelo latest quando run == latest; None se historico."""
    pointer = root / "latest.json"
    if not pointer.is_file():
        return None
    try:
        p = read_json(pointer)
        rel = p.get("relative_run")
        if not isinstance(rel, str) or Path(rel).is_absolute():
            return None
        if (root / rel).resolve() != run.resolve():
            return None
        sums = p["checksums"]
        return all(file_sha256(run / name) == sums[key] for key, name in filenames.items())
    except (OSError, KeyError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class StageFiles:
    report: Path
    data: Path
    aux: Path | None = None


@dataclass(frozen=True)
class TerrainPlan:
    manifest: Path
    dataset_id: str
    artifact: str
    mesh_sha256: str
    actions: tuple[str, str, str]
    a: StageFiles | None = None
    b: StageFiles | None = None
    c: StageFiles | None = None

    def as_dict(self) -> dict:
        return {"manifest": str(self.manifest), "dataset_id": self.dataset_id,
                "artifact": self.artifact, "actions": dict(zip(STAGE_NAMES, self.actions)),
                "files": {stage: str(files.report) if files else None
                          for stage, files in (("e01a", self.a), ("e01b", self.b), ("e02", self.c))}}


@dataclass(frozen=True)
class ProcessingPlan:
    profiles: dict
    terrains: tuple[TerrainPlan, ...]

    def as_dict(self) -> dict:
        return {"schema": VERSION, "datasets": [terrain.as_dict() for terrain in self.terrains],
                "summary": {
                    stage: {action: sum(row.actions[index] == action for row in self.terrains)
                            for action in ("reuse", "process")}
                    for index, stage in enumerate(STAGE_NAMES)}}


def _find_as(manifest: Path, info: dict, profile: dict) -> list[StageFiles]:
    root = default_e01a_dir(manifest)
    manifest_hash = file_sha256(manifest)
    paths = sorted(root.glob("modes/*/snapshots/*/e01a_report.json"), reverse=True)
    paths += [root / "e01a_report.json"]
    found = []
    seen_hashes = set()
    for report_path in paths:
        grid = report_path.parent / "e01a_regular_surface.npz"
        if not (report_path.is_file() and grid.is_file()):
            continue
        try:
            report = read_json(report_path)
            if (report.get("algorithm") != ALGORITHM_A or
                report.get("dataset_id") != info["dataset_id"] or
                report.get("manifest_sha256") != manifest_hash or
                report.get("artifact") != info["selected_for_analysis"] or
                report.get("config") != profile["config"] or
                report.get("mode") != profile["mode"] or
                report.get("fixed_h_m") != profile.get("fixed_h_m") or
                not report.get("selected_h_is_feasible") or
                not isinstance(report.get("selected"), dict)):
                continue
            if (not _valid_npz(grid, ("h_m", "z_nodes_m", "valid_cells",
                                     "component_nodes", "active_area_m2", "cell_class",
                                     "x_origin_m", "y_origin_m"))):
                continue
            with np.load(grid, allow_pickle=False) as data:
                h = float(data["h_m"])
            if not np.isclose(h, float(report["selected"]["h_m"]), rtol=1e-10, atol=1e-10):
                continue
            if profile["mode"] == "fixed" and not np.isclose(
                    h, profile["fixed_h_m"], rtol=1e-10, atol=1e-10):
                continue
            if "modes" in report_path.parts:
                # Validacao extra dos hashes quando o ultimo ponteiro aponta este snapshot.
                from .history import load_last_valid
                latest = load_last_valid(root, manifest, profile["mode"])
                if latest is not None and latest.report_path.resolve() == report_path.resolve():
                    if latest.grid_path.resolve() != grid.resolve():
                        continue
            pair = (file_sha256(report_path), file_sha256(grid))
            if pair not in seen_hashes:
                found.append(StageFiles(report_path.resolve(), grid.resolve()))
                seen_hashes.add(pair)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile):
            continue
    return found


def _find_bs(manifest: Path, info: dict, profile: dict,
             a: StageFiles) -> list[StageFiles]:
    root = default_e01b_dir(manifest)
    wanted_a_report, wanted_grid = file_sha256(a.report), file_sha256(a.data)
    found = []
    for report_path in sorted(root.glob("runs/*/e01b_report.json"), reverse=True):
        run = report_path.parent
        try:
            report = read_json(report_path)
            output_files = report["output_files"]
            if (report.get("schema") != "e01b/1.0" or
                report.get("s4_s5_integration_method") != ALGORITHM_B or
                report.get("dataset_id") != info["dataset_id"] or
                report.get("artifact") != info["selected_for_analysis"] or
                report.get("manifest_sha256") != file_sha256(manifest) or
                report.get("tin_mesh_sha256") != info["artifacts"][info["selected_for_analysis"]]["mesh_sha256"] or
                report.get("feature_config") != profile["feature_config"] or
                report.get("e01a_report_sha256") != wanted_a_report or
                report.get("e01a_grid_sha256") != wanted_grid):
                continue
            maps, csv_path = run / output_files["maps"], run / output_files["table"]
            if not (_is_inside(run, maps) and _is_inside(run, csv_path) and
                    maps.is_file() and csv_path.is_file() and
                    _valid_npz(maps, ("feature_valid", "s4_plane_roughness_rmse_m",
                                      "s4_plane_gx_mpm", "s4_plane_gy_mpm")) and
                    _header(csv_path, {"cell_id", "row", "col"})):
                continue
            required = {"report": report_path.name, "maps": output_files["maps"],
                        "table": output_files["table"]}
            verified = _pointer_checks(root, run, required)
            if verified is False:
                continue
            found.append(StageFiles(report_path.resolve(), maps.resolve(), csv_path.resolve()))
        except (OSError, ValueError, TypeError, KeyError, BadZipFile):
            continue
    return found


def _find_c(manifest: Path, info: dict, profile: dict,
            a: StageFiles, b: StageFiles) -> StageFiles | None:
    root = default_e01b_dir(manifest).parent / "e02"
    wanted = {"manifest": file_sha256(manifest),
              "e01a_report": file_sha256(a.report),
              "e01a_grid": file_sha256(a.data),
              "e01b_report": file_sha256(b.report),
              "e01b_maps": file_sha256(b.data),
              "tin_mesh": info["artifacts"][info["selected_for_analysis"]]["mesh_sha256"]}
    for report_path in sorted(root.glob("runs/*/e02_report.json"), reverse=True):
        run = report_path.parent
        try:
            report = read_json(report_path)
            config = read_json(run / "e02_configuration.json")
            if (report.get("schema") != "e02/1.0" or
                report.get("dataset_id") != info["dataset_id"] or
                report.get("artifact") != info["selected_for_analysis"] or
                report.get("provenance_sha256") != wanted or
                report.get("e01b_integration_method") != ALGORITHM_B or
                config.get("label_config") != profile["label_config"] or
                config.get("feature_config") != read_json(b.report)["feature_config"]):
                continue
            output = report["output_files"]
            csv_path = run / output["e03"]
            label_path = run / output["labels"]
            maps = run / output["maps"]
            schema = run / output["e03_schema"]
            configuration = run / output["configuration"]
            if not (all(_is_inside(run, f) and f.is_file()
                        for f in (csv_path, label_path, maps, schema, configuration)) and
                    _valid_npz(maps, ("status_code", "failure_mask", "missing_mask")) and
                    _header(csv_path, {"cell_id", "row", "col", "label_binary"}) and
                    _header(label_path, {"cell_id", "status_code"})):
                continue
            required = {"report": report_path.name, "e03": output["e03"],
                        "labels": output["labels"], "maps": output["maps"],
                        "e03_schema": output["e03_schema"],
                        "configuration": output["configuration"]}
            verified = _pointer_checks(root, run, required)
            if verified is False:
                continue
            return StageFiles(report_path.resolve(), csv_path.resolve(), maps.resolve())
        except (OSError, ValueError, TypeError, KeyError, BadZipFile):
            continue
    return None


def plan_processing(experiment: Experiment, workspace: Path | str = ".") -> ProcessingPlan:
    profiles = normalize_profiles(dict(experiment.stage_profiles))
    # Falha cedo quando combinacao direcional nao suportada por E02.
    b_cfg = profiles["e01b"]["feature_config"]
    c_cfg = profiles["e02"]["label_config"]
    if (c_cfg["axis_height_m"] is not None or
            c_cfg["max_transverse_north_pct"] is not None):
        if b_cfg["table_azimuth_deg"] != 90:
            raise ValueError("E02 direcional exige orientacao E01B 90 graus")
    terrains = []
    ids = set()
    for manifest in experiment.resolved_manifests(workspace):
        if not manifest.is_file():
            raise FileNotFoundError(f"Manifesto nao encontrado: {manifest}")
        info = read_json(manifest)
        dataset = info.get("dataset_id")
        artifact = info.get("selected_for_analysis")
        if not dataset or not isinstance(dataset, str) or dataset in ids:
            raise ValueError(f"dataset_id ausente ou duplicado: {dataset!r}")
        ids.add(dataset)
        items = info.get("artifacts", {})
        if not isinstance(items, dict) or artifact not in items:
            raise ValueError(f"Artefato invalido: {manifest}")
        mesh_sha = items[artifact].get("mesh_sha256")
        if not isinstance(mesh_sha, str) or len(mesh_sha) != 64:
            raise ValueError(f"Mesh SHA256 nao identificado em {manifest}")
        candidates_a = _find_as(manifest, info, profiles["e01a"])
        a = candidates_a[0] if candidates_a else None
        b = c = None
        # Prioriza cadeia completa; uma execucao antiga pode ser mais reutilizavel
        # que a E01A mais recente. Nao mistura hashes entre execucoes.
        for candidate_a in candidates_a:
            candidates_b = _find_bs(manifest, info, profiles["e01b"], candidate_a)
            if candidates_b and b is None:
                a, b = candidate_a, candidates_b[0]
            for candidate_b in candidates_b:
                candidate_c = _find_c(
                    manifest, info, profiles["e02"], candidate_a, candidate_b)
                if candidate_c is not None:
                    a, b, c = candidate_a, candidate_b, candidate_c
                    break
            if c is not None:
                break
        actions = tuple("reuse" if files else "process" for files in (a, b, c))
        terrains.append(TerrainPlan(manifest, dataset, artifact, mesh_sha, actions, a, b, c))
    if not terrains:
        raise ValueError("Adicione um ou mais manifestos")
    return ProcessingPlan(profiles, tuple(terrains))


def execute_processing(experiment: Experiment, planned: ProcessingPlan,
                       workspace: Path | str = ".",
                       progress: Callable[[str], None] | None = None,
                       *, render_plots: bool = True) -> ProcessingPlan:
    """Executa apenas etapas necessarias; confirma que o plano nao ficou obsoleto."""
    fresh = plan_processing(experiment, workspace)
    if fresh.as_dict() != planned.as_dict() or fresh.profiles != planned.profiles:
        raise ValueError("Plano obsoleto: refaca a verificacao antes de executar")
    emit = progress or (lambda message: None)
    profile = planned.profiles
    a_p, b_p, c_p = profile["e01a"], profile["e01b"], profile["e02"]
    # A publicacao da E01A em snapshots validos depende das figuras.
    # Mantemos render_plots=True para E01A independentemente da opcao E01B/E02.
    from .workflow import RunRequest, run_e01a
    from .features_workflow import FeatureRequest, run_e01b
    from .labels_workflow import LabelRequest, run_e02
    for row in planned.terrains:
        emit(f"[{row.dataset_id}] verificando E01A/E01B/E02")
        a, b, c = row.a, row.b, row.c
        if a is None:
            out_a = default_e01a_dir(row.manifest)
            out_a.mkdir(parents=True, exist_ok=True)
            request = RunRequest(
                row.manifest, out_a, ResolutionConfig(**a_p["config"]),
                a_p["mode"], a_p.get("fixed_h_m"), row.artifact)
            emit(f"[{row.dataset_id}] processando E01A")
            result = run_e01a(request, progress=emit, render_plots=True)
            if result.exit_code != 0:
                raise RuntimeError(f"{row.dataset_id}: E01A nao aprovou grade; "
                                   f"verifique os limites e o relatorio {result.report_path}")
            from .history import load_last_valid
            snapshot = load_last_valid(out_a, row.manifest, a_p["mode"])
            if snapshot is None:
                raise RuntimeError(f"{row.dataset_id}: snapshot E01A nao publicado")
            a = StageFiles(snapshot.report_path, snapshot.grid_path)
        else:
            emit(f"[{row.dataset_id}] reutilizando E01A")
        if b is None:
            emit(f"[{row.dataset_id}] processando E01B")
            request_b = FeatureRequest(
                row.manifest, a.report, a.data, default_e01b_dir(row.manifest),
                FeatureConfig(**b_p["feature_config"]), row.artifact)
            new_b = run_e01b(request_b, progress=emit, render_plots=render_plots)
            b = StageFiles(new_b.report_path, new_b.maps_path, new_b.csv_path)
        else:
            emit(f"[{row.dataset_id}] reutilizando E01B")
        if c is None:
            emit(f"[{row.dataset_id}] processando E02")
            request_c = LabelRequest(
                row.manifest, LabelConfig(**c_p["label_config"]),
                e01b_run=b.report.parent,
                e01a_report=a.report, e01a_grid=a.data)
            new_c = run_e02(request_c,
                            progress=lambda pct, message: emit(
                                f"[{row.dataset_id}] {pct}%: {message}"),
                            render_plots=render_plots)
            c = StageFiles(new_c.report_path, new_c.e03_path, new_c.maps_path)
        else:
            emit(f"[{row.dataset_id}] reutilizando E02")
    result = plan_processing(experiment, workspace)
    if any(action != "reuse" for row in result.terrains for action in row.actions):
        raise RuntimeError("Pos-processamento incompleto: cache nao foi validado para todos os terrenos")
    emit("Todas as etapas foram verificadas e/ou processadas.")
    return result
