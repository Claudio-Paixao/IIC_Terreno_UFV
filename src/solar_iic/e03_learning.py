"""E03.4: base auditavel de aprendizado, sem ajuste de modelos.

Reutiliza a cadeia E01A/E01B/E02 selecionada pelo plano. Os conjuntos P1/P2/P3
sao conferidos contra o esquema real de cada execucao E02, nunca inferidos
apenas de nomes parecidos. Metadados espaciais nao integram X.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from .e03_pipeline import ProcessingPlan, file_sha256, read_json
from .e03_validation import SpatialSamples, load_samples
from .features import MINIMAL_PREDICTORS

P1 = tuple(name for name in MINIMAL_PREDICTORS if not name.startswith("s4_"))
P2 = tuple(MINIMAL_PREDICTORS)
# Conferido adicionalmente com e02_e03_schema.json em cada execucao.
P3_EXTRA = (
    "s4_grade_length_abs_pct", "s4_grade_width_abs_pct",
    "s4_grade_north_signed_pct", "s4_ground_north_angle_deg",
    "s4_table_relative_north_angle_deg", "s4_plane_max_abs_residual_m",
    "s4_panel_min_clearance_m", "s4_axis_height_required_no_contact_m",
)
SETS = {"P1": P1, "P2": P2, "P3": P2 + P3_EXTRA}
FORBIDDEN = frozenset({
    "dataset_id", "scenario_id", "component_id", "cell_id", "row", "col",
    "x_center_m", "y_center_m", "x_m", "y_m", "label_binary",
    "status_code", "failure_mask", "missing_mask", "failure_reasons",
    "missing_reasons", "s4_angle_diagnostic_mask",
})


@dataclass(frozen=True)
class LearningBase:
    samples: SpatialSamples
    values: np.ndarray
    columns: tuple[str, ...]
    feature_sets: dict[str, tuple[str, ...]]
    audit: tuple[dict, ...]
    fingerprints: tuple[dict, ...]
    preparation_s: float

    def predictors(self, name: str) -> np.ndarray:
        if name not in self.feature_sets:
            raise KeyError(f"Conjunto desconhecido: {name}")
        positions = [self.columns.index(x) for x in self.feature_sets[name]]
        return self.values[:, positions]


def validate_sets(schemas: list[dict]) -> dict[str, tuple[str, ...]]:
    """Confirma cardinalidade e proveniencia sem aceitar atributo de saida."""
    if len(P1) != 9 or len(P2) != 14 or len(SETS["P3"]) != 22:
        raise ValueError("Cardinalidade dos conjuntos P1/P2/P3 inesperada")
    if len(set(SETS["P3"])) != 22:
        raise ValueError("P3 contem atributos duplicados")
    for name, cols in SETS.items():
        if any(col in FORBIDDEN or not col.startswith(("s1_", "s2_", "s3_", "s4_", "s5_"))
               for col in cols):
            raise ValueError(f"Preditor inadequado em {name}")
    for schema in schemas:
        if schema.get("schema") != "e02_e03_dataset/1.0":
            raise ValueError("Esquema E02/E03 desconhecido")
        if tuple(schema.get("e01b_minimal_predictors", ())) != P2:
            raise ValueError("Preditores E01B divergem dos atributos minimos registrados")
        if tuple(schema.get("experiment_B_indirect_predictors", ())) != P1:
            raise ValueError("P1 diverge do esquema E02")
        if set(schema.get("direct_rule_metrics", ())) != set(P3_EXTRA) | {
            "s4_plane_roughness_rmse_m"
        }:
            raise ValueError("Metricas diretas E02 nao correspondem a P3")
        available = schema.get("all_exported_predictors", ())
        if len(available) != len(set(available)):
            raise ValueError("Esquema E02 contem preditores repetidos")
        if not set(SETS["P3"]).issubset(available):
            raise ValueError("E02 nao exportou todas as colunas P3")
        if set(SETS["P3"]) & set(schema.get("metadata_not_predictors", ())):
            raise ValueError("Preditor foi marcado como metadado no esquema E02")
        if schema.get("target") != "label_binary":
            raise ValueError("Alvo E02 desconhecido")
    return dict(SETS)


def rule_activity(label_config: dict) -> dict[str, bool]:
    """Distingue variaveis de corte efetivo de medidas intermediarias/diagnosticas."""
    directional = (label_config.get("axis_height_m") is not None
                   or label_config.get("max_transverse_north_pct") is not None)
    clearance = label_config.get("axis_height_m") is not None
    return {
        "s4_grade_length_abs_pct": True,
        "s4_grade_width_abs_pct": not directional,
        "s4_grade_north_signed_pct": False,
        "s4_ground_north_angle_deg": False,
        "s4_table_relative_north_angle_deg": directional and not clearance,
        "s4_plane_roughness_rmse_m": label_config.get("max_rmse_m") is not None,
        "s4_plane_max_abs_residual_m": label_config.get("max_abs_residual_m") is not None,
        "s4_panel_min_clearance_m": clearance,
        "s4_axis_height_required_no_contact_m": False,
    }


def _number(value: str, column: str) -> float:
    if value == "":
        return float("nan")
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Valor nao numerico em {column}: {value!r}") from None
    if not np.isfinite(result):
        raise ValueError(f"Valor nao finito declarado em {column}")
    return result


def load_learning_base(
    plan: ProcessingPlan, progress: Callable[[int, int, str], None] | None = None,
) -> LearningBase:
    """Verifica proveniencia, chaves, coordenadas, esquema, classes e ausencias.

    Nao preenche ausencias: imputacao e padronizacao devem pertencer ao pipeline
    treinado exclusivamente sobre os indices train de cada particao.
    """
    started = perf_counter()
    samples = load_samples(plan)
    schemas = []
    records = []
    audits = []
    fingerprints = []
    label_cfg = plan.profiles.get("e02", {}).get("label_config", {})
    total_terrains = len(plan.terrains)
    for ti, terrain in enumerate(plan.terrains):
        if terrain.a is None or terrain.b is None or terrain.c is None:
            raise ValueError(f"{terrain.dataset_id}: cadeia E01A/B/E02 incompleta")
        if terrain.actions != ("reuse", "reuse", "reuse"):
            raise ValueError(f"{terrain.dataset_id}: finalize E01A/B/E02 antes da base")
        schema_path = terrain.c.report.parent / "e02_e03_schema.json"
        if not schema_path.is_file():
            raise FileNotFoundError(f"Esquema E02 ausente: {schema_path}")
        schema = read_json(schema_path)
        schemas.append(schema)
        sets = validate_sets(schemas)
        e02_report = read_json(terrain.c.report)
        e01b_report = read_json(terrain.b.report)
        if (e02_report.get("schema") != "e02/1.0"
                or e01b_report.get("schema") != "e01b/1.0"
                or e02_report.get("dataset_id") != terrain.dataset_id
                or e01b_report.get("dataset_id") != terrain.dataset_id
                or e02_report.get("evaluable_count") != schema.get("records_labeled")):
            raise ValueError(f"{terrain.dataset_id}: metadados de execucao inconsistentes")
        with np.load(terrain.a.data, allow_pickle=False) as grid:
            ny, nx = grid["valid_cells"].shape
            valid_grid = np.asarray(grid["valid_cells"], dtype=bool)
            h = float(grid["h_m"])
            x0 = float(grid["x_origin_m"])
            y0 = float(grid["y_origin_m"])
        if terrain.c.aux is None or not terrain.c.aux.is_file():
            raise ValueError(f"{terrain.dataset_id}: mapa de estados E02 ausente")
        with np.load(terrain.c.aux, allow_pickle=False) as maps:
            if not {"status_code", "failure_mask", "missing_mask"}.issubset(maps.files):
                raise ValueError(f"{terrain.dataset_id}: NPZ E02 incompleto")
            status = np.asarray(maps["status_code"])
            failure = np.asarray(maps["failure_mask"])
            missing = np.asarray(maps["missing_mask"])
        if (status.shape != (ny, nx) or failure.shape != status.shape
                or missing.shape != status.shape
                or not np.all(np.isin(status, (-2, -1, 0, 1)))
                or np.any((status >= 0) & ~valid_grid)):
            raise ValueError(f"{terrain.dataset_id}: estados E02 inconsistentes com a grade")
        with np.load(terrain.b.data, allow_pickle=False) as features:
            if "feature_valid" not in features.files:
                raise ValueError(f"{terrain.dataset_id}: suporte E01B ausente")
            feature_valid = np.asarray(features["feature_valid"])
        if (feature_valid.shape != status.shape
                or not np.array_equal(feature_valid.astype(bool), valid_grid)):
            raise ValueError(f"{terrain.dataset_id}: suporte E01B diverge da grade E01A")
        counts_reported = e02_report.get("counts", {})
        for state, key in ((-2, "outside"), (-1, "not_evaluable"),
                           (0, "unfavorable"), (1, "favorable")):
            if int(np.count_nonzero(status == state)) != counts_reported.get(key):
                raise ValueError(f"{terrain.dataset_id}: contagem E02 divergente: {key}")
        expected = ("dataset_id", "scenario_id", "cell_id", "row", "col",
                    "x_center_m", "y_center_m", "label_binary") + sets["P3"]
        values = []
        base_offset = int(np.count_nonzero(samples.dataset < ti))
        class_counts = [0, 0]
        seen = set()
        with terrain.c.data.open("r", encoding="utf-8-sig", newline="") as fd:
            reader = csv.DictReader(fd)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"{terrain.dataset_id}: colunas CSV ausentes ou duplicadas")
            if not set(expected).issubset(reader.fieldnames):
                raise ValueError(f"{terrain.dataset_id}: colunas obrigatorias E03 ausentes")
            if set(schema["all_exported_predictors"]) - set(reader.fieldnames):
                raise ValueError(f"{terrain.dataset_id}: CSV diverge do esquema")
            for local_index, rec in enumerate(reader):
                try:
                    rid, row, col = (int(rec[n]) for n in ("cell_id", "row", "col"))
                    label = int(rec["label_binary"])
                except (ValueError, TypeError):
                    raise ValueError(f"{terrain.dataset_id}: indice ou rotulo invalido") from None
                if rec["dataset_id"] != terrain.dataset_id or rec["scenario_id"] != e02_report["scenario_id"]:
                    raise ValueError(f"{terrain.dataset_id}: origem/cenario da linha divergente")
                if label not in (0, 1) or not (0 <= row < ny and 0 <= col < nx):
                    raise ValueError(f"{terrain.dataset_id}: classe ou celula invalida")
                if int(status[row, col]) != label:
                    raise ValueError(f"{terrain.dataset_id}: rotulo CSV nao corresponde ao mapa E02")
                if rid != row * nx + col or rid in seen:
                    raise ValueError(f"{terrain.dataset_id}: cell_id duplicado ou desalinhado")
                seen.add(rid)
                for axis, real, origin, index in (
                    ("x_center_m", rec["x_center_m"], x0, col),
                    ("y_center_m", rec["y_center_m"], y0, row),
                ):
                    coord = _number(real, axis)
                    if not np.isclose(coord, origin + (index + .5)*h,
                                      atol=max(1e-7, 1e-9*abs(coord)), rtol=0):
                        raise ValueError(f"{terrain.dataset_id}: coordenada {axis} incoerente")
                vals = [_number(rec[n], n) for n in sets["P3"]]
                values.append(vals)
                class_counts[label] += 1
                global_index = base_offset + local_index
                if (global_index >= len(samples)
                        or samples.dataset[global_index] != ti
                        or samples.cell_id[global_index] != rid
                        or samples.label[global_index] != label):
                    raise ValueError(f"{terrain.dataset_id}: indices espaciais nao correspondem ao CSV")
                if progress and local_index % 25000 == 0:
                    progress(ti, total_terrains, f"{terrain.dataset_id}: {local_index} celulas auditadas")
        if len(values) != schema["records_labeled"] or len(values) != e02_report["evaluable_count"]:
            raise ValueError(f"{terrain.dataset_id}: numero de linhas difere do registro E02")
        if not values:
            raise ValueError(f"{terrain.dataset_id}: nenhuma celula avaliavel; terreno nao pode ser omitido")
        counts = e02_report["counts"]
        if class_counts != [counts["unfavorable"], counts["favorable"]]:
            raise ValueError(f"{terrain.dataset_id}: contagens de classes divergentes")
        matrix = np.asarray(values, dtype=np.float64).reshape(-1, 22)
        records.append(matrix)
        audits.append({
            "dataset_id": terrain.dataset_id,
            "n": len(matrix), "class_counts_0_1": class_counts,
            "missing_by_feature": {
                name: int(np.count_nonzero(~np.isfinite(matrix[:, i])))
                for i, name in enumerate(sets["P3"])
            },
            "e02_classification_rule": e02_report.get("classification_rule"),
            "rule_activity": rule_activity(label_cfg),
            "grid_h_m": h, "grid_shape": [ny, nx],
        })
        hashes = {"manifest_sha256": file_sha256(terrain.manifest)}
        for key, path in (
            ("e01a_report_sha256", terrain.a.report), ("e01a_grid_sha256", terrain.a.data),
            ("e01b_report_sha256", terrain.b.report), ("e01b_maps_sha256", terrain.b.data),
            ("e02_report_sha256", terrain.c.report),
            ("e02_maps_sha256", terrain.c.aux),
            ("e02_schema_sha256", schema_path),
            ("e02_dataset_sha256", terrain.c.data),
        ):
            hashes[key] = file_sha256(path)
        fingerprints.append({"dataset_id": terrain.dataset_id, **hashes,
                             "source_sha256": read_json(terrain.manifest)["source_sha256"]})
        if progress:
            progress(ti + 1, total_terrains, f"{terrain.dataset_id}: auditoria concluida")
    return LearningBase(samples=samples, values=np.concatenate(records),
                        columns=SETS["P3"], feature_sets=sets,
                        audit=tuple(audits), fingerprints=tuple(fingerprints),
                        preparation_s=perf_counter() - started)


def unweighted_terrain_mean(values: dict[str, float | None]) -> float | None:
    """Media macro entre terrenos: nunca substitui uma metrica indefinida por zero."""
    if not values or any(v is None or not np.isfinite(v) for v in values.values()):
        return None
    return float(np.mean(list(values.values())))
