"""E03 — auditoria preliminar, somente leitura, sem prometer cache validado.

Procurar candidatos em runs antigos nao significa aprovar integridade:
a verificacao completa de hashes e dependencias antecedera a reutilizacao.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .e03_experiment import Experiment, STRATEGIES


def _hash(path: Path) -> str:
    dig = hashlib.sha256()
    with path.open("rb") as fd:
        for block in iter(lambda: fd.read(1024 * 1024), b""):
            dig.update(block)
    return dig.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"JSON nao representa objeto: {path}")
    return result


def _output_root(manifest: Path, workspace: Path) -> Path:
    for parent in manifest.parents:
        if parent.name.casefold() == "output" and parent.parent.name.casefold() == "data":
            return parent / "iic"
    return workspace / "data" / "output" / "iic"


def _candidate_paths(root: Path, stage: str) -> list[Path]:
    if stage == "e01a":
        direct = [root / "e01a_report.json"]
        snapshots = list(root.glob("modes/*/snapshots/*/e01a_report.json"))
        return direct + sorted(snapshots)
    return sorted((root / "runs").glob(f"*/{stage}_report.json"))


def _matching_candidates(
    stage: str, root: Path, expected: dict | None,
    dataset_id: str, artifact: str, manifest_hash: str,
) -> int:
    """Conta candidatos aparentes; hashes de toda a cadeia NAO verificados aqui."""
    if expected is None:
        return 0
    total = 0
    for path in _candidate_paths(root, stage):
        try:
            r = _read_object(path)
            provenance = r.get("provenance_sha256")
            recorded_manifest_hash = (
                provenance.get("manifest") if stage == "e02" and isinstance(provenance, dict)
                else r.get("manifest_sha256") if stage != "e02" else None
            )
            if (r.get("dataset_id") != dataset_id
                    or r.get("artifact") != artifact
                    or recorded_manifest_hash != manifest_hash):
                continue
            if stage == "e01a":
                if not r.get("selected_h_is_feasible") or not r.get("selected"):
                    continue
                if (r.get("mode") != expected["mode"] or r.get("config") != expected["config"]):
                    continue
                if expected["mode"] == "fixed" and (
                    r.get("fixed_h_m") != expected["fixed_h_m"]
                    or r["selected"].get("h_m") != expected["fixed_h_m"]
                ):
                    continue
                required = (path.parent / "e01a_regular_surface.npz",)
            elif stage == "e01b":
                if r.get("feature_config") != expected["feature_config"]:
                    continue
                required = (path.parent / "e01b_maps.npz", path.parent / "e01b_features.csv")
            else:
                config_path = path.parent / "e02_configuration.json"
                conf = _read_object(config_path)
                if conf.get("label_config") != expected["label_config"]:
                    continue
                required = (path.parent / "e02_e03_dataset.csv",
                            path.parent / "e02_e03_schema.json",
                            path.parent / "e02_labels.csv")
            if all(f.is_file() for f in required):
                total += 1
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return total


def inspect(experiment: Experiment, workspace: Path | str = ".") -> dict:
    """Retorna catalogo e elegibilidade INICIAL; sem treinar nem processar dados."""
    root = Path(workspace).resolve()
    results = []
    seen_sources = set()
    duplicates = []
    for manifest in experiment.resolved_manifests(root):
        item: dict[str, Any] = {"manifest": str(manifest), "status": "error"}
        try:
            if not manifest.is_file():
                raise FileNotFoundError("Manifesto nao encontrado")
            doc = _read_object(manifest)
            dataset_id = doc.get("dataset_id")
            selected = doc.get("selected_for_analysis")
            artifacts = doc.get("artifacts")
            source_hash = doc.get("source_sha256")
            if (not isinstance(dataset_id, str) or not dataset_id
                    or not isinstance(source_hash, str) or len(source_hash) != 64
                    or not isinstance(artifacts, dict) or selected not in artifacts):
                raise ValueError("Manifesto sem identificacao, fonte ou artefato valido")
            if source_hash in seen_sources:
                duplicates.append(dataset_id)
            seen_sources.add(source_hash)
            item.update({"status": "inspected", "dataset_id": dataset_id,
                         "artifact": selected, "source_sha256": source_hash,
                         "manifest_sha256": _hash(manifest)})
            data_root = _output_root(manifest, root) / dataset_id
            stages = {}
            for stage in ("e01a", "e01b", "e02"):
                cfg = experiment.stage_profiles.get(stage)
                candidates = _matching_candidates(
                    stage, data_root / stage, cfg, dataset_id, selected, item["manifest_sha256"])
                stages[stage] = {
                    "state": ("profile_missing" if cfg is None else
                              "candidate_unverified" if candidates else "processing_required_or_missing"),
                    "candidates": candidates,
                }
            item["stages"] = stages
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            item["error"] = str(exc)
        results.append(item)
    usable = sum(item["status"] == "inspected" for item in results)
    unique = len(seen_sources)
    # Os metadados de classe e particao so poderao ser confirmados apos E02.
    modes = {
        "between": {"eligible": unique >= 2, "status": "pending_class_audit" if unique >= 2
                    else "requires_two_independent_terrains"},
        "spatial": {"eligible": usable >= 1, "status": "pending_class_and_geometry_audit"
                    if usable else "requires_one_terrain"},
        "grown": {"eligible": usable >= 1, "status": "pending_class_and_geometry_audit"
                  if usable else "requires_one_terrain"},
        "random": {"eligible": usable >= 1, "status": "diagnostic_only" if usable
                   else "requires_one_terrain"},
    }
    return {"schema": "solar_iic/e03_preflight/1.0",
            "requested_strategies": list(experiment.strategies),
            "datasets": results, "independent_sources": unique,
            "duplicate_source_datasets": duplicates,
            "strategies": {name: modes[name] for name in STRATEGIES
                           if name in experiment.strategies},
            "note": ("Apenas triagem: candidatos nao podem ser reutilizados sem verificacao "
                     "dos hashes E01A/E01B/E02, parametros e artefatos vinculados. "
                     "Nenhuma divisao, treinamento ou reprocessamento foi executado.")}
