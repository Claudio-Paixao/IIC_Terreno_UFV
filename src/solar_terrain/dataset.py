"""Conjunto padronizado de TINs: um artefato por etapa e manifesto JSON.

A última exportação de cada etapa substitui a anterior. O manifesto relaciona
apenas os arquivos atuais, sem criar histórico de versões de execução.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from .mesh import TerrainMesh


ARTIFACT_TYPES = ("original", "filtrado", "recortado", "filtrado.recortado", "reconstruido")
_OPERATIONS = {"filter_long_edges_xy": "filter", "clip_polygon_xy": "clip"}


class DatasetError(ValueError):
    """Falha na organização ou integridade de um conjunto TIN."""


def _dataset_id(mesh: TerrainMesh) -> str:
    source = mesh.metadata.get("source_name")
    if not isinstance(source, str) or not source.strip():
        raise DatasetError("A TIN não informa source_name; não é possível identificar o conjunto")
    basename = source.replace("\\", "/").rsplit("/", 1)[-1]
    if basename.startswith("."):
        raise DatasetError("Nome de origem incompatível com a padronização de arquivos")
    basename = basename.rsplit(".", 1)[0] if "." in basename else basename
    name = re.sub(r"[^\w.-]+", "_", basename, flags=re.UNICODE).strip("._ ")
    if not name or name.upper() in {
        "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }:
        raise DatasetError("Nome de origem incompatível com a padronização de arquivos")
    return name


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint(original: TerrainMesh) -> str:
    """Assinatura dos dados métricos e das opções efetivas de importação."""
    digest = hashlib.sha256()
    for array in (original.vertices, original.faces):
        canonical = np.ascontiguousarray(array)
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(str(canonical.shape).encode("ascii"))
        digest.update(canonical.tobytes())
    identity = {
        "source_name": original.metadata.get("source_name"),
        "source_sha256": original.metadata.get("source_sha256"),
        "units_internal": original.metadata.get("units_internal", "m"),
        "interpreted_source_units": original.metadata.get("interpreted_source_units"),
        "source_layer": original.metadata.get("source_layer"),
        "horizontal_crs": original.metadata.get("horizontal_crs"),
        "unit_scale_to_m": original.metadata.get("unit_scale_to_m"),
    }
    digest.update(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def _processing(mesh: TerrainMesh) -> tuple[str, dict]:
    operations = mesh.metadata.get("processing_history", [])
    names = [x.get("operation") for x in operations]
    if any(op not in ("filter_long_edges_xy", "resolve_overlaps_xy",
                      "clip_polygon_xy", "reconstruct_surface_xy") for op in names):
        raise DatasetError(f"Sequência de processamento não suportada: {names}")
    if (names.count("filter_long_edges_xy") > 1 or
            names.count("resolve_overlaps_xy") > 1 or
            names.count("clip_polygon_xy") > 1 or
            names.count("reconstruct_surface_xy") > 1):
        raise DatasetError(f"Operações duplicadas não suportadas: {names}")
    if "clip_polygon_xy" in names and names[-1] != "clip_polygon_xy":
        raise DatasetError("O recorte deve ocorrer após os filtros")
    if ("filter_long_edges_xy" in names and "resolve_overlaps_xy" in names and
            names.index("filter_long_edges_xy") > names.index("resolve_overlaps_xy")):
        raise DatasetError("O filtro de arestas deve anteceder o de sobreposições")
    has_filter = any(op in names for op in ("filter_long_edges_xy","resolve_overlaps_xy"))
    has_clip = "clip_polygon_xy" in names
    has_reconstruction = "reconstruct_surface_xy" in names
    if has_reconstruction and names[-1] != "reconstruct_surface_xy":
        raise DatasetError("Reconstrução precisa ocorrer após as demais operações")
    kind = ("reconstruido" if has_reconstruction else
            "filtrado.recortado" if has_filter and has_clip else
            "filtrado" if has_filter else "recortado" if has_clip else "original")
    parameters = {}
    for op in operations:
        if op["operation"] == "filter_long_edges_xy":
            parameters.setdefault("filter", {})["max_edge_xy_m"] = float(op["threshold_m"])
        elif op["operation"] == "resolve_overlaps_xy":
            parameters.setdefault("filter", {})["overlap_xy"] = {
                "policy": op["policy"],
                "max_removed_fraction": float(op["max_removed_fraction"]),
                "max_domain_loss_fraction": float(op["max_domain_loss_fraction"]),
            }
        elif op["operation"] == "reconstruct_surface_xy":
            parameters["reconstruction"] = {
                "algorithm": op["algorithm"],
                "domain_mode": op["domain_mode"],
                "fill_source_holes": op["fill_source_holes"],
                "z_conflict_count": op["z_conflict_count"],
                "interpolated_vertices": op["interpolated_vertices"],
                "boundary_metadata": op.get("boundary_metadata"),
            }
        elif op["operation"] == "clip_polygon_xy":
            boundary = op.get("boundary", {})
            parameters["clip"] = {
                "source_sha256": boundary.get("source_sha256"),
                "source_name": boundary.get("source_name"),
                "exterior_layers": boundary.get("exterior_layers"),
                "exclusion_layers": boundary.get("exclusion_layers"),
                "units": boundary.get("interpreted_source_units"),
                "horizontal_crs": boundary.get("horizontal_crs"),
            }
    return kind, parameters

def _paths(folder: Path, dataset_id: str, kind: str) -> tuple[Path, Path]:
    if kind not in ARTIFACT_TYPES:
        raise DatasetError(f"Tipo de artefato inválido: {kind}")
    name = f"{dataset_id}.{kind}"
    return folder / (name + ".npz"), folder / (name + ".json")


def _record(folder: Path, dataset_id: str, kind: str,
            mesh: TerrainMesh, settings: dict) -> dict:
    mesh_file, meta_file = _paths(folder, dataset_id, kind)
    return {
        "mesh": mesh_file.name,
        "metadata": meta_file.name,
        "mesh_sha256": _file_sha256(mesh_file),
        "metadata_sha256": _file_sha256(meta_file),
        "processing": deepcopy(settings),
        "vertices": mesh.n_vertices,
        "triangles": mesh.n_faces,
        "area_xy_m2": float(mesh.metadata["validation"]["area_xy_total_m2"]),
    }


def _files_match(folder: Path, item: dict, dataset_id: str, kind: str) -> bool:
    expected_mesh, expected_meta = _paths(folder, dataset_id, kind)
    try:
        return (
            item["mesh"] == expected_mesh.name
            and item["metadata"] == expected_meta.name
            and _file_sha256(expected_mesh) == item["mesh_sha256"]
            and _file_sha256(expected_meta) == item["metadata_sha256"]
        )
    except (OSError, KeyError, TypeError):
        return False


def _manifest_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() == ".json":
        return p
    if p.is_dir():
        own = p / f"{p.name}.manifest.json"
        if own.is_file():
            return own
        matching = list(p.glob("*.manifest.json"))
        if len(matching) == 1:
            return matching[0]
        raise DatasetError("Diretório não contém manifesto único: selecione o arquivo .manifest.json")
    return p.parent / (p.name + ".manifest.json")


def read_manifest(path: str | Path) -> dict:
    """Lê e valida a estrutura, sem executar código ou seguir caminhos externos."""
    name = _manifest_path(path)
    try:
        result = json.loads(name.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Manifesto ausente ou inválido: {name}") from exc
    root = result.get("dataset_id")
    if result.get("schema_version") != "1.0" or not isinstance(root, str):
        raise DatasetError("Versão do manifesto incompatível")
    if root != re.sub(r"[^\w.-]+", "_", root, flags=re.UNICODE).strip("._ ") or not root:
        raise DatasetError("Identificador de conjunto inválido no manifesto")
    items = result.get("artifacts")
    if not isinstance(items, dict) or any(k not in ARTIFACT_TYPES for k in items):
        raise DatasetError("Tipos de artefato inválidos no manifesto")
    if result.get("selected_for_analysis") not in items:
        raise DatasetError("Seleção ativa não corresponde a um artefato do manifesto")
    return result


def load_dataset(path: str | Path, *, artifact: str | None = None) -> TerrainMesh:
    """Carrega a versão ativa ou uma versão explícita, verificando hashes."""
    manifest_path = _manifest_path(path)
    manifest = read_manifest(manifest_path)
    kind = artifact or manifest["selected_for_analysis"]
    if kind not in manifest["artifacts"]:
        raise DatasetError(f"Artefato indisponível no conjunto: {kind}")
    folder = manifest_path.parent
    item = manifest["artifacts"][kind]
    root = manifest["dataset_id"]
    if not _files_match(folder, item, root, kind):
        raise DatasetError(f"Arquivos ausentes, alterados ou corrompidos: {kind}")
    mesh = TerrainMesh.load(folder, stem=f"{root}.{kind}")
    if mesh.n_faces != item["triangles"] or mesh.n_vertices != item["vertices"]:
        raise DatasetError("Geometria incompatível com o manifesto")
    return mesh


def export_dataset(folder: str | Path, original: TerrainMesh,
                   current: TerrainMesh) -> Path:
    """Exporta a origem e a etapa ativa, sobrescrevendo nomes estáveis.

    Se mudarem os parâmetros de filtragem ou recorte, as variantes antigas
    dependentes dessa operação são despublicadas e seus arquivos eliminados.
    Uma mudança na origem invalida todas as variantes anteriores.
    """
    if original.metadata.get("processing_history"):
        raise DatasetError("O parâmetro original deve ser a TIN importada sem processamento")
    root = _dataset_id(original)
    if current.metadata.get("source_name") != original.metadata.get("source_name"):
        raise DatasetError("TIN processada e original não pertencem à mesma origem")
    if original.metadata.get("units_internal", "m") != "m":
        raise DatasetError("Os arquivos do conjunto devem possuir coordenadas em metros")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_file = folder / f"{root}.manifest.json"
    fingerprint = _source_fingerprint(original)
    kind, settings = _processing(current)
    if kind != "reconstruido":
        # Não publicar uma malha original/filtrada como selecionada para
        # análise se o próprio domínio já contém lacunas ou faces sobrepostas.
        # O artefato original PODE coexistir no manifesto reconstruído,
        # apenas como entrada auditável, jamais como superfície aprovada.
        from .pipeline import diagnose_surface
        diagnosis=diagnose_surface(current)
        operations=current.metadata.get("processing_history",[])
        explicit_exclusions=any(
            op.get("operation")=="clip_polygon_xy" and
            op.get("boundary",{}).get("exclusion_layers")
            for op in operations)
        # Buracos declarados pelo DXF de limites são admissíveis. O recorte
        # do módulo é validado contra o domínio de entrada; outros buracos
        # desconhecidos exigem reconstrução ou limite confiável.
        if (diagnosis["xy_overlap_pairs"] or
                (diagnosis["inferred_source_interior_holes"] and
                 not explicit_exclusions)):
            raise DatasetError(
                "TIN selecionada possui sobreposições XY ou vazios interiores "
                "sem exclusão declarada. Reconstrua antes de gerar o manifesto.")
    else:
        validation=current.metadata.get("reconstruction_validation",{})
        if validation.get("status")!="valid_geometry":
            raise DatasetError("Reconstrução não possui validação geométrica aprovada")

    existing = None
    if manifest_file.exists():
        existing = read_manifest(manifest_file)
        if existing["dataset_id"] != root:
            raise DatasetError("Manifesto existente pertence a outro conjunto")
    old_items = deepcopy(existing.get("artifacts", {})) if existing else {}
    same_source = bool(existing and existing.get("source_fingerprint") == fingerprint)
    items = deepcopy(old_items) if same_source else {}

    # Eliminar entradas fisicamente ausentes ou alteradas.
    for variant in list(items):
        if not _files_match(folder, items[variant], root, variant):
            del items[variant]

    # Manter apenas resultados compatíveis com os parâmetros da execução atual.
    for variant, old in list(items.items()):
        if variant in ("original", kind):
            continue
        previous = old.get("processing", {})
        common = previous.keys() & settings.keys()
        if any(previous[key] != settings[key] for key in common):
            del items[variant]

    # Salvar a origem uma vez por conjunto; regravar se for nova ou alterada.
    if "original" not in items:
        original.save(folder, stem=f"{root}.original")
        items["original"] = _record(folder, root, "original", original, {})
    if kind != "original":
        current.save(folder, stem=f"{root}.{kind}")
        items[kind] = _record(folder, root, kind, current, settings)

    manifest = {
        "schema_version": "1.0",
        "dataset_id": root,
        "source_file": original.metadata["source_name"],
        "source_sha256": original.metadata.get("source_sha256"),
        "source_fingerprint": fingerprint,
        "units_internal": "m",
        "horizontal_crs": original.metadata.get("horizontal_crs"),
        "selected_for_analysis": kind,
        "artifacts": items,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Atualizar o índice somente depois da gravação dos pares NPZ/JSON.
    temp_file = manifest_file.with_name(manifest_file.name + ".tmp")
    temp_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    os.replace(temp_file, manifest_file)

    # Remover somente caminhos padronizados anteriormente registrados.
    for obsolete in old_items:
        if obsolete not in items:
            for path in _paths(folder, root, obsolete):
                if path.is_file():
                    path.unlink()
    return manifest_file
