"""Contrato estável entre o módulo TIN e futuros módulos IIC/OMO."""
import json
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from shapely.geometry import Polygon

from solar_terrain.mesh import TerrainMesh
from solar_terrain.clip import ClipBoundary
from solar_terrain.pipeline import process_mesh
from solar_terrain.dataset import (
    DatasetError, ARTIFACT_TYPES, export_dataset, read_manifest, load_dataset
)


def original(source_name="Serro.dae"):
    verts = np.array([[0, 0, 10], [10, 0, 20], [10, 10, 30], [0, 10, 20]],
                     dtype=float)
    mesh = TerrainMesh(verts, np.array([[0, 1, 2], [0, 2, 3]], dtype=int),
                       metadata={"source_name": source_name,
                                 "source_sha256": "source-checksum",
                                 "units_internal": "m",
                                 "interpreted_source_units": "m",
                                 "horizontal_crs": "EPSG:31983"})
    mesh.compute_attributes()
    return mesh


def boundary(offset=1):
    shape = Polygon([(offset, offset), (10-offset, offset),
                     (10-offset, 10-offset), (offset, 10-offset)])
    return ClipBoundary(shape, metadata={
        "source_name": "area.dxf",
        "source_sha256": f"boundary-{offset}",
        "interpreted_source_units": "m",
        "exterior_layers": ["LIMITE"],
        "exclusion_layers": [],
        "horizontal_crs": "EPSG:31983",
    })


def test_all_four_variants_and_active_selection(tmp_path):
    mesh = original()
    stages = [
        ("original", mesh),
        ("filtrado", process_mesh(mesh, max_edge_xy=15)),
        ("recortado", process_mesh(mesh, boundary=boundary())),
        ("filtrado.recortado",
         process_mesh(mesh, max_edge_xy=15, boundary=boundary())),
    ]
    for kind, current in stages:
        path = export_dataset(tmp_path, mesh, current)
        assert path.name == "Serro.manifest.json"
        doc = read_manifest(tmp_path / "Serro")
        assert doc["selected_for_analysis"] == kind
        assert kind in doc["artifacts"]
        npz = tmp_path / f"Serro.{kind}.npz"
        meta = tmp_path / f"Serro.{kind}.json"
        assert npz.is_file() and meta.is_file()
        restored = load_dataset(path)
        assert restored.n_faces == current.n_faces
        assert np.allclose(restored.vertices, current.vertices)
    assert set(read_manifest(path)["artifacts"]) == set(ARTIFACT_TYPES) - {"reconstruido"}
    assert load_dataset(tmp_path, artifact="original").n_faces == 2
    assert set(json.loads((tmp_path / "Serro.filtrado.recortado.json")
                          .read_text(encoding="utf-8"))["processing_history"][1]) >= {
        "operation", "boundary"}


def test_overwrite_same_type_instead_of_generating_versions(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=15))
    first = read_manifest(tmp_path / "Serro")
    first_digest = first["artifacts"]["filtrado"]["metadata_sha256"]
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=25))
    second = read_manifest(tmp_path / "Serro")
    assert second["artifacts"]["filtrado"]["metadata_sha256"] != first_digest
    assert second["artifacts"]["filtrado"]["processing"]["filter"]["max_edge_xy_m"] == 25
    assert len(list(tmp_path.glob("Serro.filtrado*.npz"))) == 1
    assert len(list(tmp_path.glob("*manifest.json"))) == 1
    assert len(second["artifacts"]) == 2


def test_changed_filter_invalidates_compound_but_not_simple_clip(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, process_mesh(mesh, boundary=boundary()))
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=15, boundary=boundary()))
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=25))
    manifest = read_manifest(tmp_path / "Serro")
    assert set(manifest["artifacts"]) == {"original", "filtrado", "recortado"}
    assert not (tmp_path / "Serro.filtrado.recortado.npz").exists()
    assert not (tmp_path / "Serro.filtrado.recortado.json").exists()


def test_changed_clip_invalidates_old_combined_variant(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=15, boundary=boundary()))
    export_dataset(tmp_path, mesh, process_mesh(mesh, boundary=boundary(2)))
    assert set(read_manifest(tmp_path / "Serro")["artifacts"]) == {
        "original", "recortado"}
    assert not (tmp_path / "Serro.filtrado.recortado.npz").exists()


def test_same_source_reexport_keeps_compatible_variants(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=15))
    export_dataset(tmp_path, mesh, process_mesh(mesh, boundary=boundary()))
    manifest = read_manifest(tmp_path / "Serro")
    assert set(manifest["artifacts"]) == {"original", "filtrado", "recortado"}


def test_change_of_original_replaces_artifacts(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, process_mesh(mesh, max_edge_xy=15))
    other = original()
    other.vertices[2, 2] += 4
    other.compute_attributes()
    export_dataset(tmp_path, other, other)
    assert set(read_manifest(tmp_path / "Serro")["artifacts"]) == {"original"}
    assert not (tmp_path / "Serro.filtrado.npz").exists()
    assert load_dataset(tmp_path / "Serro", artifact="original").vertices[2, 2] == 34


def test_integrity_checks_reject_modified_metadata(tmp_path):
    mesh = original()
    export_dataset(tmp_path, mesh, mesh)
    metadata = tmp_path / "Serro.original.json"
    metadata.write_text(metadata.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(DatasetError, match="corrompidos"):
        load_dataset(tmp_path / "Serro.manifest.json")


def test_existing_legacy_save_and_load_remain_supported(tmp_path):
    mesh = original()
    mesh.save(tmp_path)
    assert (tmp_path / "mesh.npz").exists()
    assert (tmp_path / "metadata.json").exists()
    assert TerrainMesh.load(tmp_path).n_faces == 2


def test_without_processing_only_original_is_written(tmp_path):
    mesh = original("Outra.dxf")
    export_dataset(tmp_path, mesh, mesh)
    assert sorted(x.name for x in tmp_path.iterdir()) == [
        "Outra.manifest.json", "Outra.original.json", "Outra.original.npz"]


def test_cli_export_creates_manifest(tmp_path):
    from solar_terrain.cli import main
    doc = ezdxf.new("R2010")
    doc.modelspace().add_3dface([
        (0, 0, 0), (10, 0, 0), (0, 10, 2)], dxfattribs={"layer": "TIN"})
    source = tmp_path / "teste.dxf"
    doc.saveas(source)
    target = tmp_path / "out"
    assert main([str(source), "--out", str(target)]) == 0
    manifest = read_manifest(target)
    assert manifest["dataset_id"] == "teste"
    assert manifest["selected_for_analysis"] == "original"
    assert load_dataset(target).n_faces == 1


def test_invalid_dataset_name_rejected(tmp_path):
    mesh = original(source_name="....dae")
    with pytest.raises(DatasetError, match="Nome de origem"):
        export_dataset(tmp_path, mesh, mesh)


def test_manifest_missing_selected_artifact_rejected(tmp_path):
    mesh = original()
    path = export_dataset(tmp_path, mesh, mesh)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["selected_for_analysis"] = "filtrado"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(DatasetError, match="Seleção ativa"):
        read_manifest(path)
