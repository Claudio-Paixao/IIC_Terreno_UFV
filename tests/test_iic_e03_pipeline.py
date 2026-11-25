"""E03 selective pipeline: synthetic versioned artifacts and invalidation tests."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from solar_iic.e03_experiment import Experiment
from solar_iic.e03_profiles import normalize_profiles
from solar_iic.e03_pipeline import (
    plan_processing, execute_processing, file_sha256, ALGORITHM_A, ALGORITHM_B,
)
from solar_iic.features import FeatureConfig
from solar_iic.labels import LabelConfig
from solar_iic.resolution import ResolutionConfig


def profiles():
    return {
        "e01a": {"mode": "fixed", "fixed_h_m": 1.,
                 "config": asdict(ResolutionConfig(.5, 5., .1, .2, .3))},
        "e01b": {"feature_config": FeatureConfig(16., 4.).as_dict()},
        "e02": {"label_config": LabelConfig(7., 5., max_rmse_m=.1).as_dict()},
    }


def terrain(tmp_path, name="Areal"):
    manifest = tmp_path / "data" / "output" / name / f"{name}.manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": "1.0", "dataset_id": name, "source_sha256": "2"*64,
        "selected_for_analysis": "original",
        "artifacts": {"original": {"mesh_sha256": "a"*64}}
    }), encoding="utf-8")
    exp = Experiment(stage_profiles=profiles()).with_added_manifest(manifest, tmp_path)
    return manifest, exp


def create_a(tmp_path, manifest, profile):
    name = json.loads(manifest.read_text())["dataset_id"]
    out = tmp_path / "data" / "output" / "iic" / name / "e01a" / "modes" / "fixed" / "snapshots" / "0001"
    out.mkdir(parents=True, exist_ok=True)
    a = out / "e01a_report.json"
    grid = out / "e01a_regular_surface.npz"
    np.savez_compressed(grid, h_m=np.array(1.),
                        z_nodes_m=np.ones((3, 3)), valid_cells=np.ones((2, 2)),
                        component_nodes=np.ones((3, 3)), active_area_m2=np.ones((2, 2)),
                        cell_class=np.ones((2, 2)), x_origin_m=np.array(0.),
                        y_origin_m=np.array(0.))
    a.write_text(json.dumps({
        "algorithm": ALGORITHM_A, "dataset_id": name,
        "artifact": "original", "manifest_sha256": file_sha256(manifest),
        "mode": "fixed", "fixed_h_m": 1.,
        "config": profile["config"], "selected_h_is_feasible": True,
        "selected": {"h_m": 1.}
    }), encoding="utf-8")
    return a, grid


def create_b(tmp_path, manifest, profile, a):
    name = json.loads(manifest.read_text())["dataset_id"]
    out = tmp_path / "data" / "output" / "iic" / name / "e01b" / "runs" / "0001"
    out.mkdir(parents=True, exist_ok=True)
    report = out / "e01b_report.json"
    maps = out / "e01b_maps.npz"
    table = out / "e01b_features.csv"
    np.savez_compressed(maps,
                        feature_valid=np.ones((2, 2)), s4_plane_roughness_rmse_m=np.ones((2, 2)),
                        s4_plane_gx_mpm=np.ones((2, 2)), s4_plane_gy_mpm=np.ones((2, 2)))
    table.write_text("cell_id,row,col\n0,0,0\n", encoding="utf-8")
    report.write_text(json.dumps({
        "schema": "e01b/1.0", "dataset_id": name, "artifact": "original",
        "manifest_sha256": file_sha256(manifest), "tin_mesh_sha256": "a"*64,
        "feature_config": profile["feature_config"],
        "s4_s5_integration_method": ALGORITHM_B,
        "e01a_report_sha256": file_sha256(a[0]), "e01a_grid_sha256": file_sha256(a[1]),
        "output_files": {"maps": maps.name, "table": table.name}
    }), encoding="utf-8")
    return report, maps, table


def create_c(tmp_path, manifest, profile, a, b):
    name = json.loads(manifest.read_text())["dataset_id"]
    out = tmp_path / "data" / "output" / "iic" / name / "e02" / "runs" / "0001"
    out.mkdir(parents=True, exist_ok=True)
    report = out / "e02_report.json"
    maps = out / "e02_maps.npz"
    table = out / "e02_e03_dataset.csv"
    labels = out / "e02_labels.csv"
    schema = out / "e02_e03_schema.json"
    configuration = out / "e02_configuration.json"
    np.savez_compressed(maps,
                        status_code=np.ones((2, 2)), failure_mask=np.zeros((2, 2)),
                        missing_mask=np.zeros((2, 2)))
    table.write_text("cell_id,row,col,label_binary\n0,0,0,1\n", encoding="utf-8")
    labels.write_text("cell_id,status_code\n0,1\n", encoding="utf-8")
    schema.write_text("{}", encoding="utf-8")
    configuration.write_text(json.dumps({
        "label_config": profile["label_config"],
        "feature_config": json.loads(b[0].read_text())["feature_config"]
    }), encoding="utf-8")
    report.write_text(json.dumps({
        "schema": "e02/1.0", "dataset_id": name, "artifact": "original",
        "e01b_integration_method": ALGORITHM_B,
        "provenance_sha256": {
            "manifest": file_sha256(manifest),
            "e01a_report": file_sha256(a[0]), "e01a_grid": file_sha256(a[1]),
            "e01b_report": file_sha256(b[0]), "e01b_maps": file_sha256(b[1]),
            "tin_mesh": "a"*64
        },
        "output_files": {"e03": table.name, "labels": labels.name,
                         "maps": maps.name, "e03_schema": schema.name,
                         "configuration": configuration.name}
    }), encoding="utf-8")
    return report, maps, table


def test_plan_initial_then_full_reuse_then_invalidation(tmp_path):
    manifest, exp = terrain(tmp_path)
    assert [row.actions for row in plan_processing(exp, tmp_path).terrains] == [
        ("process", "process", "process")]
    p = normalize_profiles(profiles())
    a = create_a(tmp_path, manifest, p["e01a"])
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "process", "process")
    b = create_b(tmp_path, manifest, p["e01b"], a)
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "reuse", "process")
    c = create_c(tmp_path, manifest, p["e02"], a, b)
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "reuse", "reuse")
    # No recalculo nem escrita quando todas as etapas estao presentes.
    before = (file_sha256(a[0]), file_sha256(b[0]), file_sha256(c[0]))
    done = execute_processing(exp, plan_processing(exp, tmp_path), tmp_path)
    assert done.terrains[0].actions == ("reuse", "reuse", "reuse")
    assert before == (file_sha256(a[0]), file_sha256(b[0]), file_sha256(c[0]))
    # Corromper mapa E02 invalida apenas E02.
    c[1].write_bytes(b"not npz")
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "reuse", "process")
    # Corromper E01B invalida E01B e E02.
    b[1].write_bytes(b"bad")
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "process", "process")
    # Alteracao no manifesto invalida a cadeia.
    data = json.loads(manifest.read_text())
    data["source_sha256"] = "8" * 64
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("process", "process", "process")


def test_older_valid_history_reused_when_latest_different(tmp_path):
    m, exp = terrain(tmp_path)
    a = create_a(tmp_path, m, profiles()["e01a"])
    b = create_b(tmp_path, m, profiles()["e01b"], a)
    create_c(tmp_path, m, profiles()["e02"], a, b)
    root = b[0].parent.parent.parent
    later = root / "runs" / "9999"
    later.mkdir()
    (later / "e01b_report.json").write_text(json.dumps({
        "schema": "e01b/1.0", "feature_config": {"table_length_m": 1000}
    }), encoding="utf-8")
    assert plan_processing(exp, tmp_path).terrains[0].actions == ("reuse", "reuse", "reuse")


def test_wrong_profile_prevents_processing(tmp_path):
    m, exp = terrain(tmp_path)
    broken = Experiment(exp.manifests, exp.strategies, exp.spatial, exp.seed,
                        {"e01a": profiles()["e01a"]})
    with pytest.raises(ValueError, match="tres perfis"):
        plan_processing(broken, tmp_path)


def test_no_terrain_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="manifestos"):
        plan_processing(Experiment(stage_profiles=profiles()), tmp_path)


def test_stale_plan_detected_before_work(tmp_path):
    manifest, exp = terrain(tmp_path)
    old = plan_processing(exp, tmp_path)
    create_a(tmp_path, manifest, profiles()["e01a"])
    with pytest.raises(ValueError, match="obsoleto"):
        execute_processing(exp, old, tmp_path)



def test_full_provenance_chain_preferred_to_newer_e01a(tmp_path):
    import shutil

    manifest, exp = terrain(tmp_path)
    a = create_a(tmp_path, manifest, profiles()["e01a"])
    b = create_b(tmp_path, manifest, profiles()["e01b"], a)
    create_c(tmp_path, manifest, profiles()["e02"], a, b)
    newer = a[0].parent.parent / "9999"
    newer.mkdir()
    shutil.copy2(a[1], newer / a[1].name)
    updated = json.loads(a[0].read_text())
    updated["run_utc"] = "2099-01-01T00:00:00Z"
    (newer / a[0].name).write_text(json.dumps(updated), encoding="utf-8")
    selected = plan_processing(exp, tmp_path).terrains[0]
    assert selected.actions == ("reuse", "reuse", "reuse")
    assert selected.a.report.resolve() == a[0].resolve()



def test_real_orchestration_e01a_e01b_e02_and_selective_rerun(tmp_path):
    """Integra as tres APIs reais com uma TIN pequena, sem alterar modulos antigos."""
    from solar_terrain.dataset import export_dataset
    from solar_terrain.mesh import TerrainMesh

    mesh = TerrainMesh(
        np.array([[0., 0., 0.], [20., 0., 1.], [20., 20., 2.], [0., 20., 1.]]),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=int),
        metadata={"units_internal": "m", "source_name": "e03_pipeline_synthetic.dxf",
                  "source_sha256": "synthetic-e03"})
    mesh.compute_attributes()
    manifest = export_dataset(
        tmp_path / "data" / "output" / "e03_pipeline_synthetic", mesh, mesh)
    cfg_a = ResolutionConfig(
        min_h_m=.4, max_h_m=2.5, max_rmse_m=.5, max_p99_m=.5,
        max_abs_error_m=.6, min_coverage=.25, min_component_coverage=.25,
        sample_count=300, max_cells=3000, initial_probes=5, max_evaluations=20)
    profiles_real = {
        "e01a": {"mode": "fixed", "fixed_h_m": 1., "config": asdict(cfg_a)},
        "e01b": {"feature_config": FeatureConfig(
            table_length_m=4., table_width_m=3.).as_dict()},
        "e02": {"label_config": LabelConfig(10., 10., max_abs_residual_m=.05).as_dict()}
    }
    exp = Experiment(stage_profiles=profiles_real).with_added_manifest(manifest, tmp_path)
    planned = plan_processing(exp, tmp_path)
    assert planned.terrains[0].actions == ("process", "process", "process")
    first = execute_processing(exp, planned, tmp_path, render_plots=False)
    assert first.terrains[0].actions == ("reuse", "reuse", "reuse")
    assert first.terrains[0].a.data.is_file()
    assert first.terrains[0].b.data.is_file()
    assert first.terrains[0].c.data.is_file()
    # Uma segunda execucao identica deve apenas ler historicos.
    a_report = file_sha256(first.terrains[0].a.report)
    b_report = file_sha256(first.terrains[0].b.report)
    c_report = file_sha256(first.terrains[0].c.report)
    second = execute_processing(exp, first, tmp_path, render_plots=False)
    assert (file_sha256(second.terrains[0].a.report),
            file_sha256(second.terrains[0].b.report),
            file_sha256(second.terrains[0].c.report)) == (a_report,b_report,c_report)
    # Apenas alteracoes no criterio de E02 nao regeneram E01A e E01B.
    changed = dict(profiles_real)
    changed["e02"] = {"label_config": LabelConfig(
        10.,10.,max_abs_residual_m=.02).as_dict()}
    exp2 = Experiment(exp.manifests, exp.strategies, exp.spatial, exp.seed, changed)
    third_plan = plan_processing(exp2, tmp_path)
    assert third_plan.terrains[0].actions == ("reuse", "reuse", "process")
    third = execute_processing(exp2, third_plan, tmp_path, render_plots=False)
    assert third.terrains[0].actions == ("reuse", "reuse", "reuse")
