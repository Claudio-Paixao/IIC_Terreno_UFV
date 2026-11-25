"""Contratos E03: sem interface Tkinter, com I/O somente leitura na triagem."""
import hashlib
import json
from pathlib import Path

import pytest

from solar_iic.e03_experiment import (
    SCHEMA, Experiment, SpatialSettings, load_experiment, save_experiment,
)
from solar_iic.e03_preflight import inspect


def _manifest(tmp_path: Path, name: str, source: str):
    folder = tmp_path / "data" / "output" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.manifest.json"
    path.write_text(json.dumps({
        "schema_version": "1.0", "dataset_id": name,
        "source_sha256": source, "selected_for_analysis": "original",
        "artifacts": {"original": {"mesh_sha256": "a" * 64}}
    }), encoding="utf-8")
    return path


def test_default_profile_starts_without_training_params():
    a = Experiment()
    assert a.strategies == ("between", "spatial", "random")
    assert a.stage_profiles == {}
    assert a.spatial.buffer_m is None


def test_add_remove_and_portable_paths(tmp_path):
    a = _manifest(tmp_path, "Areal", "1" * 64)
    b = _manifest(tmp_path, "Serro", "2" * 64)
    exp = Experiment().with_added_manifest(a, tmp_path)
    exp = exp.with_added_manifest(a, tmp_path)
    exp = exp.with_added_manifest(a.relative_to(tmp_path), tmp_path)
    assert len(exp.manifests) == 1
    exp = exp.with_added_manifest(b, tmp_path)
    assert exp.resolved_manifests(tmp_path) == (a.resolve(), b.resolve())
    assert len(exp.without_indices({0}).manifests) == 1


def test_roundtrip_and_atomic_save(tmp_path):
    a = _manifest(tmp_path, "Areal", "1" * 64)
    exp = Experiment(strategies=("spatial", "random"),
                     spatial=SpatialSettings(25.0, 9.0, 3), seed=12,
                     stage_profiles={"e01b": {"feature_config": {"table_length_m": 16.0}}}
                     ).with_added_manifest(a, tmp_path)
    path = tmp_path / "plan.json"
    save_experiment(exp, path)
    assert load_experiment(path) == exp
    assert not list(tmp_path.glob(".e03_*.tmp"))


@pytest.mark.parametrize("invalid", [
    {"schema": "incorrect"}, {"schema": SCHEMA, "strategies": ["between", "between"]},
    {"schema": SCHEMA, "strategies": ["unknown"]},
    {"schema": SCHEMA, "spatial": {"folds": 1}},
    {"schema": SCHEMA, "spatial": {"buffer_m": -1}},
    {"schema": SCHEMA, "stage_profiles": {"e02": {"label_config": {"max_rmse_m": float("nan")}}}},
    {"schema": SCHEMA, "unknown_field": 1},
    {"schema": SCHEMA, "stage_profiles": {"e01a": {"mode": "fixed", "config": {}}}},
])
def test_invalid_configuration_rejected(invalid):
    with pytest.raises((TypeError, ValueError)):
        Experiment.from_dict(invalid)


def test_preflight_with_three_independent_sources(tmp_path):
    paths = [_manifest(tmp_path, name, str(i) * 64)
             for i, name in enumerate(("Areal", "Serro", "Palmeiras"), start=1)]
    exp = Experiment(strategies=("between", "spatial", "random"))
    for path in paths:
        exp = exp.with_added_manifest(path, tmp_path)
    result = inspect(exp, tmp_path)
    assert result["independent_sources"] == 3
    assert all(x["status"] == "inspected" for x in result["datasets"])
    assert result["strategies"]["between"]["eligible"]
    assert result["strategies"]["spatial"]["eligible"]
    assert result["strategies"]["random"]["status"] == "diagnostic_only"
    assert all(x["stages"]["e02"]["state"] == "profile_missing" for x in result["datasets"])


def test_one_terrain_not_between_and_two_versions_are_not_independent(tmp_path):
    a = _manifest(tmp_path, "Areal", "1"*64)
    b = _manifest(tmp_path, "Areal_reconstruido", "1"*64)
    exp = Experiment().with_added_manifest(a, tmp_path).with_added_manifest(b, tmp_path)
    r = inspect(exp, tmp_path)
    assert r["independent_sources"] == 1
    assert r["duplicate_source_datasets"] == ["Areal_reconstruido"]
    assert not r["strategies"]["between"]["eligible"]
    assert r["strategies"]["spatial"]["eligible"]


def test_preflight_wrong_manifest_and_missing_path(tmp_path):
    bad = tmp_path / "bad.manifest.json"
    bad.write_text('{"dataset_id":"bad"}', encoding="utf-8")
    missing = tmp_path / "missing.manifest.json"
    exp = Experiment((str(bad), str(missing)))
    r = inspect(exp, tmp_path)
    assert len(r["datasets"]) == 2
    assert all(item["status"] == "error" for item in r["datasets"])


def test_candidate_is_not_mistaken_for_verified_cache(tmp_path):
    path = _manifest(tmp_path, "Areal", "1"*64)
    manifest_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    out = tmp_path / "data" / "output" / "iic" / "Areal" / "e01b" / "runs" / "old"
    out.mkdir(parents=True)
    (out / "e01b_report.json").write_text(json.dumps({
        "schema": "e01b/1.0", "dataset_id": "Areal", "artifact": "original",
        "manifest_sha256": manifest_sha,
        "feature_config": {"table_length_m": 16}
    }), encoding="utf-8")
    (out / "e01b_maps.npz").write_bytes(b"placeholder")
    (out / "e01b_features.csv").write_text("placeholder")
    exp = Experiment(stage_profiles={"e01b": {"feature_config": {"table_length_m": 16}}}
                     ).with_added_manifest(path, tmp_path)
    state = inspect(exp, tmp_path)["datasets"][0]["stages"]["e01b"]
    assert state == {"state": "candidate_unverified", "candidates": 1}
    assert inspect(Experiment().with_added_manifest(path, tmp_path), tmp_path
                   )["datasets"][0]["stages"]["e01b"]["state"] == "profile_missing"


def test_e02_candidate_uses_nested_manifest_provenance(tmp_path):
    path = _manifest(tmp_path, "Areal", "7"*64)
    msha = hashlib.sha256(path.read_bytes()).hexdigest()
    root = tmp_path / "data" / "output" / "iic" / "Areal" / "e02" / "runs" / "old"
    root.mkdir(parents=True)
    (root / "e02_report.json").write_text(json.dumps({
        "dataset_id": "Areal", "artifact": "original",
        "provenance_sha256": {"manifest": msha}
    }), encoding="utf-8")
    (root / "e02_configuration.json").write_text(json.dumps({
        "label_config": {"max_longitudinal_pct": 7.0}
    }), encoding="utf-8")
    for name in ("e02_e03_dataset.csv", "e02_e03_schema.json", "e02_labels.csv"):
        (root / name).write_text("placeholder", encoding="utf-8")
    exp = Experiment(stage_profiles={"e02": {"label_config": {
        "max_longitudinal_pct": 7.0
    }}}).with_added_manifest(path, tmp_path)
    status = inspect(exp, tmp_path)["datasets"][0]["stages"]["e02"]
    assert status["state"] == "candidate_unverified"



def test_example_project_reads_three_real_manifests_when_available():
    root = Path(__file__).resolve().parents[1]
    sample = root / "config" / "e03" / "areal_serro_palmeiras.example.json"
    if not sample.is_file():
        pytest.skip("Exemplo nao instalado")
    exp = load_experiment(sample)
    expected = ("Areal", "Serro", "Palmeiras")
    assert len(exp.manifests) == len(expected)
    for path in exp.resolved_manifests(root):
        if not path.is_file():
            pytest.skip("Manifestos reais nao disponiveis no ambiente")
    audit = inspect(exp, root)
    assert [d["dataset_id"] for d in audit["datasets"]] == list(expected)
    assert all(d["status"] == "inspected" for d in audit["datasets"])
    assert audit["strategies"]["between"]["eligible"]
    assert audit["strategies"]["random"]["status"] == "diagnostic_only"
