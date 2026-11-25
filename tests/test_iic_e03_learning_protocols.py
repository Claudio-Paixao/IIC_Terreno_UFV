"""E03.4: testes de integridade, fuga espacial e snapshots reproduziveis."""
from dataclasses import replace
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from solar_iic.e03_experiment import Experiment, SpatialSettings
from solar_iic.e03_learning import (
    LearningBase, P1, P2, P3_EXTRA, SETS, load_learning_base,
    rule_activity, unweighted_terrain_mean, validate_sets,
)
from solar_iic.e03_pipeline import ProcessingPlan, StageFiles, TerrainPlan
from solar_iic.e03_protocols import create_protocols, support_extents
from solar_iic.e03_runs import prepare_run, inspect_run
from solar_iic.e03_validation import SpatialSamples
from solar_iic.features import FeatureConfig


def synthetic(tmp_path: Path, *, terrains=5, barrier=False):
    arrays = {k: [] for k in ("dataset", "source_group", "row", "col", "cell_id",
                             "x_m", "y_m", "label")}
    plans = []
    nx, ny = 18, 12
    for ti in range(terrains):
        grid = tmp_path / f"grid{ti}.npz"
        np.savez_compressed(grid, h_m=np.array(1.),
                            valid_cells=np.ones((ny, nx), dtype=bool))
        manifest = tmp_path / f"t{ti}.manifest.json"
        manifest.write_text(json.dumps({"source_sha256": f"sha_{ti}"}), encoding="utf-8")
        plans.append(TerrainPlan(manifest, f"T{ti}", "original", "a"*64,
                                 ("reuse",)*3, a=StageFiles(tmp_path/"report.json", grid)))
        for row in range(ny):
            for col in range(nx):
                if barrier and col == 9:
                    continue
                for key, value in {
                    "dataset": ti, "source_group": f"sha_{ti}", "row": row,
                    "col": col, "cell_id": row*nx+col,
                    "x_m": col+.5, "y_m": row+.5,
                    "label": (row+col)%2,
                }.items():
                    arrays[key].append(value)
    samples = SpatialSamples(
        dataset=np.asarray(arrays["dataset"], dtype=np.int64),
        source_group=np.asarray(arrays["source_group"], dtype=object),
        row=np.asarray(arrays["row"], dtype=np.int64),
        col=np.asarray(arrays["col"], dtype=np.int64),
        cell_id=np.asarray(arrays["cell_id"], dtype=np.int64),
        x_m=np.asarray(arrays["x_m"], dtype=float),
        y_m=np.asarray(arrays["y_m"], dtype=float),
        label=np.asarray(arrays["label"], dtype=np.int64),
        dataset_paths=(), input_hashes=(),
    )
    profiles = {"e01b": {"feature_config": FeatureConfig(
        2., 2., far_length_factor=2., far_width_factor=2.).as_dict()}}
    plan = ProcessingPlan(profiles, tuple(plans))
    value = np.arange(len(samples)*22, dtype=float).reshape(-1, 22)
    base = LearningBase(samples, value, SETS["P3"], SETS,
                        tuple({"dataset_id": f"T{i}"} for i in range(terrains)),
                        tuple({"dataset_id": f"T{i}"} for i in range(terrains)), .1)
    return plan, base


def experiment(*strategies, **kwargs):
    return Experiment(strategies=strategies, spatial=SpatialSettings(**kwargs), seed=42)


def test_predictor_sets_cardinality_and_rule_modes():
    assert (len(P1), len(P2), len(SETS["P3"])) == (9, 14, 22)
    schema = {
        "schema": "e02_e03_dataset/1.0",
        "e01b_minimal_predictors": list(P2),
        "experiment_B_indirect_predictors": list(P1),
        "direct_rule_metrics": ["s4_plane_roughness_rmse_m", *P3_EXTRA],
        "all_exported_predictors": list(SETS["P3"]),
        "metadata_not_predictors": ["cell_id", "row", "col"],
        "target": "label_binary",
    }
    assert validate_sets([schema])["P3"] == SETS["P3"]
    assert not rule_activity({"max_rmse_m": 1., "axis_height_m": None})[
        "s4_panel_min_clearance_m"]
    assert rule_activity({"max_rmse_m": 1., "axis_height_m": .9})[
        "s4_panel_min_clearance_m"]
    schema["all_exported_predictors"].append("status_code")
    # Uma coluna adicional de metadados nao e' incluida automaticamente.
    assert validate_sets([schema])["P1"] == P1
    schema["direct_rule_metrics"].remove("s4_panel_min_clearance_m")
    with pytest.raises(ValueError, match="Metricas diretas"):
        validate_sets([schema])


def test_loto_five_sources_automatic_and_immutable(tmp_path):
    plan, base = synthetic(tmp_path)
    a = create_protocols(experiment("between"), plan, base)["between"]
    assert len(a) == 5
    for i, fold in enumerate(a):
        assert set(base.samples.dataset[fold.test]) == {i}
        assert i not in set(base.samples.dataset[fold.train])
        assert len(fold.excluded) == 0
        assert fold.summary(base.samples.label)["trainable_binary"]


@pytest.mark.parametrize("orientation", ["x", "y", "grid"])
def test_regular_blocks_no_overlap_of_predictor_support(tmp_path, orientation):
    plan, base = synthetic(tmp_path, terrains=1)
    folds = create_protocols(
        experiment("spatial", orientation=orientation, folds=3,
                   block_width_m=3., block_height_m=3., buffer_m=1.),
        plan, base)["spatial"]
    assert len(folds) >= 3
    for f in folds:
        assert set(f.train).isdisjoint(f.test)
        assert set(f.train).isdisjoint(f.excluded)
        assert set(f.test).isdisjoint(f.excluded)
        assert len(f.train)+len(f.test)+len(f.excluded) == len(base.samples)
        dx, dy = f.details["effective_dx_m"], f.details["effective_dy_m"]
        if len(f.train):
            xtrain, ytrain = base.samples.x_m[f.train], base.samples.y_m[f.train]
            xtest, ytest = base.samples.x_m[f.test], base.samples.y_m[f.test]
            # Oraculo de pares, independente da implementacao por integral image.
            for tx, ty in zip(xtest, ytest):
                assert not np.any((np.abs(xtrain-tx) <= dx+1e-9)
                                  & (np.abs(ytrain-ty) <= dy+1e-9))


def test_grown_regions_repeatable_connected_and_borders(tmp_path):
    plan, base = synthetic(tmp_path, terrains=2)
    exp = experiment("grown", repeats=4, region_fraction=.18, buffer_m=1.)
    first = create_protocols(exp, plan, base)["grown"]
    second = create_protocols(exp, plan, base)["grown"]
    assert len(first) == 8
    for a, b in zip(first, second):
        assert np.array_equal(a.test, b.test)
        assert set(a.train).isdisjoint(a.test)
        coords = set(zip(base.samples.row[a.test], base.samples.col[a.test]))
        visited = {next(iter(coords))}
        while True:
            nxt = visited | {(r+dr, c+dc) for r, c in visited
                              for dr, dc in ((1,0),(-1,0),(0,1),(0,-1))
                              if (r+dr,c+dc) in coords}
            if nxt == visited:
                break
            visited = nxt
        assert visited == coords


def test_grown_region_physical_area_target(tmp_path):
    plan, base = synthetic(tmp_path, terrains=1)
    exp = experiment("grown", repeats=2, region_fraction=.1, region_area_m2=12.2)
    folds = create_protocols(exp, plan, base)["grown"]
    assert len(folds) == 2
    assert all(f.details["target_n"] == 13 for f in folds)
    assert all(f.details["requested_area_m2"] == 12.2 for f in folds)
    assert all(f.details["achieved_area_m2"] == 13. for f in folds)


def test_unreachable_grown_area_not_silently_discarded(tmp_path):
    plan, base = synthetic(tmp_path, terrains=1, barrier=True)
    folds = create_protocols(
        experiment("grown", repeats=2, region_fraction=.75),
        plan, base)["grown"]
    assert len(folds) == 2
    assert all(f.summary(base.samples.label)["notes"] == [
        "grown_region_target_unreachable"] or
        "grown_region_target_unreachable" in f.summary(base.samples.label)["notes"]
        for f in folds)
    assert all(len(f.test) < f.details["target_n"] for f in folds)


def test_single_class_test_kept_and_macro_mean_is_unweighted(tmp_path):
    plan, base = synthetic(tmp_path, terrains=2)
    labels = base.samples.label.copy()
    labels[base.samples.dataset == 1] = 1
    base = replace(base, samples=replace(base.samples, label=labels))
    folds = create_protocols(experiment("between"), plan, base)["between"]
    assert len(folds) == 2
    status = folds[1].summary(labels)
    assert status["trainable_binary"] is True
    assert status["two_class_test_metrics_defined"] is False
    assert "test_single_class_some_metrics_undefined" in status["notes"]
    assert unweighted_terrain_mean({"T0": 0., "T1": 1.}) == .5
    assert unweighted_terrain_mean({"T0": .8, "T1": None}) is None


def test_base_loads_e02_schema_and_detects_corrupted_cell_index(tmp_path):
    nx, ny = 3, 3
    manifest = tmp_path/"T.manifest.json"
    manifest.write_text(json.dumps({"source_sha256": "b"*64}), encoding="utf-8")
    grid = tmp_path/"grid.npz"
    np.savez_compressed(grid, valid_cells=np.ones((ny,nx), dtype=bool),
                        h_m=np.array(1.), x_origin_m=np.array(10.),
                        y_origin_m=np.array(20.))
    run = tmp_path/"e02"/"runs"/"1"
    run.mkdir(parents=True)
    cols = ["dataset_id","scenario_id","cell_id","row","col",
            "x_center_m","y_center_m",*SETS["P3"],"label_binary"]
    path = run/"e02_e03_dataset.csv"
    def write(bad=False):
        with path.open("w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(cols)
            for row in range(ny):
                for col in range(nx):
                    w.writerow(["T","scenario",row*nx+col+(1 if bad else 0),
                                row,col,10.5+col,20.5+row,
                                *([.5]*22), (row+col)%2])
    write()
    e02_maps = run/"e02_maps.npz"
    label_map = np.fromfunction(lambda row, col: (row + col) % 2,
                                (ny, nx), dtype=int).astype(np.int8)
    np.savez_compressed(e02_maps, status_code=label_map,
                        failure_mask=np.zeros((ny, nx), dtype=np.uint8),
                        missing_mask=np.zeros((ny, nx), dtype=np.uint8))
    schema = {
        "schema":"e02_e03_dataset/1.0", "records_labeled":nx*ny,
        "e01b_minimal_predictors":list(P2),
        "experiment_B_indirect_predictors":list(P1),
        "direct_rule_metrics":["s4_plane_roughness_rmse_m",*P3_EXTRA],
        "all_exported_predictors":list(SETS["P3"]),
        "metadata_not_predictors":["dataset_id","scenario_id","cell_id"],
        "target":"label_binary",
    }
    (run/"e02_e03_schema.json").write_text(json.dumps(schema))
    (run/"e02_report.json").write_text(json.dumps({
        "schema":"e02/1.0", "dataset_id":"T", "scenario_id":"scenario",
        "evaluable_count":9, "classification_rule":"legacy_absolute_transverse",
        "counts":{"unfavorable":5, "favorable":4, "outside":0, "not_evaluable":0},
    }))
    (tmp_path/"e01b_report.json").write_text(json.dumps({
        "schema":"e01b/1.0", "dataset_id":"T"
    }))
    # O auditor publica hashes de TODA a cadeia, inclusive no fixture sintetico.
    (tmp_path/"e01a.json").write_text("{}", encoding="utf-8")
    np.savez_compressed(tmp_path/"b.npz", feature_valid=np.ones((ny, nx), dtype=bool))
    terrain = TerrainPlan(manifest,"T","original","a"*64,("reuse",)*3,
        a=StageFiles(tmp_path/"e01a.json",grid),
        b=StageFiles(tmp_path/"e01b_report.json",tmp_path/"b.npz"),
        c=StageFiles(run/"e02_report.json",path,e02_maps))
    plan = ProcessingPlan({"e02":{"label_config":{"max_rmse_m":1.}}},
                          (terrain,))
    base = load_learning_base(plan)
    assert len(base.samples) == 9 and base.values.shape == (9,22)
    assert base.audit[0]["class_counts_0_1"] == [5,4]
    corrupted_status = label_map.copy()
    corrupted_status[0, 0], corrupted_status[0, 1] = (
        corrupted_status[0, 1], corrupted_status[0, 0])
    np.savez_compressed(e02_maps, status_code=corrupted_status,
                        failure_mask=np.zeros((ny, nx), dtype=np.uint8),
                        missing_mask=np.zeros((ny, nx), dtype=np.uint8))
    with pytest.raises(ValueError, match="rotulo CSV"):
        load_learning_base(plan)
    np.savez_compressed(e02_maps, status_code=label_map,
                        failure_mask=np.zeros((ny, nx), dtype=np.uint8),
                        missing_mask=np.zeros((ny, nx), dtype=np.uint8))
    write(bad=True)
    with pytest.raises(ValueError, match="cell_id"):
        load_learning_base(plan)


def test_snapshot_checksums_and_indices_reject_tampering(tmp_path, monkeypatch):
    from solar_iic import e03_runs
    plan, base = synthetic(tmp_path, terrains=2)
    monkeypatch.setattr(e03_runs, "plan_processing", lambda *_: plan)
    monkeypatch.setattr(e03_runs, "load_learning_base", lambda *_args, **_kwargs: base)
    exp = experiment("between", "grown", repeats=2, region_fraction=.1)
    out = prepare_run(exp, tmp_path, tmp_path/"runs")
    assert out["n_partitions"] == 6
    saved = inspect_run(out["run"])
    assert saved["n_samples"] == len(base.samples)
    path = Path(out["run"])/"splits.npz"
    path.write_bytes(path.read_bytes()+b"tamper")
    with pytest.raises(ValueError, match="Hash"):
        inspect_run(out["run"])


def test_settings_roundtrip_extended_and_invalid_cases():
    spatial = SpatialSettings(8., 3., 4, "y", 5., 7., .3, 6)
    exp = Experiment(spatial=spatial, strategies=("spatial","grown"))
    assert Experiment.from_dict(exp.as_dict()) == exp
    with pytest.raises(ValueError, match="orientation"):
        SpatialSettings(orientation="diagonal")
    with pytest.raises(ValueError, match="region_fraction"):
        SpatialSettings(region_fraction=1.)
    with pytest.raises(ValueError, match="repeats"):
        SpatialSettings(repeats=0)
    with pytest.raises(ValueError, match="region_area_m2"):
        SpatialSettings(region_area_m2=-2.)
