from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pytest

from solar_iic.e03_experiment import Experiment, SpatialSettings
from solar_iic.e03_pipeline import ProcessingPlan, StageFiles, TerrainPlan
from solar_iic.e03_validation import SpatialSamples, make_partitions, diagnose_partitions
from solar_iic.features import FeatureConfig


def samples_and_plan(tmp_path, *, terrain_count=2, n=180):
    datasets, sources, xs, ys, ids, rows, cols, labels = [], [], [], [], [], [], [], []
    terrains = []
    for ti in range(terrain_count):
        grid = tmp_path / f"grid{ti}.npz"
        np.savez_compressed(grid, h_m=np.array(1.0))
        a = StageFiles(tmp_path / f"report{ti}.json", grid)
        manifest = tmp_path / f"terr{ti}.manifest.json"
        manifest.write_text(json.dumps({"source_sha256": f"source_{ti}"}), encoding="utf-8")
        terrains.append(TerrainPlan(manifest,
                                    f"Terreno{ti}", "original", "f"*64,
                                    ("reuse","reuse","reuse"), a=a))
        for col in range(n):
            datasets.append(ti)
            sources.append(f"source_{ti}")
            xs.append(float(col))
            ys.append(float(ti*100))
            ids.append(col)
            rows.append(0)
            cols.append(col)
            labels.append(col%2)
    data = SpatialSamples(
        dataset=np.array(datasets, dtype=np.int64),
        source_group=np.array(sources, dtype=object),
        row=np.array(rows), col=np.array(cols), cell_id=np.array(ids),
        x_m=np.array(xs), y_m=np.array(ys), label=np.array(labels),
        dataset_paths=tuple(), input_hashes=tuple())
    profiles = {"e01b": {"feature_config": FeatureConfig(
        2., 2., far_length_factor=2., far_width_factor=2.).as_dict()}}
    return data, ProcessingPlan(profiles, tuple(terrains))


def test_between_leave_one_terrain_out(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=3)
    exp = Experiment(strategies=("between",))
    folds = make_partitions(exp, plan, data)["between"]
    assert len(folds) == 3
    for fold in folds:
        assert not np.intersect1d(fold.train,fold.test).size
        assert len(np.unique(data.source_group[fold.test])) == 1
        assert not np.any(np.isin(data.source_group[fold.train],data.source_group[fold.test]))


def test_random_stratified_reproducible_and_leaky_baseline(tmp_path):
    data, plan = samples_and_plan(tmp_path)
    exp = Experiment(strategies=("random",), seed=99,
                     spatial=SpatialSettings(folds=4))
    left = make_partitions(exp, plan, data)["random"]
    right = make_partitions(exp, plan, data)["random"]
    assert all(np.array_equal(a.test,b.test) for a,b in zip(left,right))
    assert all(a.embargo_m == 0 for a in left)
    assert all(a.summary(data.label)["test_classes"][0] > 0 for a in left)


def test_spatial_stripes_have_heldout_block_and_embargo(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=2)
    exp = Experiment(strategies=("spatial",),
                     spatial=SpatialSettings(block_size_m=10.,buffer_m=3.,folds=3))
    folds = make_partitions(exp, plan, data)["spatial"]
    assert len(folds) == 6
    for f in folds:
        assert f.embargo_m == 5.0  # S3 padrao de 5 celulas supera S5 (4 m)
        assert len(f.excluded) > 0
        assert not np.intersect1d(f.train, f.test).size
        assert not np.intersect1d(f.excluded, f.test).size
        assert not np.intersect1d(f.excluded, f.train).size
        assert np.all(np.abs(data.x_m[f.train, None] -
                             data.x_m[None, f.test]) > f.embargo_m)
        assert len(np.unique(data.dataset[f.train])) == 1


def test_spatial_buffer_larger_than_s5_is_used(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=1)
    exp = Experiment(strategies=("spatial",),
                     spatial=SpatialSettings(block_size_m=8.,buffer_m=20.,folds=2))
    folds = make_partitions(exp, plan, data)["spatial"]
    assert all(f.embargo_m == 20 for f in folds)


def test_spatial_reports_impossible_splits(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=1, n=10)
    exp = Experiment(strategies=("spatial",),
                     spatial=SpatialSettings(block_size_m=20.,folds=5))
    with pytest.raises(ValueError, match="colunas de blocos"):
        make_partitions(exp, plan, data)


def test_between_requires_two_independent_sources(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=1)
    with pytest.raises(ValueError, match="duas ou mais"):
        make_partitions(Experiment(strategies=("between",)),plan,data)


def test_spatial_requires_train_and_test_both_classes(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=1)
    labels = np.zeros(len(data.label), dtype=int)
    data = SpatialSamples(data.dataset, data.source_group, data.row, data.col,
                          data.cell_id, data.x_m, data.y_m, labels, (), ())
    with pytest.raises(ValueError, match="ambas as classes"):
        make_partitions(Experiment(strategies=("spatial",),
                                   spatial=SpatialSettings(block_size_m=10.,folds=3)),
                        plan, data)



def test_missing_class_heldout_terrain_has_named_diagnostic_without_hiding_other_strategies(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=3)
    label = data.label.copy()
    label[data.dataset == 2] = 1
    data = replace(data, label=label)
    exp = Experiment(strategies=("between", "spatial", "random"),
                     spatial=SpatialSettings(block_size_m=10.0, buffer_m=5.0, folds=3))
    report = diagnose_partitions(exp, plan, data)
    assert len(report["datasets"]) == 3
    assert report["datasets"][2]["dataset_id"] == "Terreno2"
    assert report["datasets"][2]["class_0_unfavorable"] == 0
    assert report["datasets"][2]["class_1_favorable"] == 180
    between = report["strategies"]["between"]
    assert between["status"] == "blocked"
    assert "Terreno2" in between["reason"]
    assert "teste: classe 0=0" in between["reason"]
    assert len(between["holdout_audit"]) == 3
    assert between["holdout_audit"][-1]["test_terrain"] == "Terreno2"
    assert not between["holdout_audit"][-1]["valid"]
    assert report["strategies"]["random"]["status"] == "valid"
    assert report["strategies"]["spatial"]["status"] == "blocked"
    with pytest.raises(ValueError, match="Terreno2"):
        make_partitions(Experiment(strategies=("between",)), plan, data)


def test_valid_between_report_preserves_input_terrain_order(tmp_path):
    data, plan = samples_and_plan(tmp_path, terrain_count=3)
    exp = Experiment(strategies=("between",))
    report = diagnose_partitions(exp, plan, data)
    assert report["strategies"]["between"]["status"] == "valid"
    assert [row["test_terrain"] for row in
            report["strategies"]["between"]["holdout_audit"]] == [
                "Terreno0", "Terreno1", "Terreno2"]
    assert [fold["name"] for fold in report["strategies"]["between"]["folds"]] == [
        "between_teste_Terreno0", "between_teste_Terreno1", "between_teste_Terreno2"]
