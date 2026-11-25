"""E03.5: testes sinteticos, sem alegar desempenho em topografias reais."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("sklearn")

from solar_iic.e03_metrics import binary_metrics, macro_by_terrain
from solar_iic import e03_training
from solar_iic.e03_training import TrainingConfig, inner_partitions, train_snapshot, inspect_training


def _prepared_fixture(tmp_path: Path) -> tuple[Path, dict]:
    rng = np.random.default_rng(10)
    n_terrains, cells = 5, 20
    n = n_terrains * cells
    X = rng.normal(size=(n, 22))
    dataset = np.repeat(np.arange(n_terrains), cells)
    y = np.asarray([(i % cells) % 2 for i in range(n)], dtype=np.int64)
    X[:, 0] = y + 0.2 * rng.normal(size=n)
    source = tmp_path / "runs" / "synthetic_e034"
    source.mkdir(parents=True)
    (source / "checksums.json").write_text("{}", encoding="utf-8")
    np.savez_compressed(source / "learning_base.npz", X=X, y=y, dataset=dataset)
    parts = []
    for k in range(n_terrains):
        te = np.flatnonzero(dataset == k)
        tr = np.flatnonzero(dataset != k)
        parts.append({"strategy": "between", "name": f"LOTO_T{k}", "terrain": f"T{k}",
                      "train": tr, "test": te, "excluded": np.empty(0, dtype=np.int64)})
    packed = {}
    for key in ("train", "test", "excluded"):
        arrays = [p[key] for p in parts]
        packed[key + "_offsets"] = np.r_[0, np.cumsum([len(a) for a in arrays])]
        packed[key + "_indices"] = np.concatenate(arrays).astype(np.int64)
    np.savez_compressed(source / "splits.npz", **packed)
    meta = {
        "run_id": "synthetic_only", "feature_columns": [f"f{i}" for i in range(22)],
        "feature_sets": {name: [f"f{i}" for i in range(size)] for name, size
                         in (("P1", 9), ("P2", 14), ("P3", 22))},
        "terrain_audit": [{"dataset_id": f"T{i}"} for i in range(n_terrains)],
        "inputs": [{"source_sha256": f"hash{i}"} for i in range(n_terrains)],
        "partitions": [{k: p[k] for k in ("strategy", "name", "terrain")} for p in parts],
    }
    return source, meta


def test_e035_metrics_and_undefined_status():
    result = binary_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.2, 0.9, 0.9])
    assert result["confusion_matrix_0_1"] == [[1, 1], [0, 2]]
    assert result["balanced_accuracy"] == 0.75
    assert result["false_favorable_rate"] == 0.5
    assert binary_metrics([1, 1], [1, 1])["balanced_accuracy"] is None
    assert binary_metrics([0, 0], [0, 0])["precision_favorable_1"] is None
    assert macro_by_terrain([{"terrain": "T0", "metrics": {"accuracy": 0.}},
                             {"terrain": "T1", "metrics": {"accuracy": 1.}}],
                            "accuracy")["value"] == 0.5


def test_e035_inner_loto_never_sees_external_test(tmp_path):
    source, meta = _prepared_fixture(tmp_path)
    parts = e03_training._read_parts(source, meta)
    with np.load(source / "learning_base.npz", allow_pickle=False) as z:
        dataset, y = z["dataset"], z["y"]
    group = np.asarray([f"hash{i}" for i in dataset], dtype=object)
    inner, audit = inner_partitions(parts[0], parts, dataset, group, y)
    assert audit["usable"] == 4
    for fold in inner:
        assert not np.intersect1d(fold["train"], parts[0]["test"]).size
        assert not np.intersect1d(fold["test"], parts[0]["test"]).size
        assert not np.intersect1d(fold["train"], fold["test"]).size


def test_e035_spatial_inner_intersections_preserve_embargo():
    y = np.asarray([0, 1] * 8)
    dataset = np.zeros(16, dtype=np.int64)
    group = np.asarray(["one"] * 16, dtype=object)
    outer = {"strategy": "spatial", "terrain": "T0",
             "train": np.array([0, 1, 2, 3, 4, 5, 6, 7]),
             "test": np.array([12, 13, 14, 15])}
    part = {"strategy": "spatial", "terrain": "T0", "name": "B1_inner",
            "train": np.array([0, 1, 2, 3, 12]),
            "test": np.array([6, 7, 14]),
            "excluded": np.array([4, 5, 13, 15])}
    folds, audit = inner_partitions(outer, [part], dataset, group, y)
    assert audit["usable"] == 1
    assert folds[0]["train"].tolist() == [0, 1, 2, 3]
    assert folds[0]["test"].tolist() == [6, 7]


def test_e035_training_snapshot_hashes_and_no_source_mutation(tmp_path, monkeypatch):
    source, meta = _prepared_fixture(tmp_path)
    monkeypatch.setattr(e03_training, "inspect_run", lambda *_args, **_kwargs: meta)
    config = TrainingConfig(models=("logistic",), feature_sets=("P1",), seed=42)
    report = train_snapshot(source, config, destination=tmp_path / "trained")
    output = Path(report["run"])
    observed = inspect_training(output)
    assert len(observed["results"]) == 5
    assert {r["status"] for r in observed["results"]} == {"completed"}
    assert observed["summary"][0]["balanced_accuracy"]["value"] is not None
    assert not (source / "result.json").exists()
    prediction = output / observed["results"][0]["predictions_file"]
    prediction.write_bytes(prediction.read_bytes() + b"alterado")
    with pytest.raises(ValueError, match="modificado"):
        inspect_training(output)