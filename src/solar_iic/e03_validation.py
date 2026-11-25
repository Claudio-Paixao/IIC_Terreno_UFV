"""E03 — particoes espaciais reprodutiveis, sem treinamento.

between = leave-one-independent-source-out.
spatial = faixas contiguas no eixo X, com embargo conservador suficiente
          para separar os suportes S2, S3 e S5.
random = referencia estratificada que NAO estima generalizacao espacial.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np

from .e03_experiment import Experiment
from .e03_pipeline import ProcessingPlan, file_sha256, read_json


@dataclass(frozen=True)
class SpatialSamples:
    dataset: np.ndarray
    source_group: np.ndarray
    row: np.ndarray
    col: np.ndarray
    cell_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    label: np.ndarray
    dataset_paths: tuple[str, ...]
    input_hashes: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.label)


@dataclass(frozen=True)
class Fold:
    strategy: str
    name: str
    train: np.ndarray
    test: np.ndarray
    excluded: np.ndarray
    embargo_m: float

    def summary(self, labels: np.ndarray) -> dict:
        return {"strategy": self.strategy, "name": self.name,
                "train": len(self.train), "test": len(self.test),
                "excluded": len(self.excluded), "embargo_m": self.embargo_m,
                "train_classes": np.bincount(labels[self.train], minlength=2).tolist(),
                "test_classes": np.bincount(labels[self.test], minlength=2).tolist()}


def load_samples(plan: ProcessingPlan) -> SpatialSamples:
    if any(row.c is None or row.actions[2] != "reuse" for row in plan.terrains):
        raise ValueError("Finalize a preparacao E02 dos terrenos antes de criar particoes")
    data = {key: [] for key in ("dataset", "source_group", "row", "col",
                               "cell_id", "x_m", "y_m", "label")}
    names = []
    hashes = []
    seen = set()
    for number, item in enumerate(plan.terrains):
        manifest = read_json(item.manifest)
        source = manifest["source_sha256"]
        path = item.c.data
        names.append(str(path))
        hashes.append(file_sha256(path))
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"cell_id", "row", "col", "x_center_m", "y_center_m", "label_binary"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"E02 sem colunas espaciais: {path}")
            for record in reader:
                label = int(record["label_binary"])
                if label not in (0, 1):
                    raise ValueError(f"Rotulo nao binario no CSV: {path}")
                key = (number, int(record["cell_id"]))
                if key in seen:
                    raise ValueError(f"Celula duplicada no CSV: {key}")
                seen.add(key)
                data["dataset"].append(number)
                data["source_group"].append(source)
                for column, kind in (("row", int), ("col", int), ("cell_id", int),
                                     ("x_m", float), ("y_m", float)):
                    csv_col = {"x_m": "x_center_m", "y_m": "y_center_m"}.get(column, column)
                    data[column].append(kind(record[csv_col]))
                data["label"].append(label)
    arrays = {key: np.asarray(values, dtype=object if key=="source_group"
                          else np.float64 if key in ("x_m","y_m") else np.int64)
              for key, values in data.items()}
    if len(arrays["label"]) == 0 or not np.isfinite(arrays["x_m"]).all() or not np.isfinite(arrays["y_m"]).all():
        raise ValueError("Base E02 sem posicoes avaliaveis validas")
    return SpatialSamples(**arrays, dataset_paths=tuple(names), input_hashes=tuple(hashes))


def _verify_fold(fold: Fold, labels: np.ndarray) -> None:
    train, test, excluded = fold.train, fold.test, fold.excluded
    if not len(train) or not len(test):
        raise ValueError(f"{fold.name}: conjunto de treinamento ou teste vazio")
    if (np.intersect1d(train, test).size or np.intersect1d(train, excluded).size or
            np.intersect1d(test, excluded).size):
        raise ValueError(f"{fold.name}: particoes sobrepostas")
    train_counts = np.bincount(labels[train], minlength=2)
    test_counts = np.bincount(labels[test], minlength=2)
    if np.any(train_counts == 0) or np.any(test_counts == 0):
        raise ValueError(
            f"{fold.name}: ambas as classes 0/1 devem estar em treino e teste; "
            f"treino: classe 0={train_counts[0]}, classe 1={train_counts[1]}; "
            f"teste: classe 0={test_counts[0]}, classe 1={test_counts[1]}")


def _make_between(samples: SpatialSamples, plan: ProcessingPlan) -> list[Fold]:
    # Ordem de entrada dos manifestos, nao ordenacao lexicografica de SHA256.
    groups = list(dict.fromkeys(samples.source_group.tolist()))
    if len(groups) < 2:
        raise ValueError("between requer duas ou mais fontes topograficas independentes")
    results = []
    for source in groups:
        names = [row.dataset_id for row in plan.terrains
                 if read_json(row.manifest).get("source_sha256") == source]
        name = "+".join(names) if names else str(source)[:12]
        test = np.flatnonzero(samples.source_group == source)
        train = np.flatnonzero(samples.source_group != source)
        fold = Fold("between", f"between_teste_{name}", train, test,
                    np.array([], dtype=np.int64), 0.)
        _verify_fold(fold, samples.label)
        results.append(fold)
    return results


def _make_random(samples: SpatialSamples, k: int, seed: int) -> list[Fold]:
    rng = np.random.default_rng(seed)
    groups = []
    for label in (0, 1):
        ids = np.flatnonzero(samples.label == label)
        if len(ids) < k:
            raise ValueError(f"random: classe {label} possui menos de {k} amostras")
        groups.append(np.array_split(rng.permutation(ids), k))
    all_ids = np.arange(len(samples))
    result = []
    for i in range(k):
        test = np.sort(np.concatenate((groups[0][i], groups[1][i]))).astype(np.int64)
        train = np.setdiff1d(all_ids, test)
        fold = Fold("random", f"random_{i+1}", train, test, np.array([], dtype=np.int64), 0.)
        _verify_fold(fold, samples.label)
        result.append(fold)
    return result


def _support_x(profile: dict, h: float) -> float:
    fc = profile["e01b"]["feature_config"]
    if fc["table_azimuth_deg"] == 90:
        s5_x = fc["table_length_m"] * fc["far_length_factor"]
    else:
        s5_x = fc["table_width_m"] * fc["far_width_factor"]
    s3 = fc["medium_window_m"]
    if s3 is None:
        s3 = fc["medium_window_cells"] * h
    return max(float(s5_x), float(s3), 2 * h)


def _make_spatial(samples: SpatialSamples, plan: ProcessingPlan,
                  k: int, block_m: float | None, buffer_m: float | None) -> list[Fold]:
    results = []
    for dataset_index, row in enumerate(plan.terrains):
        items = np.flatnonzero(samples.dataset == dataset_index)
        x = samples.x_m[items]
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        from numpy import load
        if row.a is None:
            raise ValueError("Ausencia de E01A para definir tamanho do suporte")
        with load(row.a.data, allow_pickle=False) as src:
            h = float(src["h_m"])
        min_gap = _support_x(plan.profiles, h)
        embargo = max(min_gap, float(buffer_m or 0.0))
        # Divisao por blocos reais: cada faixa de teste e uma uniao de colunas
        # contiguas de blocos. Nunca se divide um bloco entre treino e teste.
        step = float(block_m) if block_m is not None else max(h, (x_max-x_min)/(k*3))
        if not np.isfinite(step) or step <= 0:
            raise ValueError(f"{row.dataset_id}: tamanho de bloco invalido")
        columns = np.floor((x - x_min) / step).astype(np.int64)
        unique = np.unique(columns)
        if len(unique) < k:
            raise ValueError(f"{row.dataset_id}: {len(unique)} colunas de blocos para {k} folds; "
                             "reduza o bloco ou o numero de particoes")
        chunks = np.array_split(unique, k)
        for i, chunk in enumerate(chunks, start=1):
            test_mask = np.isin(columns, chunk)
            test = items[test_mask]
            left = np.min(x[test_mask])
            right = np.max(x[test_mask])
            train_mask = ~test_mask & ((x < left - embargo) | (x > right + embargo))
            train = items[train_mask]
            exclude = items[~test_mask & ~train_mask]
            fold = Fold("spatial", f"{row.dataset_id}_stripe_{i}",
                        train, test, exclude, embargo)
            _verify_fold(fold, samples.label)
            # Garantia: centros de treino e teste separados pelo maior
            # suporte longitudinal; a faixa excluida permanece fora de ambos.
            train_x = samples.x_m[train]
            if not np.all((train_x < left - embargo) | (train_x > right + embargo)):
                raise AssertionError("Embargo espacial nao separou os suportes")
            results.append(fold)
    return results


def make_partitions(experiment: Experiment, plan: ProcessingPlan,
                    samples: SpatialSamples) -> dict[str, list[Fold]]:
    settings = experiment.spatial
    strategies = {}
    for strategy in experiment.strategies:
        if strategy == "between":
            strategies[strategy] = _make_between(samples, plan)
        elif strategy == "spatial":
            strategies[strategy] = _make_spatial(
                samples, plan, settings.folds, settings.block_size_m, settings.buffer_m)
        elif strategy == "random":
            strategies[strategy] = _make_random(samples, settings.folds, experiment.seed)
        else:
            raise ValueError("Use e03_protocols.create_protocols para a estrategia grown")
    return strategies



def diagnose_partitions(experiment: Experiment, plan: ProcessingPlan,
                        samples: SpatialSamples) -> dict:
    """Diagnostico nao destrutivo por estrategia, inclusive quando alguma falha.

    A API make_partitions permanece estrita para treinamento: nunca utiliza
    silenciosamente particoes invalidas nem altera rotulos ou limites E02.
    """
    datasets = []
    for index, row in enumerate(plan.terrains):
        mask = samples.dataset == index
        counts = np.bincount(samples.label[mask], minlength=2).tolist()
        datasets.append({
            "dataset_id": row.dataset_id,
            "manifest": str(row.manifest),
            "source_sha256": read_json(row.manifest).get("source_sha256"),
            "evaluable": int(mask.sum()),
            "class_0_unfavorable": int(counts[0]),
            "class_1_favorable": int(counts[1]),
        })
    result = {
        "schema": "solar_iic/e03_partition_diagnostic/1.0",
        "datasets": datasets,
        "evaluable_samples": len(samples),
        "e02_input_sha256": list(samples.input_hashes),
        "strategies": {},
        "note": ("Diagnostico sem treinamento ou reprocessamento. Estrategias bloqueadas "
                 "nao podem ser usadas para comparar as duas classes. "
                 "A estrategia random e apenas referencia metodologica.")
    }
    for strategy in experiment.strategies:
        single = Experiment(experiment.manifests, (strategy,), experiment.spatial,
                            experiment.seed, experiment.stage_profiles)
        try:
            folds = make_partitions(single, plan, samples)[strategy]
            entry = {"status": "valid",
                     "folds": [fold.summary(samples.label) for fold in folds]}
        except ValueError as exc:
            entry = {"status": "blocked", "reason": str(exc), "folds": []}
        if strategy == "between":
            groups = list(dict.fromkeys(samples.source_group.tolist()))
            checks = []
            for source in groups:
                test_mask = samples.source_group == source
                train_counts = np.bincount(samples.label[~test_mask], minlength=2).tolist()
                test_counts = np.bincount(samples.label[test_mask], minlength=2).tolist()
                names = [row.dataset_id for row in plan.terrains
                         if read_json(row.manifest).get("source_sha256") == source]
                checks.append({
                    "test_terrain": "+".join(names) if names else str(source)[:12],
                    "train_classes_0_1": train_counts,
                    "test_classes_0_1": test_counts,
                    "valid": all(v > 0 for v in train_counts + test_counts),
                })
            entry["holdout_audit"] = checks
        result["strategies"][strategy] = entry
    return result
