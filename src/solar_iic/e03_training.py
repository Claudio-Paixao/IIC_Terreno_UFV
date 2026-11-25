"""E03.5: treinamento aninhado sobre snapshots imutaveis da E03.4.

Nao recalcula particoes externas nem acessa rotulos/indices de teste durante
imputacao, padronizacao ou selecao de hiperparametros. A validacao interna usa
somente indices que pertencem ao treino externo; em B1/B2 reaproveita a
geometria e o embargo das particoes E03.4 por intersecao conservadora.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter
import uuid
import warnings
from typing import Callable

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .e03_metrics import binary_metrics, macro_by_terrain
from .e03_pipeline import file_sha256
from .e03_runs import ActivityMonitor, inspect_run

SCHEMA = "solar_iic/e03_training/1.0"
MODEL_NAMES = ("logistic", "lda", "qda", "tree", "bagging", "random_forest", "svm_rbf")
FEATURE_SETS = ("P1", "P2", "P3")


@dataclass(frozen=True)
class TrainingConfig:
    models: tuple[str, ...] = MODEL_NAMES
    feature_sets: tuple[str, ...] = FEATURE_SETS
    seed: int = 2026
    min_inner_folds: int = 2

    def __post_init__(self):
        if not self.models or len(set(self.models)) != len(self.models) or any(
            v not in MODEL_NAMES for v in self.models
        ):
            raise ValueError("Selecao de classificadores E03.5 invalida")
        if not self.feature_sets or len(set(self.feature_sets)) != len(self.feature_sets) or any(
            v not in FEATURE_SETS for v in self.feature_sets
        ):
            raise ValueError("Selecao de P1/P2/P3 invalida")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Semente deve ser inteiro nao negativo")
        if (isinstance(self.min_inner_folds, bool) or not isinstance(self.min_inner_folds, int)
                or self.min_inner_folds < 2):
            raise ValueError("min_inner_folds deve ser inteiro >= 2")

    def as_dict(self) -> dict:
        return {"models": list(self.models), "feature_sets": list(self.feature_sets),
                "seed": self.seed, "min_inner_folds": self.min_inner_folds}


def candidate_grid(model: str) -> list[dict]:
    """Grade pequena, predefinida, sem usar o teste externo para modifica-la."""
    if model == "logistic":
        return [{"C": c, "class_weight": weight}
                for c, weight in itertools.product((0.1, 1., 10.), (None, "balanced"))]
    if model == "lda":
        return [{"shrinkage": value} for value in (None, "auto")]
    if model == "qda":
        return [{"reg_param": r} for r in (0., 0.1, 0.5)]
    if model == "tree":
        return [{"max_depth": depth, "min_samples_leaf": leaf}
                for depth, leaf in itertools.product((6, None), (1, 10))]
    if model == "bagging":
        return [{"max_depth": depth, "n_estimators": 100}
                for depth in (6, None)]
    if model == "random_forest":
        return [{"max_features": feat, "min_samples_leaf": leaf, "n_estimators": 200}
                for feat, leaf in itertools.product(("sqrt", 0.5), (1, 10))]
    if model == "svm_rbf":
        return [{"C": c, "gamma": "scale"} for c in (0.1, 1., 10.)]
    raise ValueError(f"Modelo desconhecido: {model}")


def make_pipeline(model: str, params: dict, seed: int) -> Pipeline:
    prep = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model in ("logistic", "lda", "qda", "svm_rbf"):
        prep.append(("scaler", StandardScaler()))
    if model == "logistic":
        estimator = LogisticRegression(max_iter=2000, random_state=seed, **params)
    elif model == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", **params)
    elif model == "qda":
        estimator = QuadraticDiscriminantAnalysis(**params)
    elif model == "tree":
        estimator = DecisionTreeClassifier(random_state=seed, class_weight="balanced", **params)
    elif model == "bagging":
        tree = DecisionTreeClassifier(max_depth=params["max_depth"],
                                      class_weight="balanced", random_state=seed)
        estimator = BaggingClassifier(estimator=tree,
                                       n_estimators=params["n_estimators"],
                                       random_state=seed, n_jobs=-1)
    elif model == "random_forest":
        estimator = RandomForestClassifier(random_state=seed,
                                           class_weight="balanced_subsample", n_jobs=-1,
                                           **params)
    elif model == "svm_rbf":
        estimator = SVC(kernel="rbf", class_weight="balanced", **params)
    else:
        raise ValueError(f"Modelo desconhecido: {model}")
    return Pipeline(prep + [("model", estimator)])


def _decision_scores(pipeline: Pipeline, X: np.ndarray) -> np.ndarray | None:
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "predict_proba"):
        probs = pipeline.predict_proba(X)
        if probs.shape[1] != 2:
            raise ValueError("Probabilidades nao binarias")
        return np.asarray(probs[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        return np.asarray(pipeline.decision_function(X), dtype=float).reshape(-1)
    return None


def _read_parts(run: Path, result: dict) -> list[dict]:
    parts = []
    with np.load(run / "splits.npz", allow_pickle=False) as z:
        for i, meta in enumerate(result["partitions"]):
            record = dict(meta)
            for key in ("train", "test", "excluded"):
                offs = z[key + "_offsets"]
                record[key] = np.asarray(z[key + "_indices"][offs[i]:offs[i+1]], dtype=np.int64)
            parts.append(record)
    return parts


def _two_classes(y: np.ndarray, indices: np.ndarray) -> bool:
    return len(indices) >= 2 and np.unique(y[indices]).size == 2


def inner_partitions(outer: dict, partitions: list[dict], dataset: np.ndarray,
                     source: np.ndarray, y: np.ndarray) -> tuple[list[dict], dict]:
    """Separacao interna restrita ao treino externo, sem reconstruir buffers."""
    allowed = np.asarray(outer["train"], dtype=np.int64)
    available: list[dict] = []
    rejected = []
    if outer["strategy"] == "between":
        sources = list(dict.fromkeys(source[allowed].tolist()))
        for src in sources:
            te = allowed[source[allowed] == src]
            tr = allowed[source[allowed] != src]
            name = "inner_loto_" + str(src)[:12]
            available.append({"name": name, "train": tr, "test": te})
    else:
        for candidate in partitions:
            if candidate["strategy"] != outer["strategy"]:
                continue
            if outer["strategy"] in ("spatial", "grown") and candidate["terrain"] != outer["terrain"]:
                continue
            tr = np.intersect1d(allowed, candidate["train"], assume_unique=True)
            te = np.intersect1d(allowed, candidate["test"], assume_unique=True)
            available.append({"name": "inner_" + candidate["name"], "train": tr, "test": te})
    kept = []
    for part in available:
        if not _two_classes(y, part["train"]):
            rejected.append({"name": part["name"], "reason": "inner_training_single_class_or_empty"})
        elif not _two_classes(y, part["test"]):
            rejected.append({"name": part["name"], "reason": "inner_test_single_class_or_empty"})
        else:
            if (np.intersect1d(part["train"], outer["test"]).size
                    or np.intersect1d(part["test"], outer["test"]).size
                    or np.intersect1d(part["train"], part["test"]).size):
                raise AssertionError("Vazamento detectado no aninhamento")
            kept.append(part)
    return kept, {"proposed": len(available), "usable": len(kept), "rejected": rejected}


def _terrain_records(dataset: np.ndarray, idx: np.ndarray, y: np.ndarray,
                     pred: np.ndarray, score: np.ndarray | None,
                     terrain_names: list[str]) -> list[dict]:
    output = []
    for terrain_id in np.unique(dataset[idx]):
        mask = dataset[idx] == terrain_id
        output.append({"terrain": terrain_names[int(terrain_id)],
                       "metrics": binary_metrics(y[idx][mask], pred[mask],
                                                 None if score is None else score[mask])})
    return output


def _select_params(model: str, X: np.ndarray, y: np.ndarray, dataset: np.ndarray,
                   terrain_names: list[str], folds: list[dict], seed: int,
                   progress: Callable[[str], None]) -> tuple[dict | None, dict]:
    candidates = candidate_grid(model)
    history = []
    selected = None
    best = -np.inf
    started = perf_counter()
    for ci, params in enumerate(candidates):
        fold_metrics = []
        faults = []
        for fi, fold in enumerate(folds):
            progress(f"hiperparametros {ci+1}/{len(candidates)}, validacao {fi+1}/{len(folds)}")
            try:
                pipe = make_pipeline(model, params, seed)
                with warnings.catch_warnings(record=True) as messages:
                    warnings.simplefilter("always")
                    pipe.fit(X[fold["train"]], y[fold["train"]])
                    pred = pipe.predict(X[fold["test"]])
                    score = _decision_scores(pipe, X[fold["test"]])
                for w in messages:
                    if issubclass(w.category, (RuntimeWarning, UserWarning)):
                        faults.append({"fold": fold["name"], "warning": str(w.message)})
                fold_metrics.extend(_terrain_records(dataset, fold["test"], y, pred,
                                                     score, terrain_names))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                faults.append({"fold": fold["name"], "error": str(exc)})
        # Falha de ajuste em qualquer fold invalida este candidato (sem ignorar folds dificeis).
        valid = len(fold_metrics) > 0 and not any("error" in f for f in faults)
        summary = macro_by_terrain(fold_metrics, "balanced_accuracy") if valid else None
        value = None if summary is None else summary["value"]
        history.append({"params": params, "selection_score": value,
                        "inner_metrics": summary, "diagnostics": faults})
        if value is not None and value > best:
            selected, best = params, value  # empate: primeira configuracao declarada
    return selected, {"metric": "balanced_accuracy", "aggregation": "equal_terrain_then_fold",
                      "duration_s": perf_counter()-started, "inner_folds": len(folds),
                      "candidates": history, "best_score": None if selected is None else float(best)}


def _json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, allow_nan=False, indent=2)
        fp.write("\n")


def train_snapshot(
    prepared_run: Path | str, config: TrainingConfig | None = None,
    *, destination: Path | str | None = None, verify_inputs: bool = False,
    workspace: Path | str = ".", progress: Callable[[str], None] | None = None,
) -> dict:
    """Treina sem alterar o snapshot E03.4; publica resultado apenas ao completar."""
    cfg = config or TrainingConfig()
    preparation_started = perf_counter()
    source_run = Path(prepared_run).resolve()
    metadata = inspect_run(source_run, verify_inputs=verify_inputs, workspace=workspace)
    if any(feature not in metadata["feature_sets"] for feature in cfg.feature_sets):
        raise ValueError("Conjunto de preditores nao encontrado na E03.4")
    with np.load(source_run / "learning_base.npz", allow_pickle=False) as z:
        X = np.asarray(z["X"], dtype=np.float64)
        y = np.asarray(z["y"], dtype=np.int64)
        dataset = np.asarray(z["dataset"], dtype=np.int64)
    cols = metadata["feature_columns"]
    terrain_names = [item["dataset_id"] for item in metadata["terrain_audit"]]
    source_groups = np.asarray([metadata["inputs"][int(i)]["source_sha256"]
                                for i in dataset], dtype=object)
    sets = {name: np.asarray([cols.index(x) for x in metadata["feature_sets"][name]],
                             dtype=np.int64) for name in cfg.feature_sets}
    parts = _read_parts(source_run, metadata)
    preparation_s = perf_counter() - preparation_started
    parent = (source_run.parent.parent / "training" if source_run.parent.name == "runs"
              else source_run.parent / "training")
    destroot = Path(destination).resolve() if destination is not None else parent
    destroot.mkdir(parents=True, exist_ok=True)
    uid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:10]
    staging = Path(tempfile.mkdtemp(prefix=".inprogress_" + uid + "_", dir=destroot))
    pred_dir = staging / "predictions"
    pred_dir.mkdir()
    started = perf_counter()
    records = []
    total = len(cfg.models) * len(cfg.feature_sets) * len(parts)
    done = 0
    with ActivityMonitor(staging / "events.jsonl", progress) as activity:
        for set_name in cfg.feature_sets:
            xx = X[:, sets[set_name]]
            for model in cfg.models:
                for pi, outer in enumerate(parts):
                    done += 1
                    descriptor = f"{set_name}/{model}/{outer['name']}"
                    activity.update(done-1, total, f"Avaliando {descriptor}")
                    row = {"feature_set": set_name, "model": model, "strategy": outer["strategy"],
                           "partition": outer["name"], "terrain": outer["terrain"],
                           "n_train": int(len(outer["train"])),
                           "n_test": int(len(outer["test"])),
                           "status": "pending", "selection": None, "metrics_by_terrain": [],
                           "timings_s": {"selection": 0., "training": 0., "prediction": 0.},
                           "predictions_file": None}
                    if not _two_classes(y, outer["train"]):
                        row.update(status="blocked", reason="outer_training_single_class_or_empty")
                    elif len(outer["test"]) == 0:
                        row.update(status="blocked", reason="outer_test_empty")
                    else:
                        folds, audit = inner_partitions(outer, parts, dataset, source_groups, y)
                        row["inner_audit"] = audit
                        if len(folds) < cfg.min_inner_folds:
                            row.update(status="blocked", reason="insufficient_inner_validation_folds")
                        else:
                            params, selection = _select_params(
                                model, xx, y, dataset, terrain_names, folds, cfg.seed,
                                lambda msg: activity.update(done-1, total, descriptor+": "+msg))
                            row["selection"] = selection
                            row["timings_s"]["selection"] = selection["duration_s"]
                            if params is None:
                                row.update(status="blocked", reason="no_valid_hyperparameters")
                            else:
                                try:
                                    t0 = perf_counter()
                                    model_fit = make_pipeline(model, params, cfg.seed)
                                    with warnings.catch_warnings(record=True) as messages:
                                        warnings.simplefilter("always")
                                        model_fit.fit(xx[outer["train"]], y[outer["train"]])
                                    row["timings_s"]["training"] = perf_counter()-t0
                                    t1 = perf_counter()
                                    yp = np.asarray(model_fit.predict(xx[outer["test"]]), dtype=np.int64)
                                    scores = _decision_scores(model_fit, xx[outer["test"]])
                                    row["timings_s"]["prediction"] = perf_counter()-t1
                                    row["selected_params"] = params
                                    row["fit_warnings"] = [str(w.message) for w in messages]
                                    row["metrics_by_terrain"] = _terrain_records(
                                        dataset, outer["test"], y, yp, scores, terrain_names)
                                    path = pred_dir / f"{len(records):05d}.npz"
                                    np.savez_compressed(path, index=outer["test"], y_pred=yp,
                                                        score=(scores if scores is not None
                                                               else np.full(len(yp), np.nan)))
                                    row["predictions_file"] = str(path.relative_to(staging))
                                    row["status"] = "completed"
                                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                                    row.update(status="failed", reason=str(exc))
                    records.append(row)
                    activity.update(done, total, f"Concluido {descriptor}: {row['status']}")
        summary = []
        for set_name in cfg.feature_sets:
            for model in cfg.models:
                for strategy in dict.fromkeys(p["strategy"] for p in parts):
                    matching = [r for r in records if r["feature_set"] == set_name
                                and r["model"] == model and r["strategy"] == strategy]
                    groups = []
                    for r in matching:
                        if r["status"] == "completed":
                            groups.extend(r["metrics_by_terrain"])
                        else:
                            for terrain in r["terrain"].split("+"):
                                groups.append({"terrain": terrain, "metrics": {}})
                    summary.append({"feature_set": set_name, "model": model,
                                    "strategy": strategy,
                                    "completed": sum(r["status"] == "completed" for r in matching),
                                    "total": len(matching),
                                    "balanced_accuracy": macro_by_terrain(groups, "balanced_accuracy"),
                                    "false_favorable_rate": macro_by_terrain(groups, "false_favorable_rate"),
                                    "f1_macro": macro_by_terrain(groups, "f1_macro")})
        report = {
            "schema": SCHEMA, "run_id": uid,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_e03_run": str(source_run),
            "source_checksums_sha256": file_sha256(source_run / "checksums.json"),
            "source_run_id": metadata["run_id"],
            "config": cfg.as_dict(), "feature_sets": {k: metadata["feature_sets"][k] for k in sets},
            "model_grid": {name: candidate_grid(name) for name in cfg.models},
            "n_samples": int(len(y)), "n_partitions": len(parts),
            "class_label_semantics": {"0": "unfavorable", "1": "favorable"},
            "primary_metric": "balanced_accuracy",
            "aggregation": "per_terrain_arithmetic_mean_unweighted",
            "selection_policy": "nested_eligible_training_only_no_test_inspection",
            "spatial_warning": "B2 possui folds repetidos e nao independentes",
            "results": records, "summary": summary,
            "timings_s": {"preparation": preparation_s,
                          "total": perf_counter()-started+preparation_s,
                          "selection": sum(x["timings_s"]["selection"] for x in records),
                          "training": sum(x["timings_s"]["training"] for x in records),
                          "prediction": sum(x["timings_s"]["prediction"] for x in records)},
            "environment": {"python": platform.python_version(),
                            "numpy": np.__version__, "scikit_learn": sklearn_version,
                            "platform": platform.platform()},
            "evaluation_type": "experimental_real_only_if_e03_source_is_real",
        }
        _json(staging / "result.json", report)
    files = [staging / "result.json", staging / "events.jsonl", *pred_dir.glob("*.npz")]
    digests = {str(path.relative_to(staging)): file_sha256(path) for path in files}
    _json(staging / "checksums.json", {"schema": "solar_iic/e03_training_checksums/1.0",
                                       "sha256": digests})
    final = destroot / uid
    if final.exists():
        raise FileExistsError(f"Resultado ja publicado: {final}")
    os.replace(staging, final)
    return {"run": str(final), "source_run": str(source_run), "n_partitions": len(parts),
            "models": list(cfg.models), "feature_sets": list(cfg.feature_sets),
            "timings_s": report["timings_s"], "summary": summary}


def inspect_training(directory: Path | str) -> dict:
    folder = Path(directory).resolve()
    manifest = json.loads((folder / "checksums.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "solar_iic/e03_training_checksums/1.0":
        raise ValueError("Manifesto de hashes E03.5 invalido")
    for name, expected in manifest["sha256"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or file_sha256(path) != expected:
            raise ValueError("Artefato E03.5 ausente ou modificado: " + name)
    report = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError("Resultado E03.5 desconhecido")
    return report