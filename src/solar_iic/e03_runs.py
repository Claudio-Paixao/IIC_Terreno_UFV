"""E03.4: snapshots imutaveis, auditoria de hashes e monitor de atividade.

O conjunto X preserva NaN; nao executa normalizacao, imputacao, selecao,
ajuste, treino nem predicao. Essas etapas futuras recebem os indices
explicitamente publicados e devem ajustar pipelines somente em train.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Callable

import numpy as np

from .e03_experiment import Experiment
from .e03_learning import load_learning_base
from .e03_pipeline import ProcessingPlan, file_sha256, plan_processing
from .e03_protocols import Partition, create_protocols, _verify_partition


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return file_sha256(path)


def _json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as fd:
        json.dump(payload, fd, ensure_ascii=False, indent=2, allow_nan=False)
        fd.write("\n")


class ActivityMonitor:
    """Heartbeat independente da operacao; callbacks nao acessam Tk diretamente."""

    def __init__(self, log: Path, listener: Callable[[str], None] | None = None,
                 interval_s: float = 1.0):
        self.log = log
        self.listener = listener
        self.interval_s = interval_s
        self.started = time.perf_counter()
        self.current = "Iniciando"
        self.done = 0
        self.total = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        self._event("started")
        self._thread = threading.Thread(target=self._heartbeat, daemon=True,
                                        name="E03-activity-monitor")
        self._thread.start()
        return self

    def _event(self, event: str) -> None:
        with self._lock:
            message, done, total = self.current, self.done, self.total
        elapsed = round(time.perf_counter() - self.started, 3)
        record = {"utc": _utc(), "type": event, "operation": message,
                  "completed": done, "total": total, "elapsed_s": elapsed}
        with self.log.open("a", encoding="utf-8") as fd:
            fd.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if self.listener:
            self.listener(f"E03 {event}: {message} | {done}/{total} | {elapsed:.1f}s")

    def update(self, done: int, total: int, message: str) -> None:
        with self._lock:
            self.current = str(message)
            self.done = int(done)
            self.total = int(total)
        self._event("progress")

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._event("heartbeat")

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._event("failed" if exc_type is not None else "completed")
        return False


def _pack(parts: list[Partition], field: str) -> tuple[np.ndarray, np.ndarray]:
    arrays = [np.asarray(getattr(p, field), dtype=np.int64) for p in parts]
    offsets = np.r_[0, np.cumsum([len(x) for x in arrays], dtype=np.int64)]
    data = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
    return data, offsets


def _git_commit() -> str | None:
    try:
        output = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True, timeout=4)
        return output.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def prepare_run(
    experiment: Experiment, workspace: Path | str = ".",
    destination: Path | str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Audita a cadeia selecionada e salva uma execucao unica e verificavel."""
    root = Path(workspace).resolve()
    folder = (Path(destination) if destination is not None
              else root / "data" / "output" / "iic" / "e03" / "runs").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:10]
    staging = Path(tempfile.mkdtemp(prefix=".inprogress_" + run_id + "_", dir=folder))
    started = time.perf_counter()
    with ActivityMonitor(staging / "events.jsonl", progress) as activity:
        activity.update(0, 3, "Conferindo plano e proveniencia")
        plan = plan_processing(experiment, root)
        activity.update(1, 3, "Auditando exemplos e conjuntos P1/P2/P3")
        base = load_learning_base(plan, progress=lambda d, n, m: activity.update(d, n, m))
        activity.update(2, 3, "Construindo protocolos A, B1, B2 e C")
        partition_started = time.perf_counter()
        protocols = create_protocols(
            experiment, plan, base, progress=lambda d, n, m: activity.update(d, n, m))
        parts = [p for strategy in experiment.strategies for p in protocols[strategy]]
        partitioning_s = time.perf_counter() - partition_started
        serialization_started = time.perf_counter()
        activity.update(0, len(parts), "Persistindo arrays e metadados")
        # Todos os artefatos sao escritos em pasta de staging; publicacao atomica.
        np.savez_compressed(
            staging / "learning_base.npz",
            X=base.values, y=base.samples.label,
            dataset=base.samples.dataset, row=base.samples.row,
            col=base.samples.col, cell_id=base.samples.cell_id,
            x_m=base.samples.x_m, y_m=base.samples.y_m,
            columns=np.asarray(base.columns),
        )
        saved = {}
        for kind in ("train", "test", "excluded"):
            data, offsets = _pack(parts, kind)
            saved[kind + "_indices"] = data
            saved[kind + "_offsets"] = offsets
        np.savez_compressed(staging / "splits.npz", **saved)
        serialization_s = time.perf_counter() - serialization_started
        activity.update(len(parts), len(parts), "Registrando auditoria e resultados")
        metadata = {
            "schema": "solar_iic/e03_run/1.0",
            "run_id": run_id, "generated_utc": _utc(),
            "experiment": experiment.as_dict(),
            "feature_sets": {key: list(value) for key, value in base.feature_sets.items()},
            "feature_columns": list(base.columns),
            "terrain_audit": list(base.audit),
            "inputs": list(base.fingerprints),
            "partitions": [p.summary(base.samples.label) for p in parts],
            "n_samples": len(base.samples), "n_partitions": len(parts),
            "timings_s": {
                "data_preparation": base.preparation_s,
                "partitioning": partitioning_s,
                "snapshot_serialization": serialization_s,
                "feature_selection": None,
                "hyperparameter_tuning": None,
                "training": None,
                "prediction": None,
                "total": time.perf_counter() - started,
            },
            "evaluation": {
                "status": "not_trained",
                "aggregation": "arithmetic_mean_per_terrain_unweighted",
                "confusion_order": [0, 1],
                "per_terrain_results": [],
                "models": [],
                "undefined_metric_policy": "null_with_reason",
                "pipeline_policy": "fit_transforms_and_tuning_on_training_only",
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "platform": platform.platform(),
                "git_commit": _git_commit(),
            },
        }
        _json(staging / "result.json", metadata)
    digests = {
        path.name: _sha256(path)
        for path in (staging / "learning_base.npz", staging / "splits.npz",
                     staging / "result.json", staging / "events.jsonl")
    }
    _json(staging / "checksums.json", {"schema": "solar_iic/e03_checksums/1.0",
                                     "sha256": digests})
    dest = folder / run_id
    if dest.exists():
        raise FileExistsError(f"Execucao ja publicada: {dest}")
    os.replace(staging, dest)
    return {"run": str(dest), "n_samples": len(base.samples),
            "n_partitions": len(parts), "feature_sets": {
                key: len(value) for key, value in base.feature_sets.items()
            }, "timings_s": metadata["timings_s"]}


def inspect_run(directory: Path | str, *, verify_inputs: bool = False,
                workspace: Path | str = ".") -> dict:
    """Confere checksum e estrutura dos arrays antes de confiar num historico."""
    run = Path(directory).resolve()
    checks = json.loads((run / "checksums.json").read_text(encoding="utf-8"))
    if checks.get("schema") != "solar_iic/e03_checksums/1.0":
        raise ValueError("Manifesto de checksums E03 desconhecido")
    for name, digest in checks["sha256"].items():
        if "/" in name or "\\" in name or not (run / name).is_file():
            raise ValueError(f"Arquivo de historico ausente ou invalido: {name}")
        if _sha256(run / name) != digest:
            raise ValueError(f"Hash do historico alterado: {name}")
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    if result.get("schema") != "solar_iic/e03_run/1.0":
        raise ValueError("Esquema do historico E03 desconhecido")
    with np.load(run / "learning_base.npz", allow_pickle=False) as data:
        n = len(data["y"])
        if data["X"].shape != (n, len(result["feature_columns"])):
            raise ValueError("Matriz X nao corresponde ao manifesto")
        if not all(len(data[key]) == n for key in
                   ("dataset", "row", "col", "cell_id", "x_m", "y_m")):
            raise ValueError("Metadados nao correspondem a X")
        if not np.array_equal(data["columns"], np.asarray(result["feature_columns"])):
            raise ValueError("Ordem de colunas divergente")
        y = data["y"]
        if not np.all(np.isin(y, (0, 1))):
            raise ValueError("Rotulos invalidos")
    with np.load(run / "splits.npz", allow_pickle=False) as arrays:
        count = len(result["partitions"])
        parts = {}
        for kind in ("train", "test", "excluded"):
            offsets, flat = arrays[kind + "_offsets"], arrays[kind + "_indices"]
            if (len(offsets) != count + 1 or offsets[0] != 0
                    or offsets[-1] != len(flat)
                    or np.any(np.diff(offsets) < 0)):
                raise ValueError(f"Offsets de particoes invalidos: {kind}")
            parts[kind] = [flat[offsets[i]:offsets[i+1]]
                           for i in range(count)]
        # B1/B2 usam universo local; LOTO/random usam a base inteira.
        with np.load(run / "learning_base.npz", allow_pickle=False) as data:
            dataset = data["dataset"]
        terrain_names = [a["dataset_id"] for a in result["terrain_audit"]]
        for i, meta in enumerate(result["partitions"]):
            sample_group = meta["terrain"]
            if meta["strategy"] in ("spatial", "grown"):
                ti = terrain_names.index(sample_group)
                universe = np.flatnonzero(dataset == ti)
            else:
                universe = np.arange(n)
            p = Partition(meta["strategy"], meta["name"], sample_group,
                          parts["train"][i], parts["test"][i],
                          parts["excluded"][i], meta["buffer_m"])
            _verify_partition(p, universe, n)
    if verify_inputs:
        root = Path(workspace).resolve()
        exp = Experiment.from_dict(result["experiment"])
        plan = plan_processing(exp, root)
        if len(plan.terrains) != len(result["inputs"]):
            raise ValueError("Numero de terrenos mudou")
        for terrain, known in zip(plan.terrains, result["inputs"]):
            paths = {
                "manifest_sha256": terrain.manifest,
                "e01a_report_sha256": terrain.a.report if terrain.a else None,
                "e01a_grid_sha256": terrain.a.data if terrain.a else None,
                "e01b_report_sha256": terrain.b.report if terrain.b else None,
                "e01b_maps_sha256": terrain.b.data if terrain.b else None,
                "e02_report_sha256": terrain.c.report if terrain.c else None,
                "e02_maps_sha256": terrain.c.aux if terrain.c else None,
                "e02_schema_sha256": terrain.c.report.parent/"e02_e03_schema.json" if terrain.c else None,
                "e02_dataset_sha256": terrain.c.data if terrain.c else None,
            }
            if terrain.dataset_id != known["dataset_id"]:
                raise ValueError("Ordem/dataset_id de historico divergente")
            for key, path in paths.items():
                if path is None or not path.is_file() or _sha256(path) != known[key]:
                    raise ValueError(f"{terrain.dataset_id}: fonte alterada: {key}")
    return result
