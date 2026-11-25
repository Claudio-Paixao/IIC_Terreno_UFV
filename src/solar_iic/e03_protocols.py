"""E03.4: protocolos LOTO, blocos, regioes crescidas e aleatorio estratificado.

Particoes sao explicitas e nao alteram a base original. B1 e B2 operam
dentro de cada terreno. O embargo retangular em celulas separa suportes
S1-S5, nao apenas centros; um buffer extra pode modelar autocorrelacao.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .e03_experiment import Experiment
from .e03_learning import LearningBase
from .e03_pipeline import ProcessingPlan


@dataclass(frozen=True)
class Partition:
    strategy: str
    name: str
    terrain: str
    train: np.ndarray
    test: np.ndarray
    excluded: np.ndarray
    buffer_m: float
    details: dict = field(default_factory=dict)

    def summary(self, labels: np.ndarray) -> dict:
        tr = np.bincount(labels[self.train], minlength=2).tolist()
        te = np.bincount(labels[self.test], minlength=2).tolist()
        notes = []
        if not len(self.train):
            notes.append("empty_training")
        elif 0 in tr:
            notes.append("training_single_class")
        if not len(self.test):
            notes.append("empty_test")
        elif 0 in te:
            notes.append("test_single_class_some_metrics_undefined")
        if self.details.get("target_unreachable"):
            notes.append("grown_region_target_unreachable")
        return {
            "strategy": self.strategy, "name": self.name, "terrain": self.terrain,
            "train": len(self.train), "test": len(self.test),
            "excluded": len(self.excluded), "buffer_m": self.buffer_m,
            "train_classes_0_1": tr, "test_classes_0_1": te,
            "trainable_binary": len(self.train) > 0 and all(tr),
            "two_class_test_metrics_defined": len(self.test) > 0 and all(te),
            "notes": notes, **self.details,
        }


def _verify_partition(part: Partition, universe: np.ndarray, n: int) -> None:
    vectors = [np.asarray(x, dtype=np.int64) for x in
               (part.train, part.test, part.excluded)]
    for values in vectors:
        if values.ndim != 1 or np.any(values < 0) or np.any(values >= n):
            raise ValueError(f"{part.name}: indice fora da base")
        if len(values) != len(np.unique(values)):
            raise ValueError(f"{part.name}: indices duplicados")
    combined = np.concatenate(vectors)
    if (len(combined) != len(universe)
            or not np.array_equal(np.sort(combined), np.sort(universe))):
        raise ValueError(f"{part.name}: treino/teste/exclusao nao formam particao exata")


def _grid(plan: ProcessingPlan, ti: int) -> tuple[float, tuple[int, int]]:
    item = plan.terrains[ti]
    if item.a is None:
        raise ValueError(f"{item.dataset_id}: grade E01A ausente")
    with np.load(item.a.data, allow_pickle=False) as data:
        h = float(data["h_m"])
        shape = tuple(int(x) for x in data["valid_cells"].shape)
    if not np.isfinite(h) or h <= 0 or len(shape) != 2:
        raise ValueError(f"{item.dataset_id}: grade invalida")
    return h, shape


def support_extents(profile: dict, h: float, extra_m: float = 0.) -> tuple[float, float]:
    """Separacao conservadora de centros que proibe intersecao entre suportes.

    S5 e S4 sao retangulos completos; S3 e quadrado, S2 inclui vizinhos.
    Um par de suportes nao intersecta se dx>sx OU dy>sy. O embargo considera
    a conjuncao dos dois intervalos para marcar amostras excluidas.
    """
    fc = profile["e01b"]["feature_config"]
    x4, y4 = ((fc["table_length_m"], fc["table_width_m"])
              if fc["table_azimuth_deg"] == 90
              else (fc["table_width_m"], fc["table_length_m"]))
    sx5 = fc["far_length_factor"] * x4
    sy5 = fc["far_width_factor"] * y4
    medium = (fc["medium_window_m"] if fc["medium_window_m"] is not None
              else fc["medium_window_cells"] * h)
    return (max(float(sx5), float(x4), float(medium), 3*h) + extra_m,
            max(float(sy5), float(y4), float(medium), 3*h) + extra_m)


def _dilate(test: np.ndarray, sx: int, sy: int) -> np.ndarray:
    """Integral image O(ny*nx), sem custo quadratico de pares treino-teste."""
    ny, nx = test.shape
    row = np.arange(ny)
    col = np.arange(nx)
    lo_r, hi_r = np.maximum(0, row-sy), np.minimum(ny, row+sy+1)
    lo_c, hi_c = np.maximum(0, col-sx), np.minimum(nx, col+sx+1)
    integral = np.pad(test.astype(np.int64), ((1, 0), (1, 0)))
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    count = (integral[hi_r[:, None], hi_c[None, :]]
             - integral[lo_r[:, None], hi_c[None, :]]
             - integral[hi_r[:, None], lo_c[None, :]]
             + integral[lo_r[:, None], lo_c[None, :]])
    return count > 0


def _spatial_partition(
    strategy: str, name: str, ti: int, test_global: np.ndarray,
    base: LearningBase, plan: ProcessingPlan, buffer_m: float, details: dict,
) -> Partition:
    samples = base.samples
    universe = np.flatnonzero(samples.dataset == ti)
    if not len(test_global):
        raise ValueError(f"{name}: regiao de teste vazia")
    h, (ny, nx) = _grid(plan, ti)
    sx_m, sy_m = support_extents(plan.profiles, h, buffer_m)
    rx = int(math.ceil(sx_m/h))
    ry = int(math.ceil(sy_m/h))
    mark = np.zeros((ny, nx), dtype=bool)
    tr, tc = samples.row[test_global], samples.col[test_global]
    mark[tr, tc] = True
    embargo = _dilate(mark, rx, ry)
    ur, uc = samples.row[universe], samples.col[universe]
    test_mask = np.isin(universe, test_global)
    excluded_mask = embargo[ur, uc] & ~test_mask
    train_mask = ~embargo[ur, uc] & ~test_mask
    if np.any(train_mask & (embargo[ur, uc])):
        raise AssertionError("Suportes de treinamento e teste sobrepostos")
    result = Partition(
        strategy, name, plan.terrains[ti].dataset_id,
        universe[train_mask], universe[test_mask], universe[excluded_mask],
        buffer_m, {**details, "required_support_dx_m": sx_m-buffer_m,
                   "required_support_dy_m": sy_m-buffer_m,
                   "effective_dx_m": rx*h, "effective_dy_m": ry*h,
                   "support_overlap_checked": True},
    )
    _verify_partition(result, universe, len(samples))
    return result


def _loto(base: LearningBase, plan: ProcessingPlan) -> list[Partition]:
    samples = base.samples
    groups = list(dict.fromkeys(samples.source_group.tolist()))
    result = []
    universe = np.arange(len(samples))
    for source in groups:
        test = np.flatnonzero(samples.source_group == source)
        train = np.flatnonzero(samples.source_group != source)
        terrains = [plan.terrains[i].dataset_id
                    for i in np.unique(samples.dataset[test])]
        part = Partition(
            "between", "LOTO_" + "+".join(terrains), "+".join(terrains),
            train, test, np.empty(0, dtype=np.int64), 0.,
            {"source_sha256": str(source), "terrain_count_in_holdout": len(terrains)},
        )
        _verify_partition(part, universe, len(samples))
        result.append(part)
    return result


def _random(base: LearningBase, folds: int, seed: int) -> list[Partition]:
    samples = base.samples
    rng = np.random.default_rng(seed)
    classes = [np.array_split(rng.permutation(np.flatnonzero(samples.label == y)), folds)
               for y in (0, 1)]
    universe = np.arange(len(samples))
    parts = []
    for k in range(folds):
        test = np.sort(np.concatenate((classes[0][k], classes[1][k]))).astype(np.int64)
        train = np.setdiff1d(universe, test, assume_unique=True)
        part = Partition("random", f"random_{k+1}", "todos", train, test,
                         np.empty(0, dtype=np.int64), 0.,
                         {"seed": seed, "methodology": "non_spatial_baseline"})
        _verify_partition(part, universe, len(samples))
        parts.append(part)
    return parts


def _blocks(base: LearningBase, plan: ProcessingPlan, settings) -> list[Partition]:
    samples = base.samples
    output = []
    orientation = settings.orientation
    for ti, terrain in enumerate(plan.terrains):
        items = np.flatnonzero(samples.dataset == ti)
        if not len(items):
            raise ValueError(f"{terrain.dataset_id}: sem celulas avaliaveis")
        h, _ = _grid(plan, ti)
        x, y = samples.x_m[items], samples.y_m[items]
        default_x = max(h, float(np.ptp(x)) / max(1, settings.folds*3))
        default_y = max(h, float(np.ptp(y)) / max(1, settings.folds*3))
        dx = settings.block_width_m or settings.block_size_m or default_x
        dy = settings.block_height_m or settings.block_size_m or default_y
        col = np.floor((x - np.min(x))/dx).astype(np.int64)
        row = np.floor((y - np.min(y))/dy).astype(np.int64)
        if orientation in ("x", "y"):
            coord = col if orientation == "x" else row
            unique = np.unique(coord)
            if len(unique) < settings.folds:
                raise ValueError(f"{terrain.dataset_id}: somente {len(unique)} "
                                 f"faixas {orientation}; ajuste dimensoes ou folds")
            groups = [np.isin(coord, chunk) for chunk in
                      np.array_split(unique, settings.folds)]
        elif orientation == "grid":
            pairs = np.unique(np.stack((row, col), axis=1), axis=0)
            groups = [(row == r) & (col == c) for r, c in pairs]
        else:
            raise ValueError(f"Orientacao B1 invalida: {orientation}")
        for number, mask in enumerate(groups, start=1):
            output.append(_spatial_partition(
                "spatial", f"{terrain.dataset_id}_B1_{orientation}_{number}",
                ti, items[mask], base, plan, settings.buffer_m or 0.,
                {"orientation": orientation, "block_width_m": dx,
                 "block_height_m": dy, "part_index": number,
                 "part_count": len(groups)},
            ))
    return output


def _grow_region(
    samples, universe: np.ndarray, seed_index: int, target: int,
) -> np.ndarray:
    """Crescimento conectado por 4-vizinhos com prioridade euclidiana a semente."""
    coords = {(int(samples.row[i]), int(samples.col[i])): int(i) for i in universe}
    sr, sc = int(samples.row[seed_index]), int(samples.col[seed_index])
    frontier = [(0, sr, sc)]
    visited = set()
    chosen = []
    while frontier and len(chosen) < target:
        _distance, row, col = heapq.heappop(frontier)
        key = (row, col)
        if key in visited:
            continue
        visited.add(key)
        value = coords.get(key)
        if value is None:
            continue
        chosen.append(value)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = row+dr, col+dc
            if (nr, nc) in coords and (nr, nc) not in visited:
                heapq.heappush(frontier, ((nr-sr)**2 + (nc-sc)**2, nr, nc))
    return np.asarray(chosen, dtype=np.int64)


def _grown(base: LearningBase, plan: ProcessingPlan, settings, seed: int) -> list[Partition]:
    samples = base.samples
    result = []
    for ti, terrain in enumerate(plan.terrains):
        universe = np.flatnonzero(samples.dataset == ti)
        if len(universe) == 0:
            raise ValueError(f"{terrain.dataset_id}: nenhuma amostra avaliavel")
        h, _ = _grid(plan, ti)
        target_area_m2 = (settings.region_area_m2 if settings.region_area_m2 is not None
                          else settings.region_fraction * len(universe) * h*h)
        target = max(1, int(math.ceil(target_area_m2 / (h*h))))
        rng = np.random.default_rng(np.random.SeedSequence([seed, ti, 503]))
        seeds = rng.choice(universe, size=settings.repeats,
                           replace=len(universe) < settings.repeats)
        for k, index in enumerate(seeds, start=1):
            test = _grow_region(samples, universe, int(index), target)
            result.append(_spatial_partition(
                "grown", f"{terrain.dataset_id}_B2_{k}", ti,
                test, base, plan, settings.buffer_m or 0.,
                {"seed": seed, "seed_cell_id": int(samples.cell_id[index]),
                 "target_n": target, "reached_n": len(test),
                 "target_unreachable": len(test) < target,
                 "repetition": k, "region_fraction": settings.region_fraction,
                 "requested_area_m2": float(target_area_m2),
                 "achieved_area_m2": float(len(test)*h*h)},
            ))
    return result


def create_protocols(
    experiment: Experiment, plan: ProcessingPlan, base: LearningBase,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, list[Partition]]:
    output = {}
    names = experiment.strategies
    for i, name in enumerate(names):
        if progress:
            progress(i, len(names), f"Construindo particoes: {name}")
        if name == "between":
            parts = _loto(base, plan)
        elif name == "spatial":
            parts = _blocks(base, plan, experiment.spatial)
        elif name == "grown":
            parts = _grown(base, plan, experiment.spatial, experiment.seed)
        elif name == "random":
            parts = _random(base, experiment.spatial.folds, experiment.seed)
        else:
            raise ValueError(f"Estrategia nao suportada: {name}")
        output[name] = parts
        if progress:
            progress(i + 1, len(names), f"{name}: {len(parts)} particoes verificadas")
    return output
