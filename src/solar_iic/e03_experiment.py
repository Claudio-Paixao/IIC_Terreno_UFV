"""E03 — especificacao persistente dos experimentos (sem executar treinamento).

Caminhos relativos sao interpretados em relacao ao diretorio de trabalho
do projeto, e nao ao local do arquivo JSON. Nenhuma importacao abre GUI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Mapping

SCHEMA = "solar_iic/e03_experiment/1.0"
STRATEGIES = ("between", "spatial", "grown", "random")
STAGES = ("e01a", "e01b", "e02")


def _positive_optional(value: float | None, name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, (float, int))
                              or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} deve ser positivo e finito")


@dataclass(frozen=True)
class SpatialSettings:
    block_size_m: float | None = None
    buffer_m: float | None = None
    folds: int = 5
    orientation: str = "x"  # x, y ou grid para B1
    block_width_m: float | None = None
    block_height_m: float | None = None
    region_fraction: float = 0.20  # B2: fracao alvo de celulas avaliaveis
    repeats: int = 5  # B2: validacao espacial repetida, nao K-fold
    region_area_m2: float | None = None  # opcional: area fisica desejada

    def __post_init__(self) -> None:
        _positive_optional(self.block_size_m, "block_size_m")
        if self.buffer_m is not None and (
            isinstance(self.buffer_m, bool)
            or not isinstance(self.buffer_m, (float, int))
            or not math.isfinite(self.buffer_m) or self.buffer_m < 0
        ):
            raise ValueError("buffer_m deve ser finito e nao negativo")
        if isinstance(self.folds, bool) or not isinstance(self.folds, int) or self.folds < 2:
            raise ValueError("folds deve ser inteiro >= 2")
        if self.orientation not in ("x", "y", "grid"):
            raise ValueError("orientation deve ser x, y ou grid")
        _positive_optional(self.block_width_m, "block_width_m")
        _positive_optional(self.block_height_m, "block_height_m")
        _positive_optional(self.region_area_m2, "region_area_m2")
        if (isinstance(self.region_fraction, bool)
                or not isinstance(self.region_fraction, (int, float))
                or not math.isfinite(self.region_fraction)
                or not 0 < self.region_fraction < 1):
            raise ValueError("region_fraction deve estar estritamente entre 0 e 1")
        if (isinstance(self.repeats, bool) or not isinstance(self.repeats, int)
                or self.repeats < 1):
            raise ValueError("repeats deve ser inteiro positivo")

    def as_dict(self) -> dict:
        return {"block_size_m": self.block_size_m, "buffer_m": self.buffer_m,
                "folds": self.folds, "orientation": self.orientation,
                "block_width_m": self.block_width_m,
                "block_height_m": self.block_height_m,
                "region_fraction": self.region_fraction, "repeats": self.repeats,
                "region_area_m2": self.region_area_m2}


@dataclass(frozen=True)
class Experiment:
    manifests: tuple[str, ...] = ()
    strategies: tuple[str, ...] = ("between", "spatial", "random")
    spatial: SpatialSettings = field(default_factory=SpatialSettings)
    seed: int = 2026
    # Contratos explicitos: e01a={mode, fixed_h_m, config};
    # e01b={feature_config}; e02={label_config}.
    stage_profiles: Mapping[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(not isinstance(p, str) or not p.strip() for p in self.manifests):
            raise ValueError("Cada manifesto precisa de um caminho nao vazio")
        if len(set(self.manifests)) != len(self.manifests):
            raise ValueError("Manifestos duplicados")
        if not self.strategies or len(set(self.strategies)) != len(self.strategies):
            raise ValueError("Selecione estrategias sem repeticoes")
        if any(v not in STRATEGIES for v in self.strategies):
            raise ValueError("Estrategia invalida: between, spatial, grown ou random")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed deve ser inteiro nao negativo")
        if not isinstance(self.spatial, SpatialSettings):
            raise TypeError("spatial deve ser SpatialSettings")
        if not isinstance(self.stage_profiles, Mapping):
            raise TypeError("stage_profiles deve ser um objeto")
        for stage, content in self.stage_profiles.items():
            if stage not in STAGES or not isinstance(content, dict):
                raise ValueError("Perfil de etapa invalido")
            expected = {"e01a": ("mode", "config"),
                        "e01b": ("feature_config",),
                        "e02": ("label_config",)}[stage]
            if any(k not in content for k in expected):
                raise ValueError(f"Perfil {stage} incompleto: {expected}")
            if stage == "e01a":
                if content["mode"] not in ("auto", "fixed", "budget"):
                    raise ValueError("Modo E01A invalido")
                if content["mode"] == "fixed":
                    _positive_optional(content.get("fixed_h_m"), "fixed_h_m")
                    if content.get("fixed_h_m") is None:
                        raise ValueError("E01A fixed exige fixed_h_m")
            for name in expected:
                if name != "mode" and not isinstance(content[name], dict):
                    raise ValueError(f"Perfil {stage}.{name} deve ser objeto")
        if not _json_finite(self.as_dict()):
            raise ValueError("Perfis contem valores JSON invalidos ou nao finitos")

    def as_dict(self) -> dict:
        return {"schema": SCHEMA, "manifests": list(self.manifests),
                "strategies": list(self.strategies), "spatial": self.spatial.as_dict(),
                "seed": self.seed, "stage_profiles": dict(self.stage_profiles)}

    @classmethod
    def from_dict(cls, value: dict) -> "Experiment":
        if not isinstance(value, dict) or value.get("schema") != SCHEMA:
            raise ValueError("Esquema E03 desconhecido")
        allowed = {"schema", "manifests", "strategies", "spatial", "seed", "stage_profiles"}
        if set(value) - allowed:
            raise ValueError("Campos E03 desconhecidos")
        paths, strategies = value.get("manifests", []), value.get("strategies", ("between", "spatial", "random"))
        settings = value.get("spatial", {})
        if not isinstance(paths, list) or not isinstance(strategies, list):
            raise ValueError("manifests e strategies devem ser listas")
        if not isinstance(settings, dict) or set(settings)-{
            "block_size_m", "buffer_m", "folds", "orientation", "block_width_m",
            "block_height_m", "region_fraction", "repeats", "region_area_m2"
        }:
            raise ValueError("spatial invalido")
        return cls(tuple(paths), tuple(strategies), SpatialSettings(**settings),
                   value.get("seed", 2026), value.get("stage_profiles", {}))

    def resolved_manifests(self, workspace: Path | str = ".") -> tuple[Path, ...]:
        root = Path(workspace).resolve()
        paths = tuple((root / path).resolve() for path in self.manifests)
        if len(set(paths)) != len(paths):
            raise ValueError("Manifestos duplicados apos resolucao de caminhos")
        return paths

    def with_added_manifest(self, path: Path | str, workspace: Path | str = ".") -> "Experiment":
        candidate = Path(path)
        resolved = (candidate if candidate.is_absolute()
                    else Path(workspace) / candidate).resolve()
        if resolved.suffix.lower() != ".json" or not resolved.name.lower().endswith(".manifest.json"):
            raise ValueError("Selecione um arquivo *.manifest.json")
        if resolved in self.resolved_manifests(workspace):
            return self
        root = Path(workspace).resolve()
        try:
            relative = str(resolved.relative_to(root))
        except ValueError:
            relative = str(resolved)
        return Experiment(self.manifests + (relative,), self.strategies,
                          self.spatial, self.seed, self.stage_profiles)

    def without_indices(self, indices: set[int]) -> "Experiment":
        return Experiment(tuple(p for i, p in enumerate(self.manifests) if i not in indices),
                          self.strategies, self.spatial, self.seed, self.stage_profiles)


def _json_finite(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_finite(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_json_finite(v) for v in value)
    return value is None or isinstance(value, (str, bool, int))


def load_experiment(path: Path | str) -> Experiment:
    return Experiment.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def save_experiment(experiment: Experiment, path: Path | str) -> None:
    """Substituicao atomica; diretorio de configuracao nao e criado implicitamente."""
    target = Path(path)
    import tempfile
    fd, name = tempfile.mkstemp(prefix=".e03_", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(experiment.as_dict(), out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)
