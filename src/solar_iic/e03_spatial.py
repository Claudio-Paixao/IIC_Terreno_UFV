"""E03: consulta espacial por indices de grade, sem usar rotulos como preditores.

Uma adjacencia de oito vizinhos e topologica na grade, nao prova contato
geometrico entre diagonais. Suporte por aresta exige duas celulas bilineares
validas da mesma componente topografica.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

_OFFSETS_4 = ((-1, 0), (0, 1), (1, 0), (0, -1))
_OFFSETS_8 = ((-1, -1), (-1, 0), (-1, 1),
              (0, -1), (0, 1),
              (1, -1), (1, 0), (1, 1))
_RESERVED = frozenset({"label_binary", "status_code", "failure_mask",
                       "missing_mask", "target", "failure_reasons",
                       "missing_reasons"})


@dataclass(frozen=True)
class Neighbor:
    """Descricao de uma posicao vizinha, mesmo quando esta fora da grade."""
    row: int
    col: int
    cell_id: int | None
    in_grid: bool
    status_code: int | None
    component_id: int | None
    same_component: bool
    shares_edge: bool
    supported_edge: bool
    attributes: dict[str, float | int | bool | None] = field(default_factory=dict)

    @property
    def in_domain(self) -> bool:
        return self.in_grid and self.status_code != -2

    @property
    def evaluable(self) -> bool:
        return self.status_code in (0, 1)


@dataclass
class SpatialIndex:
    """Acesso O(1) a celulas vizinhas sem persistir uma lista de arestas.

    Os arrays sao matrizes (ny,nx) de UMA execucao e UM cenario. Os atributos
    devem vir da E01B; rotulos e indicadores E02 nao sao aceitos neste campo.
    """
    dataset_id: str
    scenario_id: str
    status_code: np.ndarray
    component_id: np.ndarray
    feature_valid: np.ndarray
    attributes: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.scenario_id:
            raise ValueError("dataset_id e scenario_id sao obrigatorios")
        self.status_code = np.asarray(self.status_code)
        self.component_id = np.asarray(self.component_id)
        self.feature_valid = np.asarray(self.feature_valid)
        if self.status_code.ndim != 2 or not all(
            arr.shape == self.status_code.shape
            for arr in (self.component_id, self.feature_valid)
        ):
            raise ValueError("status, componentes e validade devem ser matrizes 2D iguais")
        if self.status_code.dtype.kind not in "iu" or self.component_id.dtype.kind not in "iu":
            raise ValueError("status e componentes devem conter inteiros")
        if self.feature_valid.dtype.kind != "b":
            raise ValueError("feature_valid deve conter booleanos")
        if not np.all(np.isin(self.status_code, (-2, -1, 0, 1))):
            raise ValueError("status_code invalido")
        if np.any(self.component_id < -1):
            raise ValueError("component_id invalido")
        if np.any(self.feature_valid & (self.component_id < 0)):
            raise ValueError("celulas geometricamente validas exigem componente")
        if np.any((self.status_code >= 0) & ~self.feature_valid):
            raise ValueError("rotulo binario sem suporte geometrico central")
        if np.any((self.status_code == -2) & self.feature_valid):
            raise ValueError("celula exterior nao pode ter suporte geometrico")
        attrs = dict(self.attributes)
        for name, values in attrs.items():
            if (name in _RESERVED or name.startswith("label_")
                    or not name.startswith(("s1_", "s2_", "s3_", "s4_", "s5_"))):
                raise ValueError(f"atributo nao permitido para vizinhanca: {name}")
            arr = np.asarray(values)
            if arr.shape != self.status_code.shape or arr.dtype.kind not in "biuf":
                raise ValueError(f"atributo com forma ou tipo incorreto: {name}")
            attrs[name] = arr
        self.attributes = attrs

    @property
    def shape(self) -> tuple[int, int]:
        return self.status_code.shape

    def cell_id(self, row: int, col: int) -> int:
        ny, nx = self.shape
        if not (0 <= row < ny and 0 <= col < nx):
            raise IndexError("celula fora da grade")
        return row * nx + col

    def row_col(self, cell_id: int) -> tuple[int, int]:
        if not isinstance(cell_id, (int, np.integer)) or isinstance(cell_id, (bool, np.bool_)):
            raise TypeError("cell_id deve ser inteiro")
        ny, nx = self.shape
        if cell_id < 0 or cell_id >= ny * nx:
            raise IndexError("cell_id fora da grade")
        return divmod(int(cell_id), nx)

    def neighbors(self, cell_id: int, *, connectivity: int = 8,
                  attribute_names: tuple[str, ...] = ()) -> tuple[Neighbor, ...]:
        """Retorna os 4/8 deslocamentos, incluindo ausentes fora da grade.

        Nao fornece os rotulos dos vizinhos como atributos de treinamento.
        status_code e exposto exclusivamente para auditoria e visualizacao.
        """
        row, col = self.row_col(cell_id)
        if connectivity not in (4, 8):
            raise ValueError("connectivity deve ser 4 ou 8")
        for name in attribute_names:
            if name not in self.attributes:
                raise KeyError(f"atributo E01B indisponivel: {name}")
        ny, nx = self.shape
        base_comp = int(self.component_id[row, col])
        base_valid = bool(self.feature_valid[row, col])
        records: list[Neighbor] = []
        offsets = _OFFSETS_4 if connectivity == 4 else _OFFSETS_8
        for dr, dc in offsets:
            rr, cc = row + dr, col + dc
            edge = abs(dr) + abs(dc) == 1
            if not (0 <= rr < ny and 0 <= cc < nx):
                records.append(Neighbor(rr, cc, None, False, None, None,
                                        False, edge, False))
                continue
            other_comp = int(self.component_id[rr, cc])
            same = (base_valid and bool(self.feature_valid[rr, cc])
                    and base_comp >= 0 and base_comp == other_comp)
            values: dict[str, float | int | bool | None] = {}
            for name in attribute_names:
                value = self.attributes[name][rr, cc].item()
                values[name] = (value if not isinstance(value, (float, np.floating))
                                or np.isfinite(value) else None)
            records.append(Neighbor(rr, cc, rr*nx + cc, True,
                                    int(self.status_code[rr, cc]), other_comp,
                                    same, edge, bool(same and edge), values))
        return tuple(records)
