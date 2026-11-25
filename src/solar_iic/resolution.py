"""E01A: reconstrução bilinear mascarada de uma TIN 2,5D em grade regular.

A TIN não é modificada. Apenas células completamente interiores a uma mesma
componente recebem reconstrução; bordas e lacunas permanecem sem dados.
A busca não assume monotonicidade da qualidade com o passo da grade.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
import math
from time import perf_counter
import tracemalloc
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.tri import Triangulation

if TYPE_CHECKING:
    from solar_terrain.mesh import TerrainMesh


class ReconstructionError(ValueError):
    """Malha incompatível com a reconstrução ou configuração inválida."""


@dataclass(frozen=True)
class ResolutionConfig:
    min_h_m: float
    max_h_m: float
    max_rmse_m: float
    max_p99_m: float
    max_abs_error_m: float
    h_precision_m: float = 0.05
    min_coverage: float = 0.99
    min_component_coverage: float = 0.95
    sample_count: int = 8192
    min_component_samples: int = 16
    seed: int = 2026
    max_cells: int = 1_000_000
    initial_probes: int = 12
    max_evaluations: int = 120
    batch_size: int = 100_000

    def __post_init__(self) -> None:
        positive = ("min_h_m", "max_h_m", "h_precision_m", "max_rmse_m",
                    "max_p99_m", "max_abs_error_m")
        for name in positive:
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ReconstructionError(f"{name} deve ser finito e positivo")
        if self.min_h_m >= self.max_h_m:
            raise ReconstructionError("min_h_m deve ser menor que max_h_m")
        for name in ("min_coverage", "min_component_coverage"):
            value = getattr(self, name)
            if not (0 < value <= 1):
                raise ReconstructionError(f"{name} deve pertencer a (0, 1]")
        for name in ("sample_count", "min_component_samples", "max_cells",
                     "initial_probes", "max_evaluations", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ReconstructionError(f"{name} deve ser inteiro positivo")
        if self.initial_probes < 2 or self.max_evaluations < self.initial_probes:
            raise ReconstructionError("max_evaluations deve ser >= initial_probes >= 2")


@dataclass
class RegularSurface:
    x_origin_m: float
    y_origin_m: float
    h_m: float
    z_nodes_m: np.ndarray
    component_nodes: np.ndarray
    valid_cells: np.ndarray

    @property
    def nx(self) -> int:
        return int(self.valid_cells.shape[1])

    @property
    def ny(self) -> int:
        return int(self.valid_cells.shape[0])

    def interpolate(self, xy: np.ndarray, component: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """z bilinear; fora do domínio estrito devolve NaN e máscara False."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("xy deve possuir formato (N, 2)")
        u = (xy[:, 0] - self.x_origin_m) / self.h_m
        v = (xy[:, 1] - self.y_origin_m) / self.h_m
        i = np.floor(u).astype(np.int64)
        j = np.floor(v).astype(np.int64)
        inside = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        ok = np.zeros(len(xy), dtype=bool)
        if inside.any():
            k = np.flatnonzero(inside)
            ii, jj = i[k], j[k]
            good = self.valid_cells[jj, ii]
            if component is not None:
                good &= self.component_nodes[jj, ii] == np.asarray(component)[k]
            ok[k] = good
        result = np.full(len(xy), np.nan)
        if ok.any():
            k = np.flatnonzero(ok)
            ii, jj = i[k], j[k]
            a, b = u[k] - ii, v[k] - jj
            z = self.z_nodes_m
            result[k] = ((1-a)*(1-b)*z[jj, ii] + a*(1-b)*z[jj, ii+1]
                         + (1-a)*b*z[jj+1, ii] + a*b*z[jj+1, ii+1])
        return result, ok

    def cell_center_elevations(self) -> np.ndarray:
        z = self.z_nodes_m
        centers = (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:]) / 4
        return np.where(self.valid_cells, centers, np.nan)


@dataclass
class ValidationSamples:
    xy_m: np.ndarray
    z_m: np.ndarray
    components: np.ndarray
    weights_m2: np.ndarray


@dataclass
class CandidateMetrics:
    h_m: float
    nx: int
    ny: int
    total_cells: int
    valid_cells: int
    covered_samples: int
    total_samples: int
    coverage: float
    component_coverage: dict[str, float]
    rmse_m: float | None
    p99_abs_error_m: float | None
    max_abs_error_m: float | None
    feasible: bool
    reason: str
    elapsed_s: float
    peak_tracemalloc_bytes: int
    estimated_grid_bytes: int


@dataclass
class ResolutionResult:
    config: ResolutionConfig
    candidates: list[CandidateMetrics]
    selected: CandidateMetrics | None
    search_status: str
    unresolved_upper_h_m: float | None
    eval_point_count: int

    def to_dict(self) -> dict:
        return {
            "algorithm": "e01a_bilinear_tin_strict_boundary_v1",
            "config": asdict(self.config),
            "selected": asdict(self.selected) if self.selected else None,
            "search_status": self.search_status,
            "unresolved_upper_h_m": self.unresolved_upper_h_m,
            "eval_point_count": self.eval_point_count,
            "candidates": [asdict(c) for c in self.candidates],
        }


def _face_topology(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retorna componentes das faces e arestas de fronteira (sem mutar a TIN)."""
    import collections

    n = len(faces)
    neighbors = [[] for _ in range(n)]
    occurrences: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    for f, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            occurrences[tuple(sorted((int(u), int(v))))].append(f)
    boundary = []
    for edge, adjacent in occurrences.items():
        if len(adjacent) == 1:
            boundary.append(edge)
        elif len(adjacent) == 2:
            i, j = adjacent
            neighbors[i].append(j)
            neighbors[j].append(i)
        else:
            raise ReconstructionError("TIN possui aresta não-manifold; revise a etapa topográfica")
    component = np.full(n, -1, np.int32)
    cid = 0
    for start in range(n):
        if component[start] != -1:
            continue
        component[start] = cid
        queue = [start]
        for f in queue:
            for other in neighbors[f]:
                if component[other] == -1:
                    component[other] = cid
                    queue.append(other)
        cid += 1
    return component, np.asarray(boundary, dtype=np.int32).reshape(-1, 2)


class TinReference:
    """Consulta vetorizada de z diretamente nas faces originais da TIN."""

    def __init__(self, mesh: TerrainMesh):
        self.mesh = mesh
        self.vertices = np.asarray(mesh.vertices, dtype=np.float64)
        self.faces = np.asarray(mesh.faces, dtype=np.int32)
        # Soldagem EXATA em memória para recuperar a conectividade de DAEs
        # com costuras exportadas em vértices XYZ repetidos. A fonte não muda.
        unique_vertices, inverse = np.unique(self.vertices, axis=0,
                                              return_inverse=True)
        if len(unique_vertices) != len(self.vertices):
            self.faces = inverse[self.faces].astype(np.int32)
            self.vertices = unique_vertices
        if not len(self.faces):
            raise ReconstructionError("TIN sem faces triangulares")
        if mesh.metadata.get("units_internal", "m") != "m":
            raise ReconstructionError("TIN deve utilizar metros como unidade interna")
        triangles = self.vertices[self.faces]
        dx1 = triangles[:, 1, 0] - triangles[:, 0, 0]
        dy1 = triangles[:, 1, 1] - triangles[:, 0, 1]
        dx2 = triangles[:, 2, 0] - triangles[:, 0, 0]
        dy2 = triangles[:, 2, 1] - triangles[:, 0, 1]
        det = dx1*dy2 - dx2*dy1
        if np.any(~np.isfinite(det)) or np.any(np.abs(det) <= 1e-10):
            raise ReconstructionError("TIN contém triângulos degenerados em XY")
        self.face_area = np.abs(det)/2
        dz1 = triangles[:, 1, 2] - triangles[:, 0, 2]
        dz2 = triangles[:, 2, 2] - triangles[:, 0, 2]
        self.gradient_x = (dz1*dy2 - dz2*dy1)/det
        self.gradient_y = (dx1*dz2 - dx2*dz1)/det
        self.face_p0 = triangles[:, 0, :].copy()
        self.origin = self.vertices[:, :2].min(axis=0)
        self.extent = self.vertices[:, :2].max(axis=0) - self.origin
        if not np.all(np.isfinite(self.vertices)) or np.any(self.extent <= 0):
            raise ReconstructionError("TIN contém coordenadas inválidas ou extensão insuficiente")
        self.components, boundary = _face_topology(self.faces)
        self.boundary_xy = self.vertices[boundary, :2] - self.origin
        self.n_components = int(self.components.max())+1
        # Sempre validar o centroide de cada face, independentemente do
        # localizador usado; centros devem pertencer à face correspondente.
        # Média em coordenadas LOCAIS: evita cancelamento ao fazer média
        # de UTM grandes (~7,5e6) antes de subtrair a origem, importante
        # para faces finas como as encontradas no levantamento Areal.
        centers = (triangles[:, :, :2] - self.origin).mean(axis=1)
        try:
            triangulation = Triangulation(self.vertices[:, 0] - self.origin[0],
                                          self.vertices[:, 1] - self.origin[1],
                                          triangles=self.faces)
            self.finder = triangulation.get_trifinder()
            found = np.asarray(self.finder(centers[:, 0], centers[:, 1]))
            if np.any(found != np.arange(len(self.faces))):
                first = int(np.flatnonzero(found != np.arange(len(self.faces)))[0])
                raise ReconstructionError(
                    f"TIN possui projeções XY sobrepostas ou ambíguas; "
                    f"centróide da face {first} localizado na face {found[first]}")
        except ReconstructionError:
            raise
        except Exception as exc:
            # Matplotlib pode recusar uma malha geometricamente válida que
            # veio de um CAD. Usar índice espacial só se for possível provar
            # que nenhuma dupla de faces se sobrepõe em área XY positiva.
            from .xy_finder import InvalidXYSurface, SpatialTinFinder
            try:
                alternate = SpatialTinFinder(self.vertices,self.faces,self.origin)
                found = np.asarray(alternate(centers[:, 0], centers[:, 1]))
                invalid = np.flatnonzero(found != np.arange(len(self.faces)))
                if len(invalid):
                    first=int(invalid[0])
                    raise InvalidXYSurface(
                        f"TIN com projeções XY ambíguas: centróide da face "
                        f"{first} localizado na face {int(found[first])}")
                self.finder = alternate
            except InvalidXYSurface as invalid:
                raise ReconstructionError(str(invalid)) from exc
            except Exception as fallback_exc:
                raise ReconstructionError(
                    "Não foi possível localizar faces da TIN em XY. "
                    f"Matplotlib: {type(exc).__name__}: {exc}. "
                    f"Índice alternativo: {type(fallback_exc).__name__}: "
                    f"{fallback_exc}. Revise a topologia ou a projeção XY do DAE."
                ) from fallback_exc

    def elevations_at(self, x_local: np.ndarray, y_local: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        face = np.asarray(self.finder(x_local, y_local), dtype=np.int32)
        z = np.full(len(face), np.nan)
        ok = face >= 0
        if ok.any():
            f = face[ok]
            z[ok] = (self.face_p0[f, 2]
                     + self.gradient_x[f] * (x_local[ok]+self.origin[0]-self.face_p0[f, 0])
                     + self.gradient_y[f] * (y_local[ok]+self.origin[1]-self.face_p0[f, 1]))
        return z, face

    def validation_samples(self, cfg: ResolutionConfig) -> ValidationSamples:
        """Amostras de área por componente, fixadas uma vez por busca."""
        if cfg.sample_count < self.n_components*cfg.min_component_samples:
            raise ReconstructionError("sample_count insuficiente para amostrar todas as componentes")
        rng = np.random.default_rng(cfg.seed)
        component_areas = np.bincount(self.components, weights=self.face_area,
                                      minlength=self.n_components)
        allocation = (np.full(self.n_components, cfg.min_component_samples, dtype=np.int64)
                      + rng.multinomial(cfg.sample_count - self.n_components*cfg.min_component_samples,
                                        component_areas/component_areas.sum()))
        faces_drawn, weights = [], []
        for c, n in enumerate(allocation):
            ids = np.flatnonzero(self.components == c)
            selected = rng.choice(ids, size=int(n), replace=True,
                                  p=self.face_area[ids]/component_areas[c])
            faces_drawn.append(selected)
            weights.append(np.full(int(n), component_areas[c]/n))
        chosen = np.concatenate(faces_drawn)
        ww = np.concatenate(weights)
        tri = self.vertices[self.faces[chosen]]
        u = np.sqrt(rng.random(len(chosen)))
        v = rng.random(len(chosen))
        # Distribuição uniforme sobre a área, independente de qualquer h candidato.
        bary = np.column_stack((1-u, u*(1-v), u*v))
        pts = np.einsum('ni,nij->nj', bary, tri)
        return ValidationSamples(xy_m=pts[:, :2], z_m=pts[:, 2],
                                 components=self.components[chosen], weights_m2=ww)


def _boundary_mask(reference: TinReference, h: float, nx: int, ny: int) -> np.ndarray:
    """Rasteriza segmentos de fronteira por travessia exata de linhas de grade.

    Inclui lacunas internas e contornos de componentes. Células tocadas por
    qualquer fronteira são excluídas, inclusive a que contém um anel inteiro.
    """
    mask = np.zeros((ny, nx), dtype=bool)

    def flag_points(x: np.ndarray, y: np.ndarray) -> None:
        u, v = x/h, y/h
        ix, iy = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        ix_alt = np.where(np.abs(u-np.rint(u)) < 1e-10, ix-1, ix)
        iy_alt = np.where(np.abs(v-np.rint(v)) < 1e-10, iy-1, iy)
        for a in (ix, ix_alt):
            for b in (iy, iy_alt):
                ok = (a >= 0) & (a < nx) & (b >= 0) & (b < ny)
                mask[b[ok], a[ok]] = True

    for edge in reference.boundary_xy:
        p, q = edge
        delta = q-p
        ts = [np.array([0., 1.])]
        for axis in (0, 1):
            if delta[axis] == 0:
                continue
            v0, v1 = p[axis]/h, q[axis]/h
            ks = np.arange(math.floor(min(v0, v1))+1, math.ceil(max(v0, v1)))
            t = (ks*h - p[axis])/delta[axis]
            ts.append(t[(t > 1e-12) & (t < 1-1e-12)])
        cuts = np.unique(np.concatenate(ts))
        mid = (cuts[:-1]+cuts[1:])/2
        t = np.concatenate((cuts, mid))
        xy = p[None, :] + t[:, None]*delta[None, :]
        flag_points(xy[:, 0], xy[:, 1])
    return mask


def reconstruct(reference: TinReference, h_m: float, max_cells: int,
                batch_size: int = 100_000) -> RegularSurface:
    """Gera nós e máscara bilinear com fronteiras estritamente preservadas."""
    if not (math.isfinite(h_m) and h_m > 0):
        raise ReconstructionError("h deve ser finito e positivo")
    nx, ny = (int(math.ceil(float(v)/h_m)) for v in reference.extent)
    if nx*ny > max_cells:
        raise ReconstructionError(f"grade ultrapassa max_cells={max_cells}")
    if nx < 1 or ny < 1:
        raise ReconstructionError("dimensão de grade inválida")
    z = np.full((ny+1, nx+1), np.nan, dtype=np.float64)
    comp = np.full((ny+1, nx+1), -1, dtype=np.int32)
    flat_z, flat_comp = z.ravel(), comp.ravel()
    total = (nx+1)*(ny+1)
    for start in range(0, total, batch_size):
        end = min(total, start+batch_size)
        linear = np.arange(start, end, dtype=np.int64)
        iy, ix = np.divmod(linear, nx+1)
        query_z, face_idx = reference.elevations_at(ix.astype(float)*h_m,
                                                     iy.astype(float)*h_m)
        flat_z[start:end] = query_z
        found = face_idx >= 0
        target_comp = np.full(len(face_idx), -1, np.int32)
        target_comp[found] = reference.components[face_idx[found]]
        flat_comp[start:end] = target_comp
    c00, c10, c01, c11 = comp[:-1, :-1], comp[:-1, 1:], comp[1:, :-1], comp[1:, 1:]
    valid = ((c00 >= 0) & (c00 == c10) & (c00 == c01) & (c00 == c11))
    valid &= ~_boundary_mask(reference, h_m, nx, ny)
    return RegularSurface(float(reference.origin[0]), float(reference.origin[1]),
                          float(h_m), z, comp, valid)


def _weighted_p99(values: np.ndarray, weights: np.ndarray) -> float:
    ids = np.argsort(values)
    vals, ww = values[ids], weights[ids]
    q = np.searchsorted(np.cumsum(ww), 0.99*ww.sum(), side="left")
    return float(vals[min(q, len(vals)-1)])


def measure_candidate(reference: TinReference, cfg: ResolutionConfig,
                      samples: ValidationSamples, h_m: float) -> CandidateMetrics:
    start = perf_counter()
    # tracemalloc relata alocação rastreada por Python/NumPy; não é RSS do processo.
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()
    surface = None
    reason = ""
    try:
        surface = reconstruct(reference, h_m, cfg.max_cells, cfg.batch_size)
        predicted, covered = surface.interpolate(samples.xy_m, samples.components)
        weighted_coverage = float(samples.weights_m2[covered].sum()/samples.weights_m2.sum())
        by_comp = {}
        for c in range(reference.n_components):
            which = samples.components == c
            by_comp[str(c)] = float(covered[which].mean())
        if covered.any():
            errors = np.abs(predicted[covered]-samples.z_m[covered])
            weights = samples.weights_m2[covered]
            rmse = float(np.sqrt(np.average(errors*errors, weights=weights)))
            p99 = _weighted_p99(errors, weights)
            maximum = float(np.max(errors))
        else:
            rmse = p99 = maximum = None
        reasons = []
        if weighted_coverage < cfg.min_coverage:
            reasons.append("cobertura global insuficiente")
        if any(v < cfg.min_component_coverage for v in by_comp.values()):
            reasons.append("cobertura insuficiente em componente")
        if rmse is None or rmse > cfg.max_rmse_m:
            reasons.append("RMSE excede tolerância")
        if p99 is None or p99 > cfg.max_p99_m:
            reasons.append("P99 excede tolerância")
        if maximum is None or maximum > cfg.max_abs_error_m:
            reasons.append("erro máximo excede tolerância")
        feasible = not reasons
        reason = "; ".join(reasons) if reasons else "critérios atendidos"
        nx, ny = surface.nx, surface.ny
        valid_cells = int(surface.valid_cells.sum())
        covered_samples = int(covered.sum())
        estimated = (surface.z_nodes_m.nbytes + surface.component_nodes.nbytes
                     + surface.valid_cells.nbytes)
    except ReconstructionError as exc:
        nx, ny = (int(math.ceil(float(v)/h_m)) for v in reference.extent)
        valid_cells = covered_samples = 0
        weighted_coverage = 0.
        by_comp = {str(c): 0. for c in range(reference.n_components)}
        rmse = p99 = maximum = None
        feasible = False
        reason = str(exc)
        estimated = (nx+1)*(ny+1)*12 + nx*ny
    _, peak = tracemalloc.get_traced_memory()
    if not tracing:
        tracemalloc.stop()
    return CandidateMetrics(h_m=float(h_m), nx=nx, ny=ny, total_cells=nx*ny,
                            valid_cells=valid_cells, covered_samples=covered_samples,
                            total_samples=len(samples.z_m), coverage=weighted_coverage,
                            component_coverage=by_comp, rmse_m=rmse,
                            p99_abs_error_m=p99, max_abs_error_m=maximum,
                            feasible=feasible, reason=reason,
                            elapsed_s=perf_counter()-start,
                            peak_tracemalloc_bytes=max(0, peak-mem_start),
                            estimated_grid_bytes=int(estimated))


def select_resolution(mesh: TerrainMesh, cfg: ResolutionConfig,
                      on_evaluation=None
                      ) -> tuple[ResolutionResult, RegularSurface | None]:
    """Busca numérica não monótona; só declara precisão se intervalos esgotados.

    A propriedade 'maior h' é certificável apenas na discretização investigada:
    com orçamento finito, ilhas estreitas de viabilidade podem não ser detectadas.
    """
    reference = TinReference(mesh)
    samples = reference.validation_samples(cfg)
    evaluated: dict[float, CandidateMetrics] = {}
    best: CandidateMetrics | None = None

    def evaluate(h: float) -> CandidateMetrics:
        nonlocal best
        h = float(h)
        if h not in evaluated:
            if len(evaluated) >= cfg.max_evaluations:
                raise RuntimeError("budget exceeded")
            metric = measure_candidate(reference, cfg, samples, h)
            evaluated[h] = metric
            if on_evaluation is not None:
                on_evaluation(len(evaluated), cfg.max_evaluations)
            if metric.feasible and (best is None or metric.h_m > best.h_m):
                best = metric
        return evaluated[h]

    probes = np.geomspace(cfg.min_h_m, cfg.max_h_m, cfg.initial_probes)
    for h in probes:
        evaluate(float(h))
    # Priorizar regiões de h alto, mas nunca descartar intervalo por duas falhas.
    pending: list[tuple[float, float, float]] = []
    for lo, hi in zip(probes[:-1], probes[1:]):
        heapq.heappush(pending, (-float(hi), float(lo), float(hi)))
    while pending and len(evaluated) < cfg.max_evaluations:
        _, lo, hi = heapq.heappop(pending)
        if hi-lo <= cfg.h_precision_m:
            continue
        if best is not None and hi <= best.h_m+cfg.h_precision_m:
            continue
        middle = (lo+hi)/2
        if not lo < middle < hi:
            continue
        evaluate(middle)
        heapq.heappush(pending, (-middle, lo, middle))
        heapq.heappush(pending, (-hi, middle, hi))

    # Restante relevante acima da precisão pretendida, inclusive sem monotonicidade.
    unresolved = [hi for _, lo, hi in pending
                  if hi-lo > cfg.h_precision_m
                  and (best is None or hi > best.h_m+cfg.h_precision_m)]
    status = ("budget_limited" if unresolved else
              "precision_explored" if best is not None else "no_feasible_at_precision")
    final_surface = (reconstruct(reference, best.h_m, cfg.max_cells, cfg.batch_size)
                     if best is not None else None)
    result = ResolutionResult(cfg, sorted(evaluated.values(), key=lambda e: e.h_m),
                              best, status, max(unresolved) if unresolved else None,
                              len(samples.z_m))
    return result, final_surface