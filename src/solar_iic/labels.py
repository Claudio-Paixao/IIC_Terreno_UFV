"""E02: rotulagem geometrica deterministica, sem aprendizado ou locacao de mesas.

As janelas S4 e seus pesos sao os mesmos da E01B; o novo indicador de
desvio maximo e calculado nos vertices das intersecoes bilineares.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Callable

import numpy as np

from .features import _as_input, _window

OUTSIDE, UNKNOWN, UNFAVORABLE, FAVORABLE = -2, -1, 0, 1
FAIL_LONG, FAIL_CROSS, FAIL_RMSE, FAIL_MAX = 1, 2, 4, 8
FAIL_CROSS_NORTH, FAIL_CROSS_SOUTH, FAIL_CLEARANCE = 16, 32, 64
MISS_CENTER, MISS_COVERAGE, MISS_PLANE, MISS_METRIC, MISS_GEOMETRY = 1, 2, 4, 8, 16

FAIL_NAMES = {
    FAIL_LONG: "longitudinal_slope",
    FAIL_CROSS: "transverse_slope",
    FAIL_RMSE: "plane_rmse",
    FAIL_MAX: "plane_max_abs_residual",
    FAIL_CROSS_NORTH: "panel_relative_north",
    FAIL_CROSS_SOUTH: "panel_relative_south",
    FAIL_CLEARANCE: "panel_ground_clearance",
}
MISSING_NAMES = {
    MISS_CENTER: "central_cell_without_bilinear_support",
    MISS_COVERAGE: "footprint_not_fully_supported",
    MISS_PLANE: "plane_not_estimable",
    MISS_METRIC: "required_metric_missing",
    MISS_GEOMETRY: "residual_geometry_inconsistent",
}


@dataclass(frozen=True)
class LabelConfig:
    max_longitudinal_pct: float
    max_transverse_pct: float
    max_rmse_m: float | None = None
    max_abs_residual_m: float | None = None
    coverage_epsilon: float = 1e-9
    max_transverse_north_pct: float | None = None
    max_transverse_south_pct: float | None = None
    table_tilt_deg: float = 0.0
    north_is_positive_y: bool = False
    axis_height_m: float | None = None
    min_panel_clearance_m: float = 0.0

    @property
    def directional(self) -> bool:
        return (self.axis_height_m is not None
                or (self.max_transverse_north_pct is not None
                    and self.max_transverse_south_pct is not None))

    @property
    def clearance_mode(self) -> bool:
        return self.axis_height_m is not None

    def __post_init__(self) -> None:
        for name in ("max_longitudinal_pct", "max_transverse_pct",
                     "max_rmse_m", "max_abs_residual_m",
                     "max_transverse_north_pct", "max_transverse_south_pct",
                     "axis_height_m", "min_panel_clearance_m"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} deve ser finito e nao negativo")
        supplied = (self.max_transverse_north_pct is not None,
                    self.max_transverse_south_pct is not None)
        if supplied[0] != supplied[1]:
            raise ValueError("Informe os dois limites direcionais norte/sul")
        if self.directional and self.max_transverse_pct is not None:
            raise ValueError("Nao misture o limite transversal legado com limites direcionais")
        if not self.directional and self.max_transverse_pct is None:
            raise ValueError("Informe limite transversal absoluto ou ambos os direcionais")
        if not isinstance(self.table_tilt_deg, (float, int)) or not (
                math.isfinite(self.table_tilt_deg) and 0 <= self.table_tilt_deg <= 90):
            raise ValueError("table_tilt_deg deve estar entre 0 e 90 graus")
        if self.clearance_mode and self.axis_height_m <= 0:
            raise ValueError("Altura do eixo acima do solo no centro deve ser positiva")
        if not self.clearance_mode and self.min_panel_clearance_m:
            raise ValueError("Folga minima requer informar a altura do eixo")
        if not self.directional and self.table_tilt_deg != 0:
            raise ValueError("Inclinacao da mesa requer os dois limites transversais direcionais")
        if self.directional and not self.north_is_positive_y:
            raise ValueError(
                "Confirme explicitamente que +Y representa o norte da topografia")
        if self.max_rmse_m is None and self.max_abs_residual_m is None:
            raise ValueError("Habilite ao menos um limite de rugosidade")
        if (not math.isfinite(self.coverage_epsilon)
                or not 0 <= self.coverage_epsilon <= 1e-6):
            raise ValueError("coverage_epsilon deve representar apenas tolerancia numerica")

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class LabelMaps:
    arrays: dict[str, np.ndarray]
    counts: dict[str, int]


def _window_sizes(feature_config: Mapping[str, object]) -> tuple[float, float]:
    length = float(feature_config["table_length_m"])
    width = float(feature_config["table_width_m"])
    orientation = int(feature_config["table_azimuth_deg"])
    if not (math.isfinite(length) and math.isfinite(width) and length > 0 and width > 0):
        raise ValueError("Dimensoes da mesa invalidas no relatorio E01B")
    if orientation not in (0, 90):
        raise ValueError("Orientacao diferente da suportada pela E01B")
    return (width, length) if orientation == 0 else (length, width)


def _max_bilinear_residual(data: dict, j: int, i: int, width: float,
                           height: float, a: float, b: float,
                           max_samples: int, orientation: int = 90
                           ) -> tuple[float, float, float, float, float, float, float]:
    """Calcula intercepto WLS e max|z_h-plano| sem extrapolar a TIN.

    Em cada subretangulo axis-aligned, a diferenca entre uma funcao
    bilinear e um plano atinge seus extremos absolutos nos vertices.
    """
    (xx, yy, zz, _gx, _gy, weights, area, mask, _support,
     (j0, i0), (xc, yc)) = _window(
        data, j, i, width, height, max_samples, plane_quadrature=True)
    if area <= 0 or len(zz) < 4 or not math.isfinite(a + b):
        return math.nan, math.nan, 0.0, math.nan, math.nan, math.nan, math.nan
    intercept = float(np.dot(weights, zz-a*xx-b*yy)/area)
    h = data["h"]
    jj, ii = np.nonzero(mask)
    rows, cols = j0 + jj, i0 + ii
    left, right = xc-width/2, xc+width/2
    bottom, top = yc-height/2, yc+height/2
    xl = np.maximum(cols*h, left)
    xr = np.minimum((cols+1)*h, right)
    yb = np.maximum(rows*h, bottom)
    yt = np.minimum((rows+1)*h, top)
    nodes = data["z"]
    z00, z10 = nodes[rows,cols], nodes[rows,cols+1]
    z01, z11 = nodes[rows+1,cols], nodes[rows+1,cols+1]
    greatest = 0.0
    max_gx = 0.0
    max_gy = 0.0
    max_north_rise = 0.0
    max_south_rise = 0.0
    for x in (xl, xr):
        u = (x-cols*h)/h
        for y in (yb, yt):
            v = (y-rows*h)/h
            elevation = ((1-u)*(1-v)*z00 + u*(1-v)*z10
                         + (1-u)*v*z01 + u*v*z11)
            residual = elevation-(a*(x-xc)+b*(y-yc)+intercept)
            greatest = max(greatest, float(np.max(np.abs(residual))))
            # As derivadas de uma superficie bilinear sao lineares em
            # cada eixo ortogonal: seus modulos atingem maximos nos vertices.
            gx = ((1-v)*(z10-z00)+v*(z11-z01))/h
            gy = ((1-u)*(z01-z00)+u*(z11-z10))/h
            max_gx = max(max_gx, float(np.max(np.abs(gx))))
            max_gy = max(max_gy, float(np.max(np.abs(gy))))
            max_north_rise = max(max_north_rise, float(np.max(gy)))
            max_south_rise = max(max_south_rise, float(np.max(-gy)))
    if orientation == 90:
        local_l, local_w = max_gx, max_gy
    elif orientation == 0:
        local_l, local_w = max_gy, max_gx
    else:
        raise ValueError("Orientacao nao suportada para maxima declividade local")
    return (greatest, intercept, area, 100*local_l, 100*local_w,
            100*max_north_rise, 100*max_south_rise)



def _panel_min_clearance(
    data: dict, j: int, i: int, length: float, physical_width: float,
    tilt_deg: float, axis_height_m: float, max_samples: int,
) -> float:
    """Folga vertical minima entre superficie bilinear e modulo rigido.

    A largura fisica da mesa gira em torno do eixo central longitudinal:
    projecao no solo = W*cos(beta), borda norte desce W*sin(beta)/2.
    O eixo esta H metros acima da cota BILINEAR no centro da mesa.
    Um plano de modulo menos uma superficie bilinear e bilinear em cada
    intersecao; o minimo exato no modelo E01A ocorre nos vertices.
    Nao considera espessura de modulos, estrutura, variacao de eixo nem
    terreno abaixo da resolucao do levantamento.
    """
    h = data["h"]
    xc = (i+.5)*h
    yc = (j+.5)*h
    z = data["z"]
    if not data["valid"][j,i]:
        return math.nan
    center_z = float((z[j,i] + z[j,i+1] + z[j+1,i] + z[j+1,i+1])/4)
    beta = math.radians(tilt_deg)
    projected = physical_width * max(0., math.cos(beta))
    rise = physical_width * math.sin(beta) / 2
    min_clearance = math.inf

    if projected < 1e-9:
        # Mesa vertical: as duas bordas coincidem em XY. A borda
        # inferior fica H-W/2 acima da cota do terreno no eixo.
        left, right = xc-length/2, xc+length/2
        start, stop = max(0,int(math.floor(left/h))), min(
            data["valid"].shape[1],int(math.ceil(right/h)))
        if start >= stop or (stop-start) > max_samples:
            return math.nan
        columns = np.arange(start,stop)
        xl = np.maximum(columns*h,left)
        xr = np.minimum((columns+1)*h,right)
        good = xr > xl
        if not np.isclose(np.sum((xr-xl)[good]),length,atol=1e-8,rtol=1e-10):
            return math.nan
        if not np.all(data["valid"][j,columns[good]] &
                      (data["comp"][j,columns[good]] == data["comp"][j,i])):
            return math.nan
        for x in (xl[good],xr[good]):
            cols = columns[good]
            u=(x-cols*h)/h
            v=(yc-j*h)/h
            surface=((1-u)*(1-v)*z[j,cols] + u*(1-v)*z[j,cols+1]
                     +(1-u)*v*z[j+1,cols] + u*v*z[j+1,cols+1])
            clearance = center_z+axis_height_m-rise-surface
            min_clearance=min(min_clearance,float(np.min(clearance)))
        return min_clearance

    (_xx, _yy, _zz, _gx, _gy, _w, area, mask, _support,
     (j0,i0), (_xc,_yc)) = _window(
         data, j, i, length, projected, max_samples)
    nominal_area = length*projected
    if not np.isclose(area,nominal_area,atol=1e-8,rtol=1e-9):
        return math.nan
    jj,ii=np.nonzero(mask)
    if not len(ii):
        return math.nan
    rows,cols=j0+jj,i0+ii
    xl=np.maximum(cols*h,xc-length/2)
    xr=np.minimum((cols+1)*h,xc+length/2)
    yb=np.maximum(rows*h,yc-projected/2)
    yt=np.minimum((rows+1)*h,yc+projected/2)
    z00=z[rows,cols]
    z10=z[rows,cols+1]
    z01=z[rows+1,cols]
    z11=z[rows+1,cols+1]
    for x in (xl,xr):
        u=(x-cols*h)/h
        for y in (yb,yt):
            v=(y-rows*h)/h
            ground=((1-u)*(1-v)*z00 +u*(1-v)*z10
                    +(1-u)*v*z01 +u*v*z11)
            # Forma normalizada evita tan(beta), que diverge em 90 graus.
            panel=center_z+axis_height_m-(2*rise/projected)*(y-yc)
            min_clearance=min(min_clearance,float(np.min(panel-ground)))
    return min_clearance


def generate_labels(
    features: Mapping[str, np.ndarray],
    grid: Mapping[str, np.ndarray],
    feature_config: Mapping[str, object],
    config: LabelConfig,
    progress_update: Callable[[int, int], None] | None = None,
) -> LabelMaps:
    """Gera 0/1, com estados distintos para exterior e nao avaliavel.

    Rótulos aplicam-se ao terreno bruto, nao constituem verificacao estrutural.
    """
    data = _as_input(grid)
    shape = data["valid"].shape
    required = ("feature_valid", "cell_class", "s4_valid_fraction",
                "s4_has_support", "s4_plane_rank", "s4_plane_gx_mpm",
                "s4_plane_gy_mpm", "s4_grade_length_mpm",
                "s4_grade_width_mpm", "s4_plane_roughness_rmse_m")
    for name in required:
        if name not in features or np.asarray(features[name]).shape != shape:
            raise ValueError(f"Mapa E01B ausente ou com dimensoes incorretas: {name}")
    if not np.array_equal(np.asarray(features["cell_class"]), data["class"]):
        raise ValueError("Classes das celulas E01A e E01B discordantes")
    if not np.array_equal(np.asarray(features["feature_valid"], bool), data["valid"]):
        raise ValueError("Mascaras bilineares E01A e E01B discordantes")

    ww, hh = _window_sizes(feature_config)
    orientation = int(feature_config["table_azimuth_deg"])
    if config.directional and orientation != 90:
        raise ValueError(
            "Regra transversal norte/sul exige comprimento em X (orientacao E01B 90 graus); "
            "na orientacao 0, a largura esta em X e nao e norte/sul")
    max_samples = int(feature_config.get("max_window_samples", 250000))
    if max_samples < 4:
        raise ValueError("max_window_samples invalido")
    state = np.full(shape, UNKNOWN, dtype=np.int8)
    state[data["class"] == 0] = OUTSIDE
    fail = np.zeros(shape, dtype=np.uint8)
    missing = np.zeros(shape, dtype=np.uint8)
    rmax = np.full(shape, np.nan)
    intercept = np.full(shape, np.nan)
    local_l = np.full(shape, np.nan)
    local_w = np.full(shape, np.nan)
    local_north = np.full(shape, np.nan)
    local_south = np.full(shape, np.nan)
    min_panel_clearance = np.full(shape, np.nan)
    signed_angle_failure = np.zeros(shape, dtype=np.uint8)
    terrain_y_signed = np.asarray(features["s4_plane_gy_mpm"], float)*100.0
    ground_y_angle = np.degrees(np.arctan(terrain_y_signed / 100.0))
    relative_y_angle = (
        ground_y_angle + config.table_tilt_deg if config.directional
        else np.full(shape, np.nan))
    grade_l = np.abs(np.asarray(features["s4_grade_length_mpm"], float))*100.0
    grade_w = np.abs(np.asarray(features["s4_grade_width_mpm"], float))*100.0
    rmse = np.asarray(features["s4_plane_roughness_rmse_m"], float)
    coverage = np.asarray(features["s4_valid_fraction"], float)
    valid = data["valid"]
    rows = np.column_stack(np.nonzero(data["class"] != 0))
    total = len(rows)
    if progress_update:
        progress_update(0, total)
    for number, (j, i) in enumerate(rows, 1):
        j, i = int(j), int(i)
        reason = 0
        if not valid[j, i]:
            reason |= MISS_CENTER
        if not np.isfinite(coverage[j, i]) or coverage[j, i] < 1-config.coverage_epsilon:
            reason |= MISS_COVERAGE
        if (not np.isfinite(features["s4_has_support"][j, i])
                or features["s4_has_support"][j, i] < 0.5
                or features["s4_plane_rank"][j, i] != 3):
            reason |= MISS_PLANE
        if not all(math.isfinite(float(v)) for v in
                   (grade_l[j, i], grade_w[j, i], rmse[j, i],
                    features["s4_plane_gx_mpm"][j, i],
                    features["s4_plane_gy_mpm"][j, i])):
            reason |= MISS_METRIC
        if not reason:
            try:
                a = float(features["s4_plane_gx_mpm"][j, i])
                b = float(features["s4_plane_gy_mpm"][j, i])
                (observed, base, area, local_long, local_cross,
                 local_n, local_s) = _max_bilinear_residual(
                    data, j, i, ww, hh, a, b, max_samples, orientation)
                if (not math.isfinite(observed) or not math.isfinite(base)
                        or abs(area-ww*hh) > max(1e-8, ww*hh*config.coverage_epsilon)):
                    reason |= MISS_GEOMETRY
                else:
                    rmax[j, i] = observed
                    intercept[j, i] = base
                    local_l[j, i] = local_long
                    local_w[j, i] = local_cross
                    local_north[j, i] = local_n
                    local_south[j, i] = local_s
                    if config.clearance_mode:
                        minimum = _panel_min_clearance(
                            data, j, i, ww, hh,
                            config.table_tilt_deg, config.axis_height_m,
                            max_samples)
                        if not math.isfinite(minimum):
                            reason |= MISS_GEOMETRY
                        else:
                            min_panel_clearance[j,i] = minimum
            except (ValueError, OverflowError, FloatingPointError):
                reason |= MISS_GEOMETRY
        if reason:
            missing[j, i] = reason
        else:
            mask = 0
            if grade_l[j, i] > config.max_longitudinal_pct:
                mask |= FAIL_LONG
            if config.directional:
                # A comparacao angular continua como informacao historica.
                # Quando a altura do eixo foi informada, a regra transversal
                # passa a ser a INTERFERENCIA FISICA ao longo de toda a mesa.
                delta = relative_y_angle[j, i]
                if config.max_transverse_north_pct is not None:
                    north_cap = math.degrees(math.atan(config.max_transverse_north_pct/100))
                    south_cap = math.degrees(math.atan(config.max_transverse_south_pct/100))
                    if delta > north_cap:
                        signed_angle_failure[j,i] = FAIL_CROSS_NORTH
                    elif delta < -south_cap:
                        signed_angle_failure[j,i] = FAIL_CROSS_SOUTH
                if config.clearance_mode:
                    if min_panel_clearance[j,i] <= config.min_panel_clearance_m:
                        mask |= FAIL_CLEARANCE
                else:
                    mask |= signed_angle_failure[j,i]
            elif grade_w[j, i] > config.max_transverse_pct:
                mask |= FAIL_CROSS
            if config.max_rmse_m is not None and rmse[j, i] > config.max_rmse_m:
                mask |= FAIL_RMSE
            if config.max_abs_residual_m is not None and rmax[j, i] > config.max_abs_residual_m:
                mask |= FAIL_MAX
            fail[j, i] = mask
            state[j, i] = UNFAVORABLE if mask else FAVORABLE
        if progress_update and (number == total or number % max(1, total//100) == 0):
            progress_update(number, total)
    counts = {
        "favorable": int(np.count_nonzero(state == FAVORABLE)),
        "unfavorable": int(np.count_nonzero(state == UNFAVORABLE)),
        "not_evaluable": int(np.count_nonzero(state == UNKNOWN)),
        "outside": int(np.count_nonzero(state == OUTSIDE)),
    }
    for bit, name in FAIL_NAMES.items():
        counts["violations_"+name] = int(np.count_nonzero(fail & bit))
    counts["violations_any_transverse"] = int(np.count_nonzero(
        fail & (FAIL_CROSS | FAIL_CROSS_NORTH | FAIL_CROSS_SOUTH | FAIL_CLEARANCE)))
    counts["angle_diagnostic_north_excess"] = int(np.count_nonzero(
        signed_angle_failure == FAIL_CROSS_NORTH))
    counts["angle_diagnostic_south_excess"] = int(np.count_nonzero(
        signed_angle_failure == FAIL_CROSS_SOUTH))
    for bit, name in MISSING_NAMES.items():
        counts["missing_"+name] = int(np.count_nonzero(missing & bit))
    arrays = {
        "label_binary": np.where(state >= 0, state, -1).astype(np.int8),
        "status_code": state,
        "failure_mask": fail,
        "missing_mask": missing,
        "s4_plane_max_abs_residual_m": rmax,
        "s4_plane_intercept_m": intercept,
        "s4_grade_length_abs_pct": grade_l,
        "s4_grade_width_abs_pct": grade_w,
        "s4_local_max_longitudinal_pct": local_l,
        "s4_local_max_transverse_pct": local_w,
        "s4_local_max_north_rise_pct": local_north,
        "s4_local_max_south_rise_pct": local_south,
        "s4_grade_north_signed_pct": terrain_y_signed,
        "s4_ground_north_angle_deg": ground_y_angle,
        "s4_table_relative_north_angle_deg": relative_y_angle,
        "s4_panel_min_clearance_m": min_panel_clearance,
        "s4_axis_height_required_no_contact_m": np.where(
            np.isfinite(min_panel_clearance),
            config.axis_height_m-min_panel_clearance if config.clearance_mode else np.nan,
            np.nan),
        "s4_angle_diagnostic_mask": signed_angle_failure,
    }
    return LabelMaps(arrays, counts)
