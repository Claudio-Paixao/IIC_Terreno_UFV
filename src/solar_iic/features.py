"""E01B: atributos geométricos multiescala sobre grade aprovada pela E01A.

API numérica independente de CLI, Tkinter e treinamento. Todas as operações
são no sistema métrico local da grade; nunca preenche exterior ou lacunas.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import deque
from typing import Mapping, Callable
import math

import numpy as np


FEATURE_COLUMNS = (
    "s1_z_center_m", "s1_gx_mpm", "s1_gy_mpm", "s1_slope_pct",
    "s1_aspect_sin", "s1_aspect_cos",
    "s2_neighbor_slope_mean_pct", "s2_neighbor_slope_sd_pct",
    "s2_neighbor_dz_rms_m", "s2_neighbor_dz_maxabs_m",
    "s2_neighbor_gradient_delta_rms_pct",
    "s3_slope_mean_pct", "s3_slope_sd_pct", "s3_z_range_m",
    "s3_gradient_heterogeneity_pct",
    "s4_plane_gx_mpm", "s4_plane_gy_mpm",
    "s4_grade_length_mpm", "s4_grade_width_mpm",
    "s4_plane_roughness_rmse_m", "s4_z_range_m", "s4_slope_max_pct",
    "s5_slope_mean_pct", "s5_slope_sd_pct", "s5_z_range_m",
    "s5_plane_roughness_rmse_m", "s5_contiguous_fraction",
)
SUPPORT_COLUMNS = (
    "s2_neighbors_valid_n", "s2_neighbors_valid_fraction",
    "s3_valid_fraction", "s3_support_n", "s3_has_support",
    "s4_valid_fraction", "s4_support_n", "s4_plane_rank", "s4_has_support",
    "s5_valid_fraction", "s5_support_n", "s5_plane_rank", "s5_has_support",
)


@dataclass(frozen=True)
class FeatureConfig:
    table_length_m: float
    table_width_m: float
    table_azimuth_deg: int = 90
    medium_window_cells: int | None = 5
    medium_window_m: float | None = None
    far_length_factor: float = 3.0
    far_width_factor: float = 3.0
    max_window_samples: int = 250_000

    def __post_init__(self) -> None:
        for name in ("table_length_m", "table_width_m", "far_length_factor",
                     "far_width_factor"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} deve ser finito e positivo")
        if self.far_length_factor <= 1 or self.far_width_factor <= 1:
            raise ValueError("Fatores da vizinhança distante devem ser > 1")
        if self.table_azimuth_deg not in (0, 90):
            raise ValueError("Por enquanto, a orientação deve ser 0 ou 90 graus")
        if (self.medium_window_cells is None) == (self.medium_window_m is None):
            raise ValueError("Defina exatamente um de medium_window_cells ou medium_window_m")
        if self.medium_window_cells is not None:
            if not isinstance(self.medium_window_cells, int) or self.medium_window_cells < 1:
                raise ValueError("medium_window_cells deve ser inteiro positivo")
        if self.medium_window_m is not None:
            if not math.isfinite(self.medium_window_m) or self.medium_window_m <= 0:
                raise ValueError("medium_window_m deve ser positivo")
        if not isinstance(self.max_window_samples, int) or self.max_window_samples < 4:
            raise ValueError("max_window_samples inválido")

    def medium_size_m(self, h: float) -> float:
        return (float(self.medium_window_m) if self.medium_window_m is not None
                else self.medium_window_cells * h)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class FeatureMaps:
    arrays: dict[str, np.ndarray]
    config: FeatureConfig
    ny: int
    nx: int

    def feature(self, name: str) -> np.ndarray:
        return self.arrays[name]


def _as_input(source: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    required = ("z_nodes_m", "valid_cells", "component_nodes",
                "active_area_m2", "cell_class", "h_m", "x_origin_m", "y_origin_m")
    missing = [key for key in required if key not in source]
    if missing:
        raise ValueError(f"Grade E01A incompleta: {', '.join(missing)}")
    z = np.asarray(source["z_nodes_m"], dtype=float)
    valid = np.asarray(source["valid_cells"], dtype=bool)
    comp = np.asarray(source["component_nodes"], dtype=np.int32)
    area = np.asarray(source["active_area_m2"], dtype=float)
    cls = np.asarray(source["cell_class"], dtype=np.uint8)
    if valid.ndim != 2 or z.shape != (valid.shape[0] + 1, valid.shape[1] + 1):
        raise ValueError("Dimensões da grade incompatíveis")
    if comp.shape != z.shape or area.shape != valid.shape or cls.shape != valid.shape:
        raise ValueError("Matrizes espaciais incompatíveis")
    h = float(np.asarray(source["h_m"]))
    if not math.isfinite(h) or h <= 0:
        raise ValueError("Resolução h inválida")
    if not np.all(np.isfinite(area)) or np.any(area < -1e-9) or np.any(area > h*h + 1e-8):
        raise ValueError("Áreas das células inválidas")
    if np.any(valid & (~np.isfinite(z[:-1,:-1]) | ~np.isfinite(z[1:,:-1]) |
                       ~np.isfinite(z[:-1,1:]) | ~np.isfinite(z[1:,1:]))):
        raise ValueError("Há células marcadas válidas com cotas ausentes")
    if np.any(valid & (cls != 1)):
        raise ValueError("Célula bilinear válida não pode ser exterior ou parcial")
    if np.any((cls == 0) & (area > h*h*1e-8)):
        raise ValueError("Células exteriores com área positiva")
    return {"z": z, "valid": valid, "comp": comp[:-1,:-1],
            "area": area, "class": cls, "h": h,
            "x0": float(np.asarray(source["x_origin_m"])),
            "y0": float(np.asarray(source["y_origin_m"]))}


def _empty(shape, *names: str) -> dict[str, np.ndarray]:
    return {name: np.full(shape, np.nan, dtype=np.float64) for name in names}


def _neighbors(data: dict, maps: dict[str, np.ndarray]) -> None:
    valid, comp = data["valid"], data["comp"]
    z = maps["s1_z_center_m"]
    gx, gy = maps["s1_gx_mpm"], maps["s1_gy_mpm"]
    slope = maps["s1_slope_pct"]
    shape = valid.shape
    n = np.zeros(shape, dtype=np.float64)
    total = np.zeros(shape); total2 = np.zeros(shape)
    dz2 = np.zeros(shape); dzmax = np.zeros(shape); dg2 = np.zeros(shape)
    ny, nx = shape
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if di == dj == 0:
                continue
            jr = slice(max(0, -dj), min(ny, ny-dj))
            ir = slice(max(0, -di), min(nx, nx-di))
            js = slice(max(0, dj), min(ny, ny+dj))
            ins = slice(max(0, di), min(nx, nx+di))
            mask = valid[jr, ir] & valid[js, ins] & (comp[jr, ir] == comp[js, ins])
            if not np.any(mask):
                continue
            m = mask.astype(float)
            v = slope[js, ins]
            d = z[js, ins] - z[jr, ir]
            grad2 = (gx[js, ins]-gx[jr, ir])**2 + (gy[js, ins]-gy[jr, ir])**2
            n[jr, ir] += m
            total[jr, ir] += np.where(mask, v, 0)
            total2[jr, ir] += np.where(mask, v*v, 0)
            dz2[jr, ir] += np.where(mask, d*d, 0)
            dzmax[jr, ir] = np.maximum(dzmax[jr, ir], np.where(mask, abs(d), 0))
            dg2[jr, ir] += np.where(mask, grad2, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total/n
        var = np.maximum(0, total2/n-mean**2)
        maps["s2_neighbor_slope_mean_pct"] = np.where((n>=1) & valid, mean, np.nan)
        maps["s2_neighbor_slope_sd_pct"] = np.where((n>=2) & valid, np.sqrt(var), np.nan)
        maps["s2_neighbor_dz_rms_m"] = np.where((n>=1) & valid, np.sqrt(dz2/n), np.nan)
        maps["s2_neighbor_dz_maxabs_m"] = np.where((n>=1) & valid, dzmax, np.nan)
        maps["s2_neighbor_gradient_delta_rms_pct"] = np.where(
            (n>=1) & valid, 100*np.sqrt(dg2/n), np.nan)
    maps["s2_neighbors_valid_n"] = np.where(valid, n, np.nan)
    maps["s2_neighbors_valid_fraction"] = np.where(valid, n/8, np.nan)


def _window(data: dict, center_j: int, center_i: int,
            width_m: float, height_m: float, max_samples: int, *,
            plane_quadrature: bool = False) -> tuple:
    """Intersecoes exatas janela/grade e pontos de amostragem bilineares.

    S3 preserva centroides ponderados por area. S4/S5 utilizam quadratura
    de Gauss-Legendre 2x2 em CADA intersecao: integra exatamente os
    momentos do plano e o RMS de superficies bilineares. Mesmo uma
    janela menor que h tem quatro pontos independentes e posto 3.
    A mascara e a matriz de pesos continuam indexadas por celula.
    """
    h, valid, comp, z = data["h"], data["valid"], data["comp"], data["z"]
    ny, nx = valid.shape
    xc = (center_i+0.5)*h
    yc = (center_j+0.5)*h
    l, r = xc-width_m/2, xc+width_m/2
    b, t = yc-height_m/2, yc+height_m/2
    i0, i1 = max(0, int(math.floor(l/h))), min(nx, int(math.ceil(r/h)))
    j0, j1 = max(0, int(math.floor(b/h))), min(ny, int(math.ceil(t/h)))
    if i1 <= i0 or j1 <= j0:
        return (np.empty(0),)*6 + (0.0, np.empty((0, 0), bool),
                                 np.empty((0, 0)), (j0,i0), (xc,yc))
    sample_multiplier = 4 if plane_quadrature else 1
    if (i1-i0)*(j1-j0)*sample_multiplier > max_samples:
        raise ValueError("Janela excede max_window_samples; use grade mais grossa "
                         "ou reduza dimensões/fatores")
    cols=np.arange(i0, i1)
    rows=np.arange(j0, j1)
    xl=np.maximum(cols*h, l); xr=np.minimum((cols+1)*h, r)
    yb=np.maximum(rows*h, b); yt=np.minimum((rows+1)*h, t)
    wx=np.maximum(0, xr-xl); wy=np.maximum(0, yt-yb)
    wt=wy[:,None]*wx[None,:]
    mask=(valid[j0:j1,i0:i1] &
          (comp[j0:j1,i0:i1] == comp[center_j,center_i]) & (wt>0))
    support=np.where(mask,wt,0.0)
    jj,ii=np.nonzero(mask)
    if not len(jj):
        return (np.empty(0),)*6 + (0.0, mask, support,
                                 (j0,i0), (xc,yc))
    if plane_quadrature:
        # Abscissas +-1/sqrt(3), pesos iguais, quatro pontos por
        # retangulo recortado. Area exata em cada ponto = wt/4.
        ii4 = np.repeat(ii, 4)
        jj4 = np.repeat(jj, 4)
        signs_x = np.tile(np.array([-1., 1., -1., 1.]), len(ii))
        signs_y = np.tile(np.array([-1., -1., 1., 1.]), len(jj))
        x = ((xl[ii4]+xr[ii4])/2
             + wx[ii4]*signs_x/(2*math.sqrt(3)))
        y = ((yb[jj4]+yt[jj4])/2
             + wy[jj4]*signs_y/(2*math.sqrt(3)))
        sample_w = np.repeat(support[jj, ii]/4, 4)
        ii, jj = ii4, jj4
    else:
        x=(xl[ii]+xr[ii])/2
        y=(yb[jj]+yt[jj])/2
        sample_w=support[jj, ii]
    u=(x-(cols[ii]*h))/h
    v=(y-(rows[jj]*h))/h
    zz=z[j0+jj,i0+ii]
    z10=z[j0+jj,i0+ii+1]
    z01=z[j0+jj+1,i0+ii]
    z11=z[j0+jj+1,i0+ii+1]
    elevation=(1-u)*(1-v)*zz + u*(1-v)*z10 + (1-u)*v*z01 + u*v*z11
    gx=((1-v)*(z10-zz)+v*(z11-z01))/h
    gy=((1-u)*(z01-zz)+u*(z11-z10))/h
    return (x-xc,y-yc,elevation,gx,gy,sample_w,
            float(support.sum()),mask,support,(j0,i0),(xc,yc))


def _stats(x: np.ndarray, y: np.ndarray, z: np.ndarray,
           gx: np.ndarray, gy: np.ndarray, w: np.ndarray,
           area: float, *, fit_plane: bool = False) -> dict:
    if not len(z) or area <= 0:
        return {"n":0, "slope_mean":np.nan, "slope_sd":np.nan,
                "z_range":np.nan, "gradient_sd":np.nan,
                "plane_gx":np.nan, "plane_gy":np.nan, "roughness":np.nan,
                "slope_max":np.nan, "rank":0}
    slope=100*np.hypot(gx,gy)
    sm=float(np.dot(w,slope)/area)
    sd=float(np.sqrt(max(0, np.dot(w,(slope-sm)**2)/area)))
    xmean=float(np.dot(w,gx)/area)
    ymean=float(np.dot(w,gy)/area)
    grad_sd=100*float(np.sqrt(max(0,np.dot(w,(gx-xmean)**2+(gy-ymean)**2)/area)))
    result={"n":len(z),"slope_mean":sm,"slope_sd":sd,
            "z_range":float(np.max(z)-np.min(z)), "gradient_sd":grad_sd,
            "plane_gx":np.nan, "plane_gy":np.nan, "roughness":np.nan,
            "slope_max":float(np.max(slope)), "rank":0}
    if not fit_plane or len(z)<4:
        return result
    X=np.column_stack((x,y,np.ones(len(z))))
    sw=np.sqrt(w)
    A=sw[:,None]*X
    try:
        coef, _, rank, singular=np.linalg.lstsq(A,sw*z,rcond=None)
        result["rank"]=int(rank)
        if rank!=3 or singular[-1] <= 0 or singular[0]/singular[-1]>1e10:
            return result
        resid=z-X@coef
        result.update(plane_gx=float(coef[0]),plane_gy=float(coef[1]),
                      roughness=float(np.sqrt(np.dot(w,resid*resid)/area)))
    except np.linalg.LinAlgError:
        pass
    return result


def _connected_fraction(mask: np.ndarray, weight: np.ndarray,
                        local_center: tuple[int,int]) -> float:
    if not mask.size or weight.sum()<=0:
        return np.nan
    row,col=local_center
    if not (0<=row<mask.shape[0] and 0<=col<mask.shape[1] and mask[row,col]):
        return np.nan
    checked=np.zeros_like(mask, dtype=bool)
    checked[row,col]=True
    stack=deque([(row,col)])
    used=0.0
    while stack:
        j,i=stack.pop()
        used+=weight[j,i]
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
            yy,xx=j+dy,i+dx
            if (0<=yy<mask.shape[0] and 0<=xx<mask.shape[1]
                    and mask[yy,xx] and not checked[yy,xx]):
                checked[yy,xx]=True
                stack.append((yy,xx))
    return float(min(1,max(0,used/weight.sum())))


def extract_features(source: Mapping[str, np.ndarray],
                     config: FeatureConfig, *,
                     progress_update: Callable[[int, int], None] | None = None
                     ) -> FeatureMaps:
    """Calcula atributos S1-S5 para todas as células internas válidas.

    Células parciais permanecem no mapa com metadados geométricos e atributos
    NaN; uma janela com suporte parcial mantém dimensões nominais e reporta
    fração de área realmente amostrada.
    """
    d=_as_input(source)
    h,z,valid=d["h"],d["z"],d["valid"]
    ny,nx=valid.shape
    c00,c10,c01,c11=z[:-1,:-1],z[:-1,1:],z[1:,:-1],z[1:,1:]
    gx=(c10+c11-c00-c01)/(2*h)
    gy=(c01+c11-c00-c10)/(2*h)
    mag=np.hypot(gx,gy)
    maps=_empty(valid.shape,*FEATURE_COLUMNS,*SUPPORT_COLUMNS)
    maps.update({
        "row":np.broadcast_to(np.arange(ny)[:,None],(ny,nx)).copy(),
        "col":np.broadcast_to(np.arange(nx)[None,:],(ny,nx)).copy(),
        "cell_id":np.arange(nx*ny,dtype=np.int64).reshape(ny,nx),
        "x_center_m":d["x0"]+(np.arange(nx)[None,:]+.5)*h+np.zeros((ny,1)),
        "y_center_m":d["y0"]+(np.arange(ny)[:,None]+.5)*h+np.zeros((1,nx)),
        "active_area_m2":d["area"].copy(),
        "cell_coverage":np.clip(d["area"]/(h*h),0,1),
        "cell_class":d["class"].copy(),
        "component_id":np.where(valid,d["comp"],-1),
        "feature_valid":valid.copy(),
        "s1_aspect_defined":valid & (mag>1e-12),
    })
    maps["s1_z_center_m"]=np.where(valid,(c00+c10+c01+c11)/4,np.nan)
    maps["s1_gx_mpm"]=np.where(valid,gx,np.nan)
    maps["s1_gy_mpm"]=np.where(valid,gy,np.nan)
    maps["s1_slope_pct"]=np.where(valid,100*mag,np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        maps["s1_aspect_sin"]=np.where(maps["s1_aspect_defined"],-gx/mag,np.nan)
        maps["s1_aspect_cos"]=np.where(maps["s1_aspect_defined"],-gy/mag,np.nan)
    _neighbors(d,maps)
    medium=config.medium_size_m(h)
    if config.table_azimuth_deg==0:
        w4,h4=config.table_width_m,config.table_length_m
        w5,h5=config.table_width_m*config.far_width_factor,config.table_length_m*config.far_length_factor
    else:
        w4,h4=config.table_length_m,config.table_width_m
        w5,h5=config.table_length_m*config.far_length_factor,config.table_width_m*config.far_width_factor
    valid_positions=np.column_stack(np.nonzero(valid))
    total=len(valid_positions)
    if progress_update is not None:
        progress_update(0,total)
    # Limitar eventos: aproximadamente um por percentual, não um por célula.
    last_bucket=-1
    for index,(j,i) in enumerate(valid_positions,1):
        for scale,width,height in ((3,medium,medium),(4,w4,h4),(5,w5,h5)):
            xx,yy,zz,gxx,gyy,weight,area,mask,weights,(j0,i0),_ = _window(
                d,int(j),int(i),width,height,config.max_window_samples,
                plane_quadrature=(scale in (4,5)))
            frac=float(min(1,max(0,area/(width*height))))
            maps[f"s{scale}_valid_fraction"][j,i]=frac
            maps[f"s{scale}_support_n"][j,i]=len(zz)
            stats=_stats(xx,yy,zz,gxx,gyy,weight,area,fit_plane=(scale!=3))
            if scale==3:
                maps["s3_slope_mean_pct"][j,i]=stats["slope_mean"]
                maps["s3_slope_sd_pct"][j,i]=stats["slope_sd"] if stats["n"]>=2 else np.nan
                maps["s3_z_range_m"][j,i]=stats["z_range"]
                maps["s3_gradient_heterogeneity_pct"][j,i]=stats["gradient_sd"] if stats["n"]>=2 else np.nan
                maps["s3_has_support"][j,i]=float(stats["n"]>=2)
            elif scale==4:
                maps["s4_plane_rank"][j,i]=stats["rank"]
                maps["s4_plane_gx_mpm"][j,i]=stats["plane_gx"]
                maps["s4_plane_gy_mpm"][j,i]=stats["plane_gy"]
                a,b=stats["plane_gx"],stats["plane_gy"]
                if config.table_azimuth_deg==0:
                    maps["s4_grade_length_mpm"][j,i]=b
                    maps["s4_grade_width_mpm"][j,i]=a
                else:
                    maps["s4_grade_length_mpm"][j,i]=a
                    maps["s4_grade_width_mpm"][j,i]=-b
                maps["s4_plane_roughness_rmse_m"][j,i]=stats["roughness"]
                maps["s4_z_range_m"][j,i]=stats["z_range"]
                maps["s4_slope_max_pct"][j,i]=stats["slope_max"]
                maps["s4_has_support"][j,i]=float(np.isfinite(stats["roughness"]))
            else:
                maps["s5_plane_rank"][j,i]=stats["rank"]
                maps["s5_slope_mean_pct"][j,i]=stats["slope_mean"]
                maps["s5_slope_sd_pct"][j,i]=stats["slope_sd"] if stats["n"]>=2 else np.nan
                maps["s5_z_range_m"][j,i]=stats["z_range"]
                maps["s5_plane_roughness_rmse_m"][j,i]=stats["roughness"]
                maps["s5_contiguous_fraction"][j,i]=_connected_fraction(
                    mask,weights,(int(j)-j0,int(i)-i0))
                maps["s5_has_support"][j,i]=float(np.isfinite(stats["roughness"]))
        if progress_update is not None:
            bucket=index*100//max(1,total)
            if bucket>last_bucket:
                last_bucket=bucket
                progress_update(index,total)
    return FeatureMaps(maps,config,ny,nx)


MINIMAL_PREDICTORS = (
    "s1_gx_mpm", "s1_gy_mpm",
    "s2_neighbor_dz_rms_m", "s2_neighbor_gradient_delta_rms_pct",
    "s3_z_range_m", "s3_slope_sd_pct",
    "s4_plane_gx_mpm", "s4_plane_gy_mpm",
    "s4_plane_roughness_rmse_m", "s4_z_range_m", "s4_slope_max_pct",
    "s5_slope_mean_pct", "s5_plane_roughness_rmse_m",
    "s5_contiguous_fraction",
)
