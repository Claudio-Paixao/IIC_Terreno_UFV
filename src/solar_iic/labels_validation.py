"""Amostragem independente na TIN para auditar rotulos E02.

O teste usa interpolacao por faces triangulares, sem reutilizar os atributos
S1-S5 como referencia. O RMS e o maximo por amostragem nao sao extremos
certificados da TIN nem validacao estrutural em campo.
"""
from __future__ import annotations

import csv
from pathlib import Path
import math

import numpy as np

from solar_terrain.dataset import load_dataset
from .resolution import TinReference
from .labels import LabelConfig, LabelMaps, FAVORABLE, UNFAVORABLE
from .labels_sources import LabelSources


def validate_tin_sample(
    source: LabelSources, upstream: dict[str, np.ndarray],
    labels: LabelMaps, config: LabelConfig, destination: Path, *,
    sample_count: int = 30, samples_per_axis: int = 9, seed: int = 2026,
) -> dict:
    """Compara indicadores e classificacao com superfice TIN diretamente."""
    if not 1 <= sample_count <= 2000:
        raise ValueError("sample_count deve ficar entre 1 e 2000")
    if not 3 <= samples_per_axis <= 100:
        raise ValueError("samples_per_axis deve ficar entre 3 e 100")
    surface = load_dataset(source.manifest, artifact=source.artifact)
    tin = TinReference(surface)
    states = labels.arrays["status_code"]
    selected = np.flatnonzero((states == FAVORABLE) | (states == UNFAVORABLE))
    rng = np.random.default_rng(seed)
    # Amostra balanceada por classe quando possivel, mantendo IDs estaveis.
    a = np.flatnonzero(states.ravel() == FAVORABLE)
    b = np.flatnonzero(states.ravel() == UNFAVORABLE)
    choice = []
    for indices in (a, b):
        amount = min(len(indices), sample_count//2)
        if amount:
            choice.extend(rng.choice(indices, size=amount, replace=False).tolist())
    remaining = sample_count-len(choice)
    other = np.setdiff1d(selected, np.asarray(choice, dtype=np.int64))
    if remaining and len(other):
        choice.extend(rng.choice(other, size=min(remaining, len(other)),
                                 replace=False).tolist())
    choice = sorted(map(int, choice))
    feature_conf = source.e01b_info["feature_config"]
    long_m = float(feature_conf["table_length_m"])
    cross_m = float(feature_conf["table_width_m"])
    azimuth = int(feature_conf["table_azimuth_deg"])
    width, height = ((cross_m, long_m) if azimuth == 0
                     else (long_m, cross_m))
    xoff = ((np.arange(samples_per_axis)+.5)/samples_per_axis-.5)*width
    yoff = ((np.arange(samples_per_axis)+.5)/samples_per_axis-.5)*height
    dx, dy = (v.ravel() for v in np.meshgrid(xoff, yoff))
    nx = states.shape[1]
    fields = ("cell_id", "e02_status", "tin_status", "agreement",
              "valid_tin_samples", "samples_requested",
              "tin_grade_longitudinal_pct", "tin_grade_transverse_pct",
              "tin_rmse_m", "tin_sample_max_abs_residual_m",
              "e02_grade_longitudinal_pct", "e02_grade_transverse_pct",
              "e02_rmse_m", "e02_max_bilinear_residual_m",
              "surface_sample_rmse_m", "surface_sample_max_abs_error_m",
              "tin_relative_north_angle_deg", "e02_relative_north_angle_deg",
              "tin_sample_min_panel_clearance_m",
              "e02_bilinear_min_panel_clearance_m")
    comparisons = 0
    agreements = 0
    surface_differences = []
    with destination.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for idx in choice:
            j, i = divmod(idx, nx)
            xc = float(upstream["x_center_m"][j, i])
            yc = float(upstream["y_center_m"][j, i])
            xx = xc + dx
            yy = yc + dy
            tin_z, face = tin.elevations_at(xx-tin.origin[0], yy-tin.origin[1])
            available = np.isfinite(tin_z) & (face >= 0)
            if not np.all(available):
                writer.writerow((
                    idx, int(states[j,i]), "", "", int(available.sum()),
                    len(available), *("" for _ in range(len(fields)-6))))
                continue
            xx_local, yy_local = xx-xc, yy-yc
            design = np.column_stack((xx_local, yy_local, np.ones(len(xx))))
            coef, _, rank, _ = np.linalg.lstsq(design, tin_z, rcond=None)
            if rank != 3:
                writer.writerow((
                    idx, int(states[j,i]), "", "", int(available.sum()),
                    len(available), *("" for _ in range(len(fields)-6))))
                continue
            residual = tin_z-design @ coef
            a_tin, b_tin = float(coef[0]), float(coef[1])
            lng = abs(b_tin if azimuth == 0 else a_tin)*100
            trn = abs(a_tin if azimuth == 0 else b_tin)*100
            rms = float(np.sqrt(np.mean(residual**2)))
            extreme = float(np.max(np.abs(residual)))
            relative_angle = (
                math.degrees(math.atan(b_tin))+config.table_tilt_deg
                if config.directional else math.nan)
            sampled_panel_clearance = math.nan
            if config.clearance_mode:
                beta=math.radians(config.table_tilt_deg)
                projected=cross_m*max(0.,math.cos(beta))
                north_drop=cross_m*math.sin(beta)/2
                transverse=((np.arange(samples_per_axis)+.5)/samples_per_axis-.5)
                sample_x=((np.arange(samples_per_axis)+.5)/samples_per_axis-.5)*long_m
                sample_y=transverse*projected
                horizontal_x,horizontal_y=np.meshgrid(sample_x,sample_y)
                ground,faces=tin.elevations_at(
                    xc+horizontal_x.ravel()-tin.origin[0],
                    yc+horizontal_y.ravel()-tin.origin[1])
                center_ground,center_face=tin.elevations_at(
                    np.array([xc-tin.origin[0]]),
                    np.array([yc-tin.origin[1]]))
                if (np.all(np.isfinite(ground)) and np.all(faces>=0)
                        and np.isfinite(center_ground[0]) and center_face[0]>=0):
                    panel_heights=(center_ground[0]+config.axis_height_m-
                                   np.repeat(transverse,samples_per_axis)*2*north_drop)
                    sampled_panel_clearance=float(np.min(panel_heights-ground))
                    cross_pass = sampled_panel_clearance > config.min_panel_clearance_m
                else:
                    cross_pass = None
            elif config.directional:
                cap_n = math.degrees(math.atan(config.max_transverse_north_pct/100))
                cap_s = math.degrees(math.atan(config.max_transverse_south_pct/100))
                cross_pass = -cap_s <= relative_angle <= cap_n
            else:
                cross_pass = trn <= config.max_transverse_pct
            passes = (lng <= config.max_longitudinal_pct
                      and bool(cross_pass)
                      and (config.max_rmse_m is None or rms <= config.max_rmse_m)
                      and (config.max_abs_residual_m is None
                           or extreme <= config.max_abs_residual_m))
            tin_status = (FAVORABLE if passes else UNFAVORABLE) if cross_pass is not None else None
            agree = int(tin_status == states[j, i]) if tin_status is not None else None
            if agree is not None:
                comparisons += 1
                agreements += agree
            # Compara a superficie bilinear da E01A, nao as metricas S1-S5.
            from .resolution import RegularSurface
            # x, y e Z no mesmo referencial absoluto da E01A.
            if "cached_grid" not in locals():
                with np.load(source.e01a_grid, allow_pickle=False) as data:
                    cached_grid = RegularSurface(
                        float(data["x_origin_m"]), float(data["y_origin_m"]),
                        float(data["h_m"]), data["z_nodes_m"].copy(),
                        data["component_nodes"].copy(), data["valid_cells"].copy())
            bilinear_z, supported = cached_grid.interpolate(
                np.column_stack((xx, yy)))
            if np.all(supported):
                delta = bilinear_z-tin_z
                delta_rmse = float(np.sqrt(np.mean(delta**2)))
                delta_max = float(np.max(np.abs(delta)))
                surface_differences.extend(delta.tolist())
            else:
                delta_rmse = delta_max = float("nan")
            writer.writerow((
                idx, int(states[j,i]), tin_status if tin_status is not None else "",
                agree if agree is not None else "",
                int(available.sum()), len(available),
                lng, trn, rms, extreme,
                float(labels.arrays["s4_grade_length_abs_pct"][j,i]),
                float(labels.arrays["s4_grade_width_abs_pct"][j,i]),
                float(upstream["s4_plane_roughness_rmse_m"][j,i]),
                float(labels.arrays["s4_plane_max_abs_residual_m"][j,i]),
                delta_rmse if np.isfinite(delta_rmse) else "",
                delta_max if np.isfinite(delta_max) else "",
                relative_angle if np.isfinite(relative_angle) else "",
                float(labels.arrays["s4_table_relative_north_angle_deg"][j,i])
                if config.directional else "",
                sampled_panel_clearance if np.isfinite(sampled_panel_clearance) else "",
                float(labels.arrays["s4_panel_min_clearance_m"][j,i])
                if config.clearance_mode else "",
            ))
    errors = np.asarray(surface_differences, float)
    return {
        "requested_candidates": sample_count,
        "selected_candidates": len(choice),
        "compared_candidates": comparisons,
        "agreement_count": agreements,
        "agreement_fraction": agreements/comparisons if comparisons else None,
        "samples_per_axis": samples_per_axis,
        "rule": ("panel_ground_sampled_clearance" if config.clearance_mode
                 else ("directional_panel_relative" if config.directional
                       else "legacy_absolute")),
        "seed": seed,
        "bilinear_vs_tin_sample_rmse_m": (
            float(np.sqrt(np.mean(errors**2))) if len(errors) else None),
        "bilinear_vs_tin_sample_max_abs_m": (
            float(np.max(np.abs(errors))) if len(errors) else None),
        "limitations": (
            "TIN independently sampled at interior points; sampled maximum "
            "and sampled panel clearance do not certify geometric extremes "
            "on TIN or construction feasibility; E02 clearance refers to "
            "the bilinear E01A grid, not the original TIN"),
    }
