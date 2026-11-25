"""E02: declividades direcionais, inclinacao da mesa e maximos locais."""
from __future__ import annotations

import math
import numpy as np
import pytest

from solar_iic.features import FeatureConfig, extract_features
from solar_iic.labels import (
    FAIL_CROSS, FAIL_CROSS_NORTH, FAIL_CROSS_SOUTH, FAIL_CLEARANCE,
    LabelConfig, generate_labels, FAVORABLE, UNFAVORABLE)


def grid_slope(gradient_x=0., gradient_y=0., f=None):
    h = 1.
    x, y = np.meshgrid(np.arange(20, dtype=float),
                       np.arange(20, dtype=float))
    z = (gradient_x*x+gradient_y*y) if f is None else f(x,y)
    shape = (19, 19)
    return {
        "z_nodes_m": np.asarray(z, float),
        "valid_cells": np.ones(shape, bool),
        "component_nodes": np.zeros((20, 20), np.int32),
        "active_area_m2": np.ones(shape, float),
        "cell_class": np.ones(shape, np.uint8),
        "h_m": np.array(h),
        "x_origin_m": np.array(720000.),
        "y_origin_m": np.array(7800000.),
    }


def run(grid, config, orientation=90):
    cfg = FeatureConfig(table_length_m=4., table_width_m=4.,
                        table_azimuth_deg=orientation)
    feat = extract_features(grid, cfg).arrays
    result = generate_labels(feat, grid, cfg.as_dict(), config)
    return result, feat


def directional(tilt, north=30., south=30.):
    return LabelConfig(
        max_longitudinal_pct=10.,
        max_transverse_pct=None,
        max_rmse_m=1.,
        max_abs_residual_m=1.,
        max_transverse_north_pct=north,
        max_transverse_south_pct=south,
        table_tilt_deg=tilt,
        north_is_positive_y=True)


def test_table_15deg_matches_ground_rising_15deg_south_not_north():
    # +Y aponta ao norte; queda da mesa voltada a norte => gradiente -tan(15).
    tilt = math.tan(math.radians(15))
    south_rising, _ = run(grid_slope(gradient_y=-tilt), directional(15))
    north_rising, _ = run(grid_slope(gradient_y=tilt), directional(15))
    assert south_rising.arrays["status_code"][9, 9] == FAVORABLE
    assert north_rising.arrays["status_code"][9, 9] == UNFAVORABLE
    assert north_rising.arrays["failure_mask"][9,9] & FAIL_CROSS_NORTH
    assert south_rising.arrays["s4_table_relative_north_angle_deg"][9,9] == pytest.approx(0,abs=1e-9)
    assert north_rising.arrays["s4_table_relative_north_angle_deg"][9,9] == pytest.approx(30,abs=1e-9)
    assert north_rising.arrays["s4_grade_north_signed_pct"][9,9] == pytest.approx(100*tilt)
    assert north_rising.arrays["s4_local_max_north_rise_pct"][9,9] == pytest.approx(100*tilt)
    assert north_rising.arrays["s4_local_max_south_rise_pct"][9,9] == pytest.approx(0)
    assert south_rising.arrays["s4_local_max_north_rise_pct"][9,9] == pytest.approx(0)
    assert south_rising.arrays["s4_local_max_south_rise_pct"][9,9] == pytest.approx(100*tilt)


def test_flat_ground_difference_is_table_tilt_and_limit_is_angular():
    ground = grid_slope()
    good,_ = run(ground, directional(15, north=30, south=30))
    strict,_ = run(ground, directional(15, north=10, south=30))
    assert good.arrays["status_code"][9,9] == FAVORABLE
    assert strict.arrays["status_code"][9,9] == UNFAVORABLE
    assert strict.arrays["s4_table_relative_north_angle_deg"][9,9] == pytest.approx(15)
    # '10%' vale atan(0.1)~5.71 deg; menor que a inclinacao da mesa.


@pytest.mark.parametrize("gamma", [-.16, -.10, 0., .10, .16])
def test_tilt_zero_directional_matches_symmetric_legacy(gamma):
    ground = grid_slope(gradient_y=gamma)
    old, _ = run(ground, LabelConfig(10., 10., max_rmse_m=1.))
    new, _ = run(ground, directional(0, north=10., south=10.))
    np.testing.assert_array_equal(old.arrays["status_code"], new.arrays["status_code"])
    old_cross = (old.arrays["failure_mask"] & FAIL_CROSS) != 0
    new_cross = (new.arrays["failure_mask"] & (FAIL_CROSS_NORTH | FAIL_CROSS_SOUTH)) != 0
    np.testing.assert_array_equal(old_cross, new_cross)


def test_local_max_slopes_are_info_only_and_footprint_bounded():
    ground = grid_slope(f=lambda x,y: .02*x*y)
    permissive = LabelConfig(100., 100., max_rmse_m=100.)
    result, feat = run(ground, permissive)
    j = i = 9
    a = result.arrays
    assert a["status_code"][j,i] == FAVORABLE
    assert a["s4_local_max_longitudinal_pct"][j,i] > a["s4_grade_length_abs_pct"][j,i]
    assert a["s4_local_max_transverse_pct"][j,i] > a["s4_grade_width_abs_pct"][j,i]
    # Maxima exata: para centro x=y=9.5 com janela de 4, y_max=x_max=11.5.
    assert a["s4_local_max_longitudinal_pct"][j,i] == pytest.approx(23., abs=1e-8)
    assert a["s4_local_max_transverse_pct"][j,i] == pytest.approx(23., abs=1e-8)
    assert a["s4_local_max_north_rise_pct"][j,i] == pytest.approx(23., abs=1e-8)
    assert a["s4_local_max_south_rise_pct"][j,i] == pytest.approx(0, abs=1e-8)
    assert "s4_local_max_longitudinal_pct" not in feat  # so e criada na E02
    # Nenhuma condicao de aceite depende dos maximos informativos:
    assert np.all(a["failure_mask"][a["status_code"] >= 0] == 0)


def test_directional_north_requires_azimuth_90_and_confirmation():
    with pytest.raises(ValueError,match="Confirme"):
        LabelConfig(10., None, max_rmse_m=1.,
                    max_transverse_north_pct=10.,
                    max_transverse_south_pct=10.,
                    table_tilt_deg=15.)
    with pytest.raises(ValueError,match="dois limites"):
        LabelConfig(10., None, max_rmse_m=1.,
                    max_transverse_north_pct=10.,
                    table_tilt_deg=15.)
    with pytest.raises(ValueError,match="orientacao"):
        run(grid_slope(), directional(15), orientation=0)


def test_new_limits_restrict_only_transverse_mismatch():
    # Gira a inclinacao longitudinal mantendo a transversal fixa.
    g = grid_slope(gradient_x=.12, gradient_y=-math.tan(math.radians(15)))
    result,_ = run(g, directional(15))
    assert result.arrays["status_code"][9,9] == UNFAVORABLE
    assert result.arrays["failure_mask"][9,9] == 1
    assert result.arrays["s4_local_max_longitudinal_pct"][9,9] == pytest.approx(12,abs=1e-10)


def clearance(axis_m, tilt_deg=15, north=0., south=0., min_clearance=0.):
    return LabelConfig(
        max_longitudinal_pct=100.,max_transverse_pct=None,
        max_rmse_m=100.,max_abs_residual_m=100.,
        max_transverse_north_pct=north,max_transverse_south_pct=south,
        table_tilt_deg=tilt_deg,north_is_positive_y=True,
        axis_height_m=axis_m,min_panel_clearance_m=min_clearance)


def test_flat_ground_panel_15_degrees_clears_only_above_half_width_sine():
    ground = grid_slope()
    failed, _ = run(ground, clearance(.5))
    accepted, _ = run(ground, clearance(.7))
    j=i=9
    expected_drop=2*math.sin(math.radians(15))  # W=4m
    assert accepted.arrays["s4_panel_min_clearance_m"][j,i] == pytest.approx(
        .7-expected_drop, abs=1e-11)
    assert failed.arrays["s4_panel_min_clearance_m"][j,i] == pytest.approx(
        .5-expected_drop, abs=1e-11)
    assert failed.arrays["status_code"][j,i] == UNFAVORABLE
    assert failed.arrays["failure_mask"][j,i] & FAIL_CLEARANCE
    assert accepted.arrays["status_code"][j,i] == FAVORABLE
    assert not (accepted.arrays["failure_mask"][j,i] & FAIL_CLEARANCE)
    # Limite angular informativo = 0%, nao pode causar rejeicao.
    assert accepted.counts["angle_diagnostic_north_excess"] > 0
    assert accepted.counts["violations_panel_relative_north"] == 0


def test_physical_panel_width_5_m_vertical_90deg_axis_above_half_width():
    ground=grid_slope()
    cfg=FeatureConfig(table_length_m=4.,table_width_m=5.,table_azimuth_deg=90)
    feats=extract_features(ground,cfg).arrays
    def evaluate(h):
        return generate_labels(feats,ground,cfg.as_dict(),clearance(h,tilt_deg=90))
    low=evaluate(2.49)
    touching=evaluate(2.5)
    high=evaluate(2.51)
    j=i=9
    assert high.arrays["s4_panel_min_clearance_m"][j,i] == pytest.approx(.01,abs=1e-10)
    assert low.arrays["status_code"][j,i] == UNFAVORABLE
    assert touching.arrays["status_code"][j,i] == UNFAVORABLE
    assert high.arrays["status_code"][j,i] == FAVORABLE


def test_asymmetric_slope_effect_depends_on_axis_height():
    t=math.tan(math.radians(15))
    north=grid_slope(gradient_y=t)
    south=grid_slope(gradient_y=-t)
    short_north,_=run(north, clearance(.8))
    short_south,_=run(south, clearance(.8))
    tall_north,_=run(north, clearance(2.))
    j=i=9
    assert short_north.arrays["status_code"][j,i]==UNFAVORABLE
    assert short_south.arrays["status_code"][j,i]==FAVORABLE
    assert tall_north.arrays["status_code"][j,i]==FAVORABLE
    assert tall_north.arrays["s4_panel_min_clearance_m"][j,i] > 0
    assert short_south.arrays["s4_panel_min_clearance_m"][j,i] == pytest.approx(.8, abs=1e-10)


def test_bilinear_local_obstruction_above_module_detected_without_grade_limit():
    ground=grid_slope()
    ground["z_nodes_m"][11,9]=1.5
    low,_=run(ground, clearance(.8, tilt_deg=0))
    high,_=run(ground, clearance(2., tilt_deg=0))
    j=i=9
    assert low.arrays["status_code"][j,i] == UNFAVORABLE
    assert low.arrays["failure_mask"][j,i] & FAIL_CLEARANCE
    assert high.arrays["status_code"][j,i] == FAVORABLE


def test_e02_narrower_than_h_is_evaluable_with_quadrature():
    h=5.317700315176252
    x,y=np.meshgrid(np.arange(22)*h,np.arange(22)*h)
    grid={
        "z_nodes_m": 700.+.01*x-.01*y,
        "valid_cells":np.ones((21,21),bool),
        "component_nodes":np.zeros((22,22),np.int32),
        "active_area_m2":np.full((21,21),h*h),
        "cell_class":np.ones((21,21),np.uint8),
        "h_m":np.array(h),
        "x_origin_m":np.array(0.),
        "y_origin_m":np.array(0.),
    }
    cfg=FeatureConfig(table_length_m=19.,table_width_m=5.,table_azimuth_deg=90)
    attributes=extract_features(grid,cfg).arrays
    result=generate_labels(attributes,grid,cfg.as_dict(),clearance(1.,tilt_deg=0))
    j=i=10
    assert result.arrays["status_code"][j,i] == FAVORABLE
    assert result.arrays["s4_panel_min_clearance_m"][j,i] > 0
    assert attributes["s4_plane_rank"][j,i] == 3


def test_no_axis_height_keeps_historical_angular_classification():
    flat=grid_slope()
    classic,_=run(flat,directional(15,north=10,south=30))
    tall,_=run(flat,clearance(2.,tilt_deg=15,north=10,south=30))
    j=i=9
    assert classic.arrays["status_code"][j,i] == UNFAVORABLE
    assert tall.arrays["status_code"][j,i] == FAVORABLE
    assert tall.arrays["s4_angle_diagnostic_mask"][j,i] == FAIL_CROSS_NORTH
    assert tall.arrays["failure_mask"][j,i] == 0
