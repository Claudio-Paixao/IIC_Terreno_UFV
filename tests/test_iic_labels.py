"""E02: propriedades matematicas, motivos e independencia de cenarios."""
from __future__ import annotations

import numpy as np
import pytest

from solar_iic.features import FeatureConfig, extract_features
from solar_iic.labels import (
    LabelConfig, generate_labels, FAVORABLE, UNFAVORABLE, UNKNOWN, OUTSIDE,
    FAIL_LONG, FAIL_CROSS, FAIL_MAX, MISS_CENTER, MISS_COVERAGE,
)


def surface(nx=15, ny=15, h=1., f=None, base=(0., 0.)):
    xx, yy = np.meshgrid(np.arange(nx+1)*h, np.arange(ny+1)*h)
    z = np.zeros_like(xx) if f is None else np.asarray(f(xx, yy), dtype=float)
    return {
        "z_nodes_m": z,
        "valid_cells": np.ones((ny, nx), dtype=bool),
        "component_nodes": np.zeros((ny+1, nx+1), dtype=np.int32),
        "active_area_m2": np.full((ny, nx), h*h),
        "cell_class": np.ones((ny, nx), dtype=np.uint8),
        "h_m": np.array(h),
        "x_origin_m": np.array(base[0]),
        "y_origin_m": np.array(base[1]),
    }


def produce(grid, length=4., width=4., orientation=90):
    cfg = FeatureConfig(table_length_m=length, table_width_m=width,
                        table_azimuth_deg=orientation)
    return extract_features(grid, cfg).arrays, cfg.as_dict()


def label(grid, thresholds=None, **table):
    feats, conf = produce(grid, **table)
    thresholds = thresholds or LabelConfig(5., 5., max_abs_residual_m=.1)
    return generate_labels(feats, grid, conf, thresholds)


def test_flat_and_edge_states_are_distinct():
    g = surface()
    result = label(g)
    a = result.arrays
    assert a["status_code"][7, 7] == FAVORABLE
    assert a["s4_plane_max_abs_residual_m"][7, 7] == pytest.approx(0, abs=1e-10)
    assert a["status_code"][0, 0] == UNKNOWN
    assert a["missing_mask"][0, 0] & MISS_COVERAGE
    assert a["label_binary"][0, 0] == -1
    assert result.counts["not_evaluable"] > 0


def test_uniform_plane_slope_is_not_roughness():
    g = surface(f=lambda x, y: .1*x+.03*y+8.)
    out = label(g, LabelConfig(9., 4., max_rmse_m=.01,
                               max_abs_residual_m=.01))
    a = out.arrays
    assert a["status_code"][7, 7] == UNFAVORABLE
    assert a["failure_mask"][7, 7] == FAIL_LONG
    assert a["s4_plane_max_abs_residual_m"][7, 7] < 1e-9
    rotate = label(g, LabelConfig(4., 9., max_abs_residual_m=.01),
                   orientation=0)
    assert rotate.arrays["failure_mask"][7, 7] == FAIL_CROSS


def test_localized_bump_detected_by_maximum_residual():
    g = surface()
    g["z_nodes_m"][7, 7] = .8
    result = label(g, LabelConfig(90., 90., max_abs_residual_m=.2))
    a = result.arrays
    assert a["s4_plane_max_abs_residual_m"][7, 7] > .2
    assert a["failure_mask"][7, 7] & FAIL_MAX
    assert a["status_code"][7, 7] == UNFAVORABLE


def test_partial_and_exterior_not_negative_training_classes():
    g = surface()
    g["valid_cells"][7, 7] = False
    g["cell_class"][7, 7] = 2
    g["active_area_m2"][7, 7] = .3
    g["valid_cells"][0, 0] = False
    g["cell_class"][0, 0] = 0
    g["active_area_m2"][0, 0] = 0.
    result = label(g)
    assert result.arrays["status_code"][7, 7] == UNKNOWN
    assert result.arrays["missing_mask"][7, 7] & MISS_CENTER
    assert result.arrays["status_code"][0, 0] == OUTSIDE
    assert result.arrays["label_binary"][0, 0] == -1
    assert result.counts["outside"] == 1


def test_relabel_without_mutating_upstream_features():
    g = surface(f=lambda x, y: .08*x)
    features, conf = produce(g)
    before = features["s4_grade_length_mpm"].copy()
    strict = generate_labels(features, g, conf, LabelConfig(5., 10., max_rmse_m=.1))
    loose = generate_labels(features, g, conf, LabelConfig(10., 10., max_rmse_m=.1))
    assert strict.arrays["status_code"][7, 7] == UNFAVORABLE
    assert loose.arrays["status_code"][7, 7] == FAVORABLE
    np.testing.assert_array_equal(before, features["s4_grade_length_mpm"])


def test_translation_invariance_and_reproducibility():
    g1 = surface(f=lambda x, y: .03*x+.005*y)
    g2 = surface(f=lambda x, y: .03*x+.005*y, base=(700000, 7800000))
    first = label(g1)
    second = label(g2)
    np.testing.assert_array_equal(first.arrays["status_code"],
                                  second.arrays["status_code"])
    np.testing.assert_allclose(first.arrays["s4_plane_max_abs_residual_m"],
                               second.arrays["s4_plane_max_abs_residual_m"],
                               atol=1e-12, equal_nan=True)
    again = label(g1)
    np.testing.assert_array_equal(first.arrays["failure_mask"],
                                  again.arrays["failure_mask"])


def test_configuration_rejects_unjustified_default_and_invalid_params():
    with pytest.raises(ValueError):
        LabelConfig(5., 5.)
    with pytest.raises(ValueError):
        LabelConfig(-1., 5., max_rmse_m=.01)
    with pytest.raises(ValueError):
        LabelConfig(5., 5., max_rmse_m=-.01)
    with pytest.raises(ValueError):
        LabelConfig(5., 5., max_abs_residual_m=.1, coverage_epsilon=.01)


def test_mismatched_grid_and_e01b_maps_refused():
    g = surface()
    f, cfg = produce(g)
    g["valid_cells"][6, 6] = False
    g["cell_class"][6, 6] = 2
    g["active_area_m2"][6, 6] = .4
    with pytest.raises(ValueError, match="Classes"):
        generate_labels(f, g, cfg, LabelConfig(5., 5., max_rmse_m=.1))


def test_exact_vertex_extrema_are_at_least_dense_surface_samples():
    # Em uma celula bilinear x*y, o residual e bilinear. Os extremos
    # dentro das subintersecoes retangulares ocorrem nos vertices.
    grid = surface(f=lambda x, y: .05*x*y)
    features, cfg = produce(grid)
    result = generate_labels(features, grid, cfg,
                             LabelConfig(100., 100., max_abs_residual_m=100.))
    j = i = 7
    highest = result.arrays["s4_plane_max_abs_residual_m"][j, i]
    assert highest > 0
    a, b = features["s4_plane_gx_mpm"][j, i], features["s4_plane_gy_mpm"][j, i]
    d = result.arrays["s4_plane_intercept_m"][j, i]
    xy = np.linspace(5.5, 9.5, 101)
    xx, yy = np.meshgrid(xy, xy)
    # A superficie e bilinear globalmente neste exemplo.
    predicted = a*(xx-7.5)+b*(yy-7.5)+d
    sampled = np.max(np.abs(.05*xx*yy-predicted))
    assert highest >= sampled-1e-10
