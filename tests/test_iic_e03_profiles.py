from dataclasses import asdict

import pytest

from solar_iic.e03_profiles import (
    build_profile, normalize_profiles, profile_values, FIELD_SETS,
)
from solar_iic.resolution import ResolutionConfig
from solar_iic.features import FeatureConfig
from solar_iic.labels import LabelConfig


def valid_profiles():
    a = asdict(ResolutionConfig(.5, 5, .1, .2, .3))
    b = FeatureConfig(16, 4).as_dict()
    c = LabelConfig(7.0, 5.0, max_rmse_m=.1).as_dict()
    return {"e01a": {"mode": "fixed", "fixed_h_m": 1., "config": a},
            "e01b": {"feature_config": b}, "e02": {"label_config": c}}


def test_forms_roundtrip_exact_real_dataclasses():
    profiles = valid_profiles()
    for stage in profiles:
        rebuilt = build_profile(stage, profile_values(profiles, stage))
        assert rebuilt == profiles[stage]
    assert normalize_profiles(profiles) == profiles


def test_optional_e02_directional_clearance_profile():
    content = LabelConfig(7., None, max_rmse_m=.1,
                          max_transverse_north_pct=8.,
                          max_transverse_south_pct=9.,
                          table_tilt_deg=3., north_is_positive_y=True,
                          axis_height_m=1.5, min_panel_clearance_m=.2).as_dict()
    assert build_profile("e02", content)["label_config"] == content


def test_e01b_meters_mode_and_units():
    config = FeatureConfig(16, 4, medium_window_cells=None,
                           medium_window_m=10.0).as_dict()
    assert build_profile("e01b", config)["feature_config"] == config


@pytest.mark.parametrize("stage,override", [
    ("e01a", {"mode": "fixed", "fixed_h_m": None}),
    ("e01a", {"mode": "auto", "fixed_h_m": 1.}),
    ("e01a", {"max_rmse_m": ""}),
    ("e01b", {"table_length_m": ""}),
    ("e01b", {"medium_window_cells": 5, "medium_window_m": 10.}),
    ("e02", {"max_rmse_m": None, "max_abs_residual_m": None}),
    ("e02", {"north_is_positive_y": "False"}),
])
def test_invalid_params_block_processing(stage, override):
    v = profile_values(valid_profiles(), stage)
    v.update(override)
    with pytest.raises(ValueError):
        build_profile(stage, v)


def test_incomplete_profile_must_not_execute():
    with pytest.raises(ValueError, match="tres perfis"):
        normalize_profiles({})
