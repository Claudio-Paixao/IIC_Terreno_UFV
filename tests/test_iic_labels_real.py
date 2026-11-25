"""Execucao matematica E02 sobre topografias DAE reais quando o Git LFS esta presente.

O estudo abaixo usa um cenario de QA em unidades relativas ao passo da grade.
NAO aprova os levantamentos para experimento cientifico nem define limites de
engenharia; a base cientifica exige E01A/E01B validadas e parametros justificados.
"""
from pathlib import Path

import numpy as np
import pytest

from solar_terrain.dae_importer import import_dae
from solar_terrain.pipeline import process_mesh
from solar_iic.resolution import TinReference, reconstruct
from solar_iic.spatial import calculate_domain_coverage
from solar_iic.workflow import budget_resolution
from solar_iic.features import FeatureConfig, extract_features
from solar_iic.labels import LabelConfig, generate_labels


@pytest.mark.parametrize("source_name", ["Areal.dae", "Serro.dae", "Palmeiras.dae"])
def test_real_topography_e02_numeric_smoke(source_name):
    path = Path("data/input")/source_name
    if not path.is_file():
        pytest.skip("Fonte topografica real nao localizada")
    if path.read_bytes()[:40].startswith(b"version https://git-lfs.github.com/"):
        pytest.skip("Apenas ponteiro Git LFS disponivel; teste real nao executado")
    imported = import_dae(path)
    xyz_before = imported.vertices.copy()
    mesh = process_mesh(imported, repair="auto",
                        refine_elongated_faces=True)
    np.testing.assert_array_equal(imported.vertices, xyz_before)
    reference = TinReference(mesh)
    max_cells = 1500
    h = budget_resolution(reference.extent, max_cells)
    grid = reconstruct(reference, h, max_cells)
    spatial = calculate_domain_coverage(mesh, grid)
    source = {
        "z_nodes_m": grid.z_nodes_m,
        "valid_cells": grid.valid_cells,
        "component_nodes": grid.component_nodes,
        "active_area_m2": spatial.active_area_m2,
        "cell_class": spatial.cell_class,
        "h_m": np.array(h),
        "x_origin_m": np.array(grid.x_origin_m),
        "y_origin_m": np.array(grid.y_origin_m),
    }
    config = FeatureConfig(table_length_m=3*h, table_width_m=2*h,
                           table_azimuth_deg=90)
    attributes = extract_features(source, config).arrays
    # Limites numericos permissivos APENAS para exercer o rotulador:
    # nao constituem valores de projeto.
    labels = generate_labels(attributes, source, config.as_dict(),
                             LabelConfig(1000., 1000., max_abs_residual_m=1000.))
    n_valid = int(np.count_nonzero(grid.valid_cells))
    n_evaluable = (labels.counts["favorable"] +
                   labels.counts["unfavorable"])
    assert n_valid > 0
    assert n_evaluable > 0
    assert n_evaluable <= n_valid
    assert labels.counts["outside"] == int(np.count_nonzero(spatial.cell_class == 0))
    assert np.all(np.isfinite(
        labels.arrays["s4_plane_max_abs_residual_m"][
            labels.arrays["status_code"] >= 0]))
    directional = generate_labels(
        attributes, source, config.as_dict(),
        LabelConfig(1000., None, max_abs_residual_m=1000.,
                    max_transverse_north_pct=1000.,
                    max_transverse_south_pct=1000.,
                    table_tilt_deg=15., north_is_positive_y=True))
    assert (directional.counts["favorable"] + directional.counts["unfavorable"]
            == n_evaluable)
    assert np.all(np.isfinite(
        directional.arrays["s4_local_max_longitudinal_pct"][
            directional.arrays["status_code"] >= 0]))
    assert np.all(np.isfinite(
        directional.arrays["s4_local_max_transverse_pct"][
            directional.arrays["status_code"] >= 0]))
    assert np.all(np.isfinite(
        directional.arrays["s4_table_relative_north_angle_deg"][
            directional.arrays["status_code"] >= 0]))
    if source_name == "Palmeiras.dae":
        # Regressao fisica sobre fonte real disponivel via Git LFS.
        # Parametros sao de QA, NAO limites para implantacao.
        physical = generate_labels(
            attributes, source, config.as_dict(),
            LabelConfig(
                max_longitudinal_pct=1000., max_transverse_pct=None,
                max_abs_residual_m=1000.,
                table_tilt_deg=15., axis_height_m=2.,
                north_is_positive_y=True))
        evaluated = physical.arrays["status_code"] >= 0
        assert int(np.count_nonzero(evaluated)) > 0
        assert np.all(np.isfinite(
            physical.arrays["s4_panel_min_clearance_m"][evaluated]))
        assert physical.counts["violations_panel_relative_north"] == 0
        assert (physical.counts["favorable"]+physical.counts["unfavorable"]
                == n_evaluable)
    print(f"REAL QA {source_name}: h={h:.4f} m, grade valida={n_valid}, "
          f"mesas avaliaveis={n_evaluable}, "
          f"nao avaliaveis={labels.counts['not_evaluable']}")
