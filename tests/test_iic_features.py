"""Testes sintéticos E01B: planos, bordas, rugosidade, direção e integridade."""
import numpy as np
import pytest

from solar_iic.features import FeatureConfig, extract_features


def surface(nx=11,ny=11,h=1.,f=lambda x,y:0.,base_xy=(0.,0.)):
    x=np.arange(nx+1)*h
    y=np.arange(ny+1)*h
    xx,yy=np.meshgrid(x,y)
    z=np.asarray(f(xx,yy),dtype=float)
    if z.shape == ():
        z=np.full(xx.shape,float(z))
    return {
        "z_nodes_m":z, "valid_cells":np.ones((ny,nx),dtype=bool),
        "component_nodes":np.zeros((ny+1,nx+1),dtype=np.int32),
        "active_area_m2":np.full((ny,nx),h*h),
        "cell_class":np.ones((ny,nx),dtype=np.uint8),
        "h_m":np.array(h), "x_origin_m":np.array(base_xy[0]),
        "y_origin_m":np.array(base_xy[1]),
    }


def config(**kwargs):
    return FeatureConfig(table_length_m=4.,table_width_m=4.,**kwargs)


def test_plane_all_scales_and_geographic_direction():
    a,b,c=.2,-.1,12.
    g=surface(nx=25,ny=25,f=lambda x,y:a*x+b*y+c,base_xy=(500000.,7500000.))
    out=extract_features(g,config()).arrays
    j,i=12,12
    assert out["s1_z_center_m"][j,i] == pytest.approx(a*12.5+b*12.5+c)
    assert out["s1_gx_mpm"][j,i] == pytest.approx(a)
    assert out["s1_gy_mpm"][j,i] == pytest.approx(b)
    assert out["s1_slope_pct"][j,i] == pytest.approx(100*np.hypot(a,b))
    assert out["s1_aspect_sin"][j,i] == pytest.approx(-a/np.hypot(a,b))
    assert out["s1_aspect_cos"][j,i] == pytest.approx(-b/np.hypot(a,b))
    assert out["s4_plane_gx_mpm"][j,i] == pytest.approx(a)
    assert out["s4_plane_gy_mpm"][j,i] == pytest.approx(b)
    assert out["s4_plane_roughness_rmse_m"][j,i] < 1e-10
    assert out["s5_plane_roughness_rmse_m"][j,i] < 1e-10
    assert out["s4_valid_fraction"][j,i] == pytest.approx(1)
    assert out["s5_valid_fraction"][j,i] == pytest.approx(1)


def test_flat_undefined_aspect_and_zero_roughness():
    out=extract_features(surface(f=lambda x,y:x*0+12.),config()).arrays
    assert np.isnan(out["s1_aspect_sin"][5,5])
    assert np.isnan(out["s1_aspect_cos"][5,5])
    assert not out["s1_aspect_defined"][5,5]
    assert out["s4_plane_roughness_rmse_m"][5,5] == pytest.approx(0,abs=1e-12)
    assert out["s5_plane_roughness_rmse_m"][5,5] == pytest.approx(0,abs=1e-12)


def test_near_edge_uses_existing_neighbours_without_fake_values():
    out=extract_features(surface(),config()).arrays
    assert out["s2_neighbors_valid_n"][0,0] == 3
    assert out["s2_neighbors_valid_fraction"][0,0] == pytest.approx(3/8)
    assert out["s3_valid_fraction"][0,0] == pytest.approx(9/25)
    assert out["s3_support_n"][0,0] == 9
    assert np.isfinite(out["s2_neighbor_slope_mean_pct"][0,0])


def test_partial_tin_cell_retained_without_bilinear_attributes():
    g=surface()
    g["valid_cells"][0,0]=False
    g["cell_class"][0,0]=2
    g["active_area_m2"][0,0]=.4
    o=extract_features(g,config()).arrays
    assert o["cell_coverage"][0,0] == pytest.approx(.4)
    assert np.isnan(o["s1_z_center_m"][0,0])
    assert np.isnan(o["s4_plane_roughness_rmse_m"][0,0])
    assert o["s2_neighbors_valid_n"][0,1] < 8
    assert o["s4_valid_fraction"][1,1] < 1


def test_waves_have_nonzero_plane_residual_not_just_border_samples():
    g=surface(nx=21,ny=21,h=.5,f=lambda x,y:.2*x+.1*y+.15*np.sin(2*x)*np.cos(1.3*y))
    o=extract_features(g,config()).arrays
    assert o["s4_plane_roughness_rmse_m"][10,10] > .015
    assert o["s5_plane_roughness_rmse_m"][10,10] > .015


def test_axial_rotation_preserves_rugosity_and_switches_longitudinal_slope():
    g=surface(f=lambda x,y:.15*x+.25*y)
    a=extract_features(g,FeatureConfig(table_length_m=4.,table_width_m=3.,
                                       table_azimuth_deg=90)).arrays
    b=extract_features(g,FeatureConfig(table_length_m=4.,table_width_m=3.,
                                       table_azimuth_deg=0)).arrays
    assert a["s4_grade_length_mpm"][5,5] == pytest.approx(.15)
    assert b["s4_grade_length_mpm"][5,5] == pytest.approx(.25)
    assert a["s4_plane_roughness_rmse_m"][5,5] < 1e-10
    assert b["s4_plane_roughness_rmse_m"][5,5] < 1e-10


def test_distant_contiguity_reflects_gap():
    g=surface(nx=13,ny=13)
    g["valid_cells"][:,7]=False
    g["cell_class"][:,7]=0
    g["active_area_m2"][:,7]=0
    out=extract_features(g,config()).arrays
    assert out["s5_contiguous_fraction"][6,6] < 1
    assert out["s5_valid_fraction"][6,6] < 1
    assert out["s5_contiguous_fraction"][6,1] == pytest.approx(1)


def test_invalid_config_and_invalid_grid():
    with pytest.raises(ValueError):
        FeatureConfig(table_length_m=4,table_width_m=3,medium_window_cells=3,medium_window_m=2.)
    with pytest.raises(ValueError):
        FeatureConfig(table_length_m=4,table_width_m=3,table_azimuth_deg=45)
    bad=surface()
    bad["valid_cells"][0,0]=True
    bad["cell_class"][0,0]=2
    with pytest.raises(ValueError):
        extract_features(bad,config())


def test_full_maps_deterministic_and_support_independent_of_absolute_xy():
    g1=surface(nx=7,ny=7,f=lambda x,y:x*y*.03)
    g2=surface(nx=7,ny=7,f=lambda x,y:x*y*.03,base_xy=(600000,7500000))
    a=extract_features(g1,config()).arrays
    b=extract_features(g2,config()).arrays
    for name in ("s1_gx_mpm","s2_neighbor_dz_rms_m",
                 "s4_plane_roughness_rmse_m","s5_valid_fraction"):
        np.testing.assert_allclose(a[name],b[name],atol=1e-12,equal_nan=True)


def test_s4_plane_rank_when_table_narrower_than_grid_step_palmeiras():
    # Regressao Palmeiras: W=5 m, h=5.3177 m, amostras centroidais
    # colineares davam posto inferior a 3 e todas as celulas ficavam -1.
    h=5.317700315176252
    g=surface(nx=24, ny=20, h=h, f=lambda x,y:640.+.027*x-.014*y)
    out=extract_features(g,FeatureConfig(
        table_length_m=19.,table_width_m=5.,
        table_azimuth_deg=90)).arrays
    j,i=10,10
    assert out["s4_valid_fraction"][j,i] == pytest.approx(1.)
    assert out["s4_plane_rank"][j,i] == 3
    assert out["s4_has_support"][j,i] == 1.
    assert out["s4_support_n"][j,i] >= 4
    assert out["s4_plane_gx_mpm"][j,i] == pytest.approx(.027,abs=1e-11)
    assert out["s4_plane_gy_mpm"][j,i] == pytest.approx(-.014,abs=1e-11)
    assert out["s4_plane_roughness_rmse_m"][j,i] == pytest.approx(0.,abs=1e-9)


def test_s4_gaussian_quadrature_single_cell_exact_bilinear_moments():
    # Mesmo com mesa inteira dentro de UMA celula, a quadratura 2x2
    # estima 3 coeficientes, sem ampliar a pegada espacial.
    g=surface(nx=7,ny=7,h=10.,
              f=lambda x,y:100.+.05*x-.03*y+.0003*x*y)
    out=extract_features(g, FeatureConfig(
        table_length_m=4.,table_width_m=3.,
        table_azimuth_deg=90)).arrays
    j,i=3,3
    assert out["s4_valid_fraction"][j,i] == pytest.approx(1.)
    assert out["s4_plane_rank"][j,i] == 3
    assert out["s4_has_support"][j,i] == 1.
    xc=yc=(3+.5)*10.
    assert out["s4_plane_gx_mpm"][j,i] == pytest.approx(.05+.0003*yc,abs=1e-10)
    assert out["s4_plane_gy_mpm"][j,i] == pytest.approx(-.03+.0003*xc,abs=1e-10)
    # Residuo apos WLS e 0.0003*(x-xc)*(y-yc).
    # RMS exato sobre retangulo de LxW: |d|*L*W/12.
    assert out["s4_plane_roughness_rmse_m"][j,i] == pytest.approx(
        .0003*4*3/12,rel=1e-8)

