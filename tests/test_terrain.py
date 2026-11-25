import numpy as np
import pytest
import ezdxf

from solar_terrain import TerrainMesh, import_dxf, inspect_dxf, DXFImportError
from solar_terrain.plotting import plot_terrain


def test_plane_metrics_and_aspect():
    # z = x: declividade de 100%, máxima descida para oeste (azimute 270°).
    m = TerrainMesh(np.array([[0,0,0],[1,0,1],[0,1,0]],float), np.array([[0,1,2]]))
    m.compute_attributes()
    a = m.attributes
    assert a["area_xy_m2"][0] == pytest.approx(0.5)
    assert a["area_3d_m2"][0] == pytest.approx(0.5 * np.sqrt(2))
    assert a["slope_percent"][0] == pytest.approx(100)
    assert a["slope_deg"][0] == pytest.approx(45)
    assert a["aspect_deg"][0] == pytest.approx(270)


def test_flat_aspect_is_undefined():
    m = TerrainMesh(np.array([[0,0,1],[1,0,1],[0,1,1]],float), [[0,1,2]])
    m.compute_attributes()
    assert np.isnan(m.attributes["aspect_deg"][0])


def test_components_and_neighbors():
    coords = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0], [10,10,0],[11,10,0],[10,11,0]],float)
    mesh = TerrainMesh(coords, [[0,1,2],[1,3,2],[4,5,6]])
    mesh.compute_attributes()
    assert mesh.metadata["validation"]["connected_components"] == 2
    assert mesh.metadata["validation"]["boundary_edges"] == 7
    assert mesh.metadata["validation"]["non_manifold_edges"] == 0
    assert mesh.attributes["neighbors"][0].max() == 1


def test_dxf_triangle_quad_units_and_roundtrip(tmp_path):
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 1  # Polegadas declaradas, apesar de dados em metros.
    msp = doc.modelspace()
    msp.add_3dface([(0,0,5), (1,0,5), (0,1,6)], dxfattribs={"layer":"TIN"})
    msp.add_3dface([(2,0,0), (3,0,0), (3,1,0), (2,1,0)], dxfattribs={"layer":"TIN"})
    msp.add_3dface([(0,0,0), (0,0,0), (0,0,0)], dxfattribs={"layer":"OUTROS"})
    p = tmp_path / "synthetic.dxf"
    doc.saveas(p)
    diag = inspect_dxf(p)
    assert diag["face_layers"] == {"TIN":2, "OUTROS":1}
    mesh = import_dxf(p, units="m", layer="TIN")
    assert mesh.n_faces == 3
    assert mesh.n_vertices == 7
    assert mesh.metadata["warning"] is not None
    assert mesh.metadata["interpreted_source_units"] == "m"
    out = tmp_path / "export"
    mesh.save(out)
    loaded = TerrainMesh.load(out)
    np.testing.assert_allclose(loaded.vertices, mesh.vertices)
    np.testing.assert_array_equal(loaded.faces, mesh.faces)
    np.testing.assert_allclose(loaded.attributes["slope_percent"], mesh.attributes["slope_percent"])
    assert loaded.metadata["validation"]["connected_components"] == 2


def test_unsupported_contours_only(tmp_path):
    doc = ezdxf.new()
    doc.modelspace().add_lwpolyline([(0,0),(1,0),(2,0)])
    p = tmp_path / "contours.dxf"
    doc.saveas(p)
    with pytest.raises(DXFImportError, match="3DFACE"):
        import_dxf(p)


def test_invalid_units_and_tolerance(tmp_path):
    p = tmp_path / "anything.dxf"
    ezdxf.new().saveas(p)
    with pytest.raises(DXFImportError):
        import_dxf(p, vertex_tolerance_m=0)


def test_render_2d_and_3d(tmp_path):
    from matplotlib.figure import Figure
    mesh = TerrainMesh(np.array([[0,0,10],[1,0,10],[0,1,11]],float), [[0,1,2]])
    mesh.compute_attributes()
    for three_d in [True, False]:
        fig = Figure(figsize=(5,4), dpi=80)
        plot_terrain(mesh, fig, three_d=three_d, show_edges=True)
        name = tmp_path / ("3d.png" if three_d else "2d.png")
        fig.savefig(name)
        assert name.stat().st_size > 5000
