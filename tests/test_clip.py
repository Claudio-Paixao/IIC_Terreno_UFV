"""Casos sintéticos reproduzíveis para recorte, área, cotas e DXF."""
import numpy as np
import ezdxf
import pytest
from shapely.geometry import Polygon, MultiPolygon
from solar_terrain.mesh import TerrainMesh
from solar_terrain.clip import (
    ClipBoundary, BoundaryError, clip_mesh, import_boundary_dxf, inspect_boundary_dxf
)


def surface():
    v = np.array([[0., 0., 10.], [10., 0., 20.],
                  [10., 10., 30.], [0., 10., 20.]])
    m = TerrainMesh(v, np.array([[0, 1, 2], [0, 2, 3]]),
                    metadata={"units_internal": "m", "horizontal_crs": "EPSG:31983"},
                    source_handles=["A", "B"])
    m.compute_attributes()
    return m


def boundary(geometry):
    return ClipBoundary(geometry, {"horizontal_crs": "EPSG:31983"})


def verify(mesh, area, *, comps=1):
    assert mesh.metadata["validation"]["area_xy_total_m2"] == pytest.approx(area, abs=1e-7)
    assert mesh.metadata["validation"]["non_manifold_edges"] == 0
    assert mesh.metadata["validation"]["connected_components"] == comps
    assert len(mesh.source_handles) == mesh.n_faces
    assert np.allclose(mesh.vertices[:, 2],
                       10 + mesh.vertices[:, 0] + mesh.vertices[:, 1], atol=1e-7)


def test_rectangle_crosses_shared_edge_and_preserves_z():
    m = surface()
    result = clip_mesh(m, boundary(Polygon([(2, 2), (8, 2), (8, 8), (2, 8)])))
    verify(result, 36)
    assert m.n_faces == 2 and m.metadata["validation"]["area_xy_total_m2"] == 100
    assert set(result.source_handles) == {"A", "B"}


def test_boundary_inside_one_triangle():
    r = clip_mesh(surface(), boundary(Polygon([(7, 1), (9, 1), (9, 3), (7, 3)])))
    verify(r, 4)


def test_hole_completely_inside_triangle():
    polygon = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                      holes=[[(6, 2), (8, 2), (8, 4), (6, 4)]])
    verify(clip_mesh(surface(), boundary(polygon)), 96)


def test_concave_boundary():
    polygon = Polygon([(1, 1), (9, 1), (9, 9), (6, 9), (6, 3), (1, 3)])
    verify(clip_mesh(surface(), boundary(polygon)), polygon.area)


def test_two_disconnected_outer_polygons():
    geom = MultiPolygon([Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),
                         Polygon([(7, 7), (9, 7), (9, 9), (7, 9)])])
    verify(clip_mesh(surface(), boundary(geom)), 8, comps=2)


def test_no_overlap_rejected():
    with pytest.raises(BoundaryError, match="Nenhuma face|não intercepta"):
        clip_mesh(surface(), boundary(Polygon([(12, 12), (14, 12),
                                               (14, 14), (12, 14)])))


def test_crs_mismatch_rejected():
    with pytest.raises(BoundaryError, match="CRS"):
        clip_mesh(surface(), ClipBoundary(
            Polygon([(1, 1), (2, 1), (2, 2), (1, 2)]),
            {"horizontal_crs": "EPSG:4326"}))


def make_dxf(tmp_path, *, outer=None, hole=None, open_outer=False, units=6):
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = units
    doc.layers.add("EXT")
    doc.layers.add("EXC")
    if outer is not None:
        doc.modelspace().add_lwpolyline(
            outer, close=not open_outer, dxfattribs={"layer": "EXT"})
    if hole is not None:
        doc.modelspace().add_lwpolyline(
            hole, close=True, dxfattribs={"layer": "EXC"})
    path = tmp_path / "bounds.dxf"
    doc.saveas(path)
    return path


def test_import_boundary_dxf(tmp_path):
    path = make_dxf(tmp_path,
                    outer=[(0, 0), (10, 0), (10, 10), (0, 10)],
                    hole=[(2, 2), (3, 2), (3, 3), (2, 3)])
    bounds = import_boundary_dxf(path, exterior_layers=["EXT"],
                                 exclusion_layers=["EXC"], units="auto",
                                 crs="EPSG:31983")
    assert bounds.geometry.area == 99
    assert bounds.metadata["exclusion_polygons"] == 1
    assert inspect_boundary_dxf(path)["layers"]["EXT"]["LWPOLYLINE"] == 1
    verify(clip_mesh(surface(), bounds), 99)


def test_dxf_units_mm(tmp_path):
    path = make_dxf(tmp_path,
                    outer=[(0, 0), (10000, 0), (10000, 10000), (0, 10000)],
                    units=4)
    bounds = import_boundary_dxf(path, exterior_layers=["EXT"], units="auto")
    assert bounds.geometry.area == pytest.approx(100)


def test_open_polyline_rejected(tmp_path):
    path = make_dxf(tmp_path, outer=[(0, 0), (10, 0), (10, 10), (0, 10)],
                    open_outer=True)
    with pytest.raises(BoundaryError, match="aberta"):
        import_boundary_dxf(path, exterior_layers=["EXT"])


def test_self_intersection_rejected(tmp_path):
    path = make_dxf(tmp_path, outer=[(0, 0), (10, 10), (0, 10), (10, 0)])
    with pytest.raises(BoundaryError, match="inválida"):
        import_boundary_dxf(path, exterior_layers=["EXT"])


def test_hole_outside_rejected(tmp_path):
    path = make_dxf(tmp_path, outer=[(0, 0), (10, 0), (10, 10), (0, 10)],
                    hole=[(12, 12), (13, 12), (13, 13), (12, 13)])
    with pytest.raises(BoundaryError, match="fora"):
        import_boundary_dxf(path, exterior_layers=["EXT"],
                            exclusion_layers=["EXC"])


def test_boundary_along_mesh_edge():
    verify(clip_mesh(surface(), boundary(
        Polygon([(0, 0), (10, 0), (10, 10)]))), 50)


def test_geometry_does_not_retriangulate_across_existing_topographic_planes():
    m = surface()
    m.vertices[2, 2] = 50
    m.compute_attributes()
    r = clip_mesh(m, boundary(Polygon([(2, 2), (8, 2), (8, 8), (2, 8)])))
    assert r.metadata["validation"]["area_xy_total_m2"] == pytest.approx(36)
    for face in r.faces:
        x, y, z = r.vertices[face].mean(axis=0)
        expected = 10 + x + 3*y if y <= x else 10 + 3*x + y
        assert z == pytest.approx(expected, abs=1e-7)


def test_pipeline_is_reversible_and_ordered():
    from solar_terrain.pipeline import process_mesh
    m = surface()
    bounds = boundary(Polygon([(1, 1), (9, 1), (9, 9), (1, 9)]))
    first = process_mesh(m, boundary=bounds)
    reset = process_mesh(m)
    second = process_mesh(m, boundary=bounds)
    assert reset is m
    verify(first, 64)
    assert second.n_faces == first.n_faces
    assert np.array_equal(second.faces, first.faces)


def test_exclusion_can_cut_through_input_triangle_edge(tmp_path):
    path = make_dxf(tmp_path, outer=[(0, 0), (10, 0), (10, 10), (0, 10)],
                    hole=[(3, 3), (7, 3), (7, 7), (3, 7)])
    bounds = import_boundary_dxf(path, exterior_layers=["EXT"],
                                 exclusion_layers=["EXC"], crs="EPSG:31983")
    verify(clip_mesh(surface(), bounds), 84)


def test_polygon_holes_must_not_touch_external_boundary(tmp_path):
    path = make_dxf(tmp_path, outer=[(0, 0), (10, 0), (10, 10), (0, 10)],
                    hole=[(0, 2), (2, 2), (2, 4), (0, 4)])
    with pytest.raises(BoundaryError, match="tangente"):
        import_boundary_dxf(path, exterior_layers=["EXT"],
                            exclusion_layers=["EXC"])


def test_conform_edges_repairs_t_junction_and_keeps_handles():
    from solar_terrain.clip import _conform_edges
    verts = [np.array(p, dtype=float) for p in (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 0))]
    faces = [(0, 1, 2), (0, 4, 3), (4, 2, 3)]
    new_faces, handles = _conform_edges(verts, faces, ["A", "B", "C"], 1e-7)
    assert len(new_faces) == 4
    assert handles.count("A") == 2
    from shapely import coverage_is_valid
    assert coverage_is_valid([Polygon(np.asarray(verts)[face, :2]) for face in new_faces])


def test_overlapping_source_faces_rejected():
    m = surface()
    m.faces = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    m.source_handles = ["A", "A"]
    m.compute_attributes()
    with pytest.raises(BoundaryError, match="sobrepõem|conformes|não-manifold"):
        clip_mesh(m, boundary(Polygon([(1, 1), (8, 1), (8, 8), (1, 8)])))


def test_real_dxf_clip_on_face_interior():
    """Exercita o recorte com coordenadas UTM do DXF real restaurável."""
    from pathlib import Path
    import os
    from solar_terrain.dxf_importer import import_dxf
    root = Path(os.environ.get("TIN_DATA_DIR", "data/input"))
    path = root / "IS23009.04.01.ETP.dxf"
    if not path.is_file():
        pytest.skip("Arquivo DXF real ausente no ambiente")
    original = import_dxf(path, units="m")
    triangle = original.vertices[original.faces[0], :2]
    center = triangle.mean(axis=0)
    inner = center + 0.1 * (triangle - center)
    valid_area = Polygon(inner)
    result = clip_mesh(original, ClipBoundary(valid_area))
    assert result.metadata["validation"]["area_xy_total_m2"] == pytest.approx(
        valid_area.area, rel=1e-8, abs=1e-7)
    assert result.metadata["validation"]["non_manifold_edges"] == 0
    assert original.n_faces == 2594
