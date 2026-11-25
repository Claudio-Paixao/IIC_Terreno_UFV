"""Regressão da auditoria não destrutiva de triângulos alongados."""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_terrain.mesh_quality import (
    flag_long_edges, filter_long_edges, long_edge_summary, max_edge_xy_m,
)


def fixture_mesh():
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [10, 0, 0], [10, 1, 0],
    ], dtype=float)
    # Uma face de 1 m e outra com aresta maior que 9 m.
    mesh = TerrainMesh(vertices, [[0, 1, 2], [1, 3, 4]], source_handles=["A", "B"],
                       metadata={"source_name": "synthetic.dxf", "units_internal": "m"})
    mesh.compute_attributes()
    return mesh


def test_edge_report_and_flagging():
    mesh = fixture_mesh()
    values = max_edge_xy_m(mesh)
    np.testing.assert_allclose(values, [np.sqrt(2), np.sqrt(82)])
    summary = long_edge_summary(mesh, 2.0)
    assert summary["flagged_faces"] == 1
    assert summary["flagged_area_xy_m2"] == pytest.approx(4.5)
    np.testing.assert_array_equal(flag_long_edges(mesh, 2.0), [False, True])


def test_filter_creates_independent_mesh_and_preserves_original(tmp_path):
    mesh = fixture_mesh()
    filtered = filter_long_edges(mesh, 2.0)
    assert mesh.n_faces == 2
    assert filtered.n_faces == 1
    assert filtered.n_vertices == 3
    assert filtered.source_handles == ["A"]
    assert filtered.metadata["processing_history"][-1]["removed_faces"] == 1
    assert filtered.metadata["processing_history"][-1]["removed_area_xy_m2"] == pytest.approx(4.5)
    assert mesh.metadata.get("processing_history") is None
    assert filtered.metadata["validation"]["connected_components"] == 1
    filtered.save(tmp_path / "filtered")
    loaded = TerrainMesh.load(tmp_path / "filtered")
    assert loaded.n_faces == 1
    assert loaded.metadata["processing_history"][-1]["threshold_m"] == 2.0
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2], [1, 3, 4]])


@pytest.mark.parametrize("invalid", [-1, 0, float("nan"), float("inf"), "abc"])
def test_invalid_threshold_is_rejected(invalid):
    with pytest.raises(ValueError, match="limite|Limite"):
        filter_long_edges(fixture_mesh(), invalid)


def test_filter_rejects_removing_every_face():
    with pytest.raises(ValueError, match="todos os triângulos"):
        filter_long_edges(fixture_mesh(), 0.5)


def test_plot_highlights_suspects(tmp_path):
    from matplotlib.figure import Figure
    from solar_terrain.plotting import plot_terrain
    mesh = fixture_mesh()
    fig = Figure(figsize=(5, 4), dpi=100)
    plot_terrain(mesh, fig, three_d=False, flagged_faces=flag_long_edges(mesh, 2))
    out = tmp_path / "audit.png"
    fig.savefig(out)
    assert out.stat().st_size > 2500


def test_cli_edge_report_and_filter(tmp_path, capsys):
    from solar_terrain.cli import main
    import ezdxf
    doc = ezdxf.new()
    doc.modelspace().add_3dface([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    doc.modelspace().add_3dface([(1, 0, 0), (10, 0, 0), (10, 1, 0)])
    inp = tmp_path / "triangles.dxf"
    doc.saveas(inp)
    out = tmp_path / "result"
    assert main([str(inp), "--edge-report", "--max-edge-xy", "2", "--out", str(out)]) == 0
    output = capsys.readouterr().out
    assert '"flagged_faces": 1' in output
    from solar_terrain.dataset import load_dataset
    assert load_dataset(out).n_faces == 1


def test_serro_example_optional():
    from solar_terrain.dae_importer import import_dae
    path = Path(os.environ.get("TIN_DATA_DIR", "data/input")) / "Serro.dae"
    if not path.exists():
        pytest.skip("DAE de referência não versionado; rode com TIN_DATA_DIR")
    original = import_dae(path)
    summary = long_edge_summary(original, 40)
    assert summary["flagged_faces"] == 33
    assert summary["median_max_edge_xy_m"] == pytest.approx(8.8431146, abs=.001)
    filtered = filter_long_edges(original, 40)
    assert original.n_faces == 2462
    assert filtered.n_faces == 2429
    # O filtro remove a faixa artificial, mas não necessariamente quebra a
    # componente única; delimitar o terreno é uma etapa independente.
    assert filtered.metadata["validation"]["connected_components"] == 1
