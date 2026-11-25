"""Regressão COLLADA: unidades, cena, geometria e amostras locais opcionais."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np
import pytest

from solar_terrain.dae_importer import DAEImportError, import_dae, inspect_dae


def dae_xml(*, meter='0.0254', axis='Z_UP', positions='0 0 0 100 0 0 0 100 100',
            count=1, indices='0 0 1 0 2 0', xforms='', primitive='triangles',
            instances=1):
    """Malha mínima com VERTEX e NORMAL intercalados nos índices."""
    pos_count = len(positions.split())
    p = '' if primitive != 'triangles' else f'<p>{indices}</p>'
    nodes = ''.join(f'<node id="n{i}">{xforms}<instance_geometry url="#g"/></node>' for i in range(instances))
    return f'''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
 <asset><unit meter="{meter}" name="inch"/><up_axis>{axis}</up_axis></asset>
 <library_geometries><geometry id="g"><mesh>
 <source id="coords"><float_array id="floatcoords" count="{pos_count}">{positions}</float_array>
 <technique_common><accessor source="#floatcoords" count="{pos_count//3}" stride="3">
 <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
 </accessor></technique_common></source>
 <source id="norm"><float_array id="normcoords" count="3">0 0 1</float_array>
 <technique_common><accessor source="#normcoords" count="1" stride="3">
 <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
 </accessor></technique_common></source>
 <vertices id="vertices"><input semantic="POSITION" source="#coords"/></vertices>
 <{primitive} count="{count}"><input semantic="VERTEX" source="#vertices" offset="0"/>
 <input semantic="NORMAL" source="#norm" offset="1"/>{p}</{primitive}>
 </mesh></geometry></library_geometries>
 <library_visual_scenes><visual_scene id="main">{nodes}</visual_scene></library_visual_scenes>
 <scene><instance_visual_scene url="#main"/></scene>
</COLLADA>'''


def write_dae(tmp_path, **kwargs):
    dest = tmp_path / 'amostra.dae'
    dest.write_text(dae_xml(**kwargs), encoding='utf-8')
    return dest


def test_dae_units_and_area(tmp_path):
    path = write_dae(tmp_path)
    info = inspect_dae(path)
    assert info['triangles_declared'] == 1
    assert info['declared_units'] == 'inch'
    mesh = import_dae(path)
    assert mesh.n_faces == 1
    assert mesh.n_vertices == 3
    assert mesh.attributes['area_xy_m2'][0] == pytest.approx(2.54**2 / 2)
    assert mesh.metadata['unit_scale_to_m'] == pytest.approx(.0254)
    assert mesh.metadata['validation']['connected_components'] == 1


def test_dae_explicit_units_override(tmp_path):
    mesh = import_dae(write_dae(tmp_path), units='m')
    assert mesh.attributes['area_xy_m2'][0] == pytest.approx(5000)
    assert 'difere' in mesh.metadata['warning']


def test_dae_scene_transformations(tmp_path):
    path = write_dae(tmp_path, meter='1', xforms='<translate>10 20 30</translate><scale>2 2 2</scale>')
    mesh = import_dae(path)
    assert mesh.attributes['area_xy_m2'][0] == pytest.approx(20000)
    np.testing.assert_allclose(mesh.vertices.min(axis=0), [10, 20, 30])
    assert mesh.vertices[:, 2].max() == pytest.approx(230)


def test_dae_y_up_axis(tmp_path):
    path = write_dae(tmp_path, meter='1', axis='Y_UP', positions='0 0 0 1 0 0 0 0 -1')
    mesh = import_dae(path)
    assert mesh.attributes['area_xy_m2'][0] == pytest.approx(.5)
    assert np.allclose(mesh.vertices[:, 2], 0)


def test_dae_x_up_axis(tmp_path):
    path = write_dae(tmp_path, meter='1', axis='X_UP', positions='0 0 0 0 1 0 0 0 -1')
    mesh = import_dae(path)
    assert mesh.attributes['area_xy_m2'][0] == pytest.approx(.5)
    assert np.allclose(mesh.vertices[:, 2], 0)


def test_dae_multiple_instances(tmp_path):
    mesh = import_dae(write_dae(tmp_path, instances=2))
    assert mesh.n_faces == 1
    assert mesh.metadata['dae_geometry_instances'] == 2
    assert mesh.metadata['import_stats']['duplicate_triangles'] == 1


def test_dae_degenerate_triangles(tmp_path):
    path = write_dae(tmp_path, count=2, indices='0 0 1 0 2 0 0 0 0 0 0 0')
    mesh = import_dae(path)
    assert mesh.n_faces == 1
    assert mesh.metadata['import_stats']['degenerate_triangles'] == 1


def test_dae_unsupported_geometry_is_not_silently_discarded(tmp_path):
    with pytest.raises(DAEImportError, match='não triangulados'):
        import_dae(write_dae(tmp_path, primitive='polylist'))


def test_dae_invalid_xml(tmp_path):
    path = tmp_path / 'erro.dae'
    path.write_text('<COLLADA><broken></COLLADA>', encoding='utf-8')
    with pytest.raises(DAEImportError, match='inválido'):
        import_dae(path)


def test_dae_bad_index_count(tmp_path):
    with pytest.raises(DAEImportError, match='Contagem'):
        import_dae(write_dae(tmp_path, count=2))


@pytest.mark.parametrize('name,expected_faces,discarded', [
    ('Palmeiras.dae', 12021, 7),
    ('Serro.dae', 2462, 0),
    ('VoltaRedonda.dae', 6861, 0),
    ('Areal.dae', 3134, 53),
    ('Itauna1.dae', 1474, 6),
])
def test_real_dae_if_available(name, expected_faces, discarded):
    path = Path(os.environ.get('TIN_DATA_DIR', 'data/input')) / name
    if not path.exists():
        pytest.skip('DAE de referência não versionado; execute localmente com TIN_DATA_DIR')
    mesh = import_dae(path)
    assert mesh.n_faces == expected_faces
    assert mesh.metadata['import_stats'].get('degenerate_triangles', 0) == discarded
    assert mesh.metadata['validation']['non_manifold_edges'] == 0
    assert mesh.metadata['units_internal'] == 'm'


def test_dae_cli_inspect_export_and_plot(tmp_path, capsys):
    from solar_terrain.cli import main
    from solar_terrain.mesh import TerrainMesh

    path = write_dae(tmp_path)
    assert main([str(path), '--inspect']) == 0
    assert 'COLLADA/DAE' in capsys.readouterr().out
    out = tmp_path / 'export'
    png = tmp_path / 'imagem.png'
    assert main([str(path), '--out', str(out), '--png', str(png), '--plan']) == 0
    from solar_terrain.dataset import load_dataset
    loaded = load_dataset(out)
    assert loaded.n_faces == 1
    assert loaded.metadata['format'] == 'COLLADA/DAE'
    assert png.stat().st_size > 2000


def test_dae_gui_import_dispatch(monkeypatch):
    from types import SimpleNamespace
    from solar_terrain import app

    dispatched = []
    monkeypatch.setattr(
        app, 'import_dae',
        lambda path, *, units, layer, crs: (path, units, layer, crs),
    )

    class Var:
        def __init__(self, value):
            self.value = value
        def get(self):
            return self.value

    gui = SimpleNamespace(
        path_var=Var('terreno.dae'),
        layer_var=Var('(todas)'),
        unit_var=Var('auto'),
        crs_var=Var(''),
        _background=lambda action, fn: dispatched.append((action, fn)),
    )
    app.TerrainApp._import(gui)
    assert dispatched[0][0] == 'import'
    assert dispatched[0][1]() == ('terreno.dae', 'auto', None, None)


def test_dae_gui_inspect_dispatch(monkeypatch):
    from types import SimpleNamespace
    from solar_terrain import app

    tasks = []
    monkeypatch.setattr(app, 'inspect_dae', lambda path: {'file': path})
    gui = SimpleNamespace(
        path_var=SimpleNamespace(get=lambda: 'terreno.dae'),
        _background=lambda action, fn: tasks.append((action, fn)),
    )
    app.TerrainApp._inspect(gui)
    assert tasks[0][0] == 'inspect'
    assert tasks[0][1]() == {'file': 'terreno.dae'}
