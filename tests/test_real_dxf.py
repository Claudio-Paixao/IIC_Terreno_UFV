"""Testes de regressão com arquivos CAD fornecidos; omitidos caso estejam ausentes."""
from pathlib import Path
import os
import pytest
from solar_terrain import import_dxf

DATA = Path(os.environ.get("TIN_DATA_DIR", "data/input"))

@pytest.mark.parametrize("name,expected_faces,expected_components", [
    ("IS23007.04.01.ETP.dxf", 2359, 2),
    ("IS23008.01.03.01.MTP - seg topografia.dxf", 2359, 2),
    ("IS23009.04.01.ETP.dxf", 2594, 1),
    ("IS23010.04.01.ETP.dxf", 1037, 1),
])
def test_real_dxf(name, expected_faces, expected_components):
    filename = DATA / name
    if not filename.exists():
        pytest.skip("Levantamento não incluído no ambiente de testes")
    mesh = import_dxf(filename, units="m")
    assert mesh.n_faces == expected_faces
    assert mesh.metadata["validation"]["connected_components"] == expected_components
    assert mesh.metadata["validation"]["non_manifold_edges"] == 0


def test_contour_only_real_dxf_rejected_cleanly():
    filename = DATA / "EMP120-DE-G11-001_00.dxf"
    if not filename.exists():
        pytest.skip("Levantamento não incluído no ambiente de testes")
    from solar_terrain import DXFImportError
    with pytest.raises(DXFImportError, match="3DFACE"):
        import_dxf(filename, units="m")
