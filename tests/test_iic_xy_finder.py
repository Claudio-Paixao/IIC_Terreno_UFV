"""Regressões de triangulações CAD com vértices repetidos e TriFinder inválido."""
import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_iic.resolution import ReconstructionError, TinReference, reconstruct


def patch_with_split_vertices():
    # Duas faces de uma mesma região compartilham coordenadas XYZ, mas
    # a exportação as duplicou em diferentes índices.
    xy=np.array([[0,0,0],[10,0,1],[10,10,2],
                 [0,0,0],[10,10,2],[0,10,1]],float)
    return TerrainMesh(xy,np.array([[0,1,2],[3,4,5]],int),
                       metadata={"units_internal":"m"})


def test_repeated_xyz_vertices_are_welded_without_changing_mesh():
    mesh=patch_with_split_vertices()
    original_verts=mesh.vertices.copy()
    original_faces=mesh.faces.copy()
    reference=TinReference(mesh)
    assert reference.n_components==1
    assert len(reference.vertices)==4
    points=np.array([[2.,1.],[3.,8.]],float)
    z,faces=reference.elevations_at(points[:,0],points[:,1])
    assert (faces>=0).all()
    assert z==pytest.approx(.1*points[:,0]+.1*points[:,1])
    grid=reconstruct(reference,.5,4000)
    assert grid.valid_cells.sum()>0
    np.testing.assert_array_equal(mesh.vertices,original_verts)
    np.testing.assert_array_equal(mesh.faces,original_faces)


def test_spatial_index_rescues_valid_mesh_when_trifinder_rejects(monkeypatch):
    import solar_iic.resolution as resolution
    class UnsupportedTriFinder:
        def __init__(self,*args,**kwargs):
            raise RuntimeError("Triangulation is invalid")
    monkeypatch.setattr(resolution,"Triangulation",UnsupportedTriFinder)
    reference=TinReference(patch_with_split_vertices())
    assert type(reference.finder).__name__=="SpatialTinFinder"
    points=np.array([[1.,2.],[6.,3.],[11.,3.]],float)
    z,faces=reference.elevations_at(points[:,0],points[:,1])
    assert z[:2]==pytest.approx([.3,.9])
    assert faces[-1]==-1
    assert np.isnan(z[-1])
    grid=reconstruct(reference,1.,500)
    assert grid.valid_cells.sum()>0


def test_fallback_rejects_real_xy_overlaps_instead_of_choosing_a_face(monkeypatch):
    import solar_iic.resolution as resolution
    class UnsupportedTriFinder:
        def __init__(self,*args,**kwargs):
            raise RuntimeError("Triangulation is invalid")
    monkeypatch.setattr(resolution,"Triangulation",UnsupportedTriFinder)
    verts=np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.],
                    [2.,2.,1.],[8.,2.,1.],[8.,8.,1.]],float)
    mesh=TerrainMesh(verts,np.array([[0,1,2],[0,2,3],[4,5,6]],int),
                     metadata={"units_internal":"m"})
    with pytest.raises(ReconstructionError,match="faces sobrepostas em XY"):
        TinReference(mesh)


def test_reference_areal_dae_reports_xy_overlaps_if_present():
    """Teste de integração com o levantamento real já fornecido ao projeto."""
    from pathlib import Path
    from solar_terrain.dae_importer import import_dae
    path=Path("data/input/Areal.dae")
    if not path.is_file():
        pytest.skip("Areal.dae não está disponível nesta máquina")
    mesh=import_dae(path)
    assert mesh.n_faces==3134
    # A edição atual do arquivo Areal.dae contém sobreposição de área XY.
    # A importação 3D é válida, mas não define uma TIN 2,5D unívoca.
    # Impedir que o localizador selecione uma das faces silenciosamente.
    with pytest.raises(ReconstructionError,match="faces sobrepostas em XY"):
        TinReference(mesh)


def test_audit_identifies_overlapping_faces_and_z_disagreement():
    from scripts.diagnosticar_tin_xy import audit_mesh_xy
    verts=np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.],
                    [2.,2.,10.],[8.,2.,10.],[8.,8.,10.]],float)
    mesh=TerrainMesh(verts,np.array([[0,1,2],[0,2,3],[4,5,6]],int),
                     metadata={"units_internal":"m"})
    overlaps=audit_mesh_xy(mesh)
    assert len(overlaps)>=1
    assert all(row["intersection_area_m2"]>0 for row in overlaps)
    assert max(row["abs_z_difference_m"] for row in overlaps)>5
    assert not audit_mesh_xy(patch_with_split_vertices())
