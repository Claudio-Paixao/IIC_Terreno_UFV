"""Módulo 01: eventos de progresso por marcos não alteram a TIN."""
import numpy as np

from solar_terrain.mesh import TerrainMesh
from solar_terrain.pipeline import process_mesh


def test_pipeline_progress_is_monotonic_and_does_not_alter_geometry():
    mesh=TerrainMesh(
        np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.]]),
        np.array([[0,1,2],[0,2,3]],dtype=np.int32),
        metadata={"units_internal":"m","source_name":"planar.dxf",
                  "source_sha256":"synthetic"})
    mesh.compute_attributes()
    stages=[]
    result=process_mesh(mesh,repair="auto",progress_update=lambda p,msg:
                        stages.append((p,msg)))
    assert result.n_faces==2
    assert stages[0][0]==0
    assert stages[-1][0]==100
    assert [pct for pct,_ in stages]==sorted(pct for pct,_ in stages)
    np.testing.assert_allclose(result.vertices,mesh.vertices)
    np.testing.assert_array_equal(result.faces,mesh.faces)


def test_pipeline_progress_with_edge_filter():
    mesh=TerrainMesh(
        np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.]]),
        np.array([[0,1,2],[0,2,3]],dtype=np.int32),
        metadata={"units_internal":"m","source_name":"planar.dxf",
                  "source_sha256":"synthetic"})
    mesh.compute_attributes()
    stages=[]
    output=process_mesh(mesh,max_edge_xy=20,repair="off",
                        progress_update=lambda p,msg:stages.append(p))
    assert stages[-1]==100
    assert stages==sorted(stages)
    assert output.n_faces==2
