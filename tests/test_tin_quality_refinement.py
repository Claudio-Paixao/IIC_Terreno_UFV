"""Regressão do refinamento: geometria de origem e comportamento em DAE reais.

Arestas são subdivididas SEM alterar o plano da TIN, os vértices medidos
ou a área de domínio. O algoritmo não tenta eliminar rochas/taludes.
"""
from pathlib import Path

import numpy as np
import pytest

from solar_terrain.triangulation_quality import (
    refine_patch_slivers, audit_slivers, _shape,
)


def _height_on_mesh(xy, vertices, faces):
    """Interpolador baricêntrico local somente para casos sintéticos pequenos."""
    point=np.asarray(xy,float)
    for a,b,c in np.asarray(faces,int):
        p=np.asarray(vertices[[a,b,c]],float)
        u=p[1,:2]-p[0,:2]
        v=p[2,:2]-p[0,:2]
        d=point-p[0,:2]
        det=u[0]*v[1]-u[1]*v[0]
        if abs(det)<1e-12:
            continue
        t=(d[0]*v[1]-d[1]*v[0])/det
        s=(u[0]*d[1]-u[1]*d[0])/det
        if t>=-1e-10 and s>=-1e-10 and t+s<=1+1e-10:
            return float(p[0,2]+t*(p[1,2]-p[0,2])+s*(p[2,2]-p[0,2]))
    raise ValueError("Ponto fora da malha")


def test_long_thin_patch_refines_without_changing_surface_or_measurements():
    # Uma saliência real de 2 m permanece inalterada. O elemento ruim
    # atravessa 100 m e compartilha uma aresta com a face preservada.
    xyz=np.array([
        [0.,0.,100.],
        [100.,0.,110.],
        [10.,.3,103.],
        [35.,-20.,102.],
    ])
    faces=np.array([[0,1,2],[1,0,3]],int)
    handles=["LOCAL_PATCH","PRESERVED"]
    before=audit_slivers(xyz,faces,handles,reference_edge_m=5.)
    assert len(before)==1
    new_xyz,new_faces,new_handles,report=refine_patch_slivers(
        xyz,faces,handles,reference_edge_m=5.)
    assert report["edge_splits"]>=1
    assert report["flagged_after"]<=report["flagged_before"]
    assert len(new_xyz)>len(xyz)
    assert len(new_handles)==len(new_faces)
    np.testing.assert_array_equal(xyz,new_xyz[:len(xyz)])
    for trial in ([20.,.07],[60.,.11],[30.,-5.],[15.,-2.]):
        # Só comparar pontos no interior da superfície original.
        try:
            expected=_height_on_mesh(trial,xyz,faces)
        except ValueError:
            continue
        actual=_height_on_mesh(trial,new_xyz,new_faces)
        assert actual==pytest.approx(expected,abs=1e-9)
    assert "PRESERVED" in new_handles
    assert "LOCAL_PATCH" in new_handles
    assert report["source_surface_unchanged_by_splits"]


@pytest.mark.parametrize("file_name",["Areal.dae","Serro.dae"])
def test_real_terrain_has_no_regression_with_quality_refinement(file_name):
    """Rodar o DAE REAL do Git LFS, comparando com comportamento sem refinamento."""
    from solar_terrain.dae_importer import import_dae
    from solar_terrain.pipeline import process_mesh
    from solar_iic.resolution import TinReference, reconstruct
    from solar_iic.workflow import budget_resolution

    path=Path("data/input")/file_name
    if not path.is_file():
        pytest.skip("Arquivo real não está disponível")
    if path.read_bytes()[:40].startswith(b"version https://git-lfs.github.com/"):
        pytest.skip("Git LFS não foi materializado; não constitui validação real")

    source=import_dae(path)
    original_vertices=source.vertices.copy()
    old=process_mesh(source,repair="auto",refine_elongated_faces=False)
    new=process_mesh(source,repair="auto",refine_elongated_faces=True)
    np.testing.assert_array_equal(source.vertices,original_vertices)

    if old is source:
        assert new is source
        print(f"REAL {file_name}: fonte sem necessidade de reconstrução, "
              "preservada integralmente")
        return

    validation=new.metadata["reconstruction_validation"]
    assert validation["status"]=="valid_geometry"
    assert validation["overlap_pairs"]==0
    assert validation["non_manifold_edges"]==0
    assert validation["unintended_interior_holes"]==0
    assert validation["area_uncovered_m2"]<1e-6
    assert validation["area_outside_m2"]<1e-4
    for name in ("area_uncovered_m2","area_outside_m2"):
        assert validation[name]<=max(1e-5,old.metadata["reconstruction_validation"][name]*1.05)
    old_op=old.metadata["processing_history"][-1]
    new_op=new.metadata["processing_history"][-1]
    quality=new_op["triangulation_quality"]
    assert new_op["retained_faces"]==old_op["retained_faces"]
    assert new_op["patched_area_m2"]==pytest.approx(old_op["patched_area_m2"],abs=1e-6)
    assert quality["flagged_after"]<=quality["flagged_before"]
    assert quality["max_flagged_edge_after_m"]<=quality["max_flagged_edge_before_m"]+1e-9

    # Comparar valores de terreno no mesmo grid: preservar a interpolação
    # altimétrica, inclusive pequenos relevos naturais.
    a=TinReference(old)
    b=TinReference(new)
    h=budget_resolution(a.extent,2400)
    grid_a=reconstruct(a,h,2400)
    grid_b=reconstruct(b,h,2400)
    np.testing.assert_array_equal(grid_a.valid_cells,grid_b.valid_cells)
    np.testing.assert_allclose(grid_a.z_nodes_m,grid_b.z_nodes_m,
                               rtol=0.,atol=5e-5,equal_nan=True)
    print(f"REAL {file_name}: faces antigas={old.n_faces}; "
          f"novas={new.n_faces}; refino={quality['edge_splits']}; "
          f"arestas suspeitas antes={quality['flagged_before']}, "
          f"depois={quality['flagged_after']}; "
          f"max antes={quality['max_flagged_edge_before_m']:.3f} m, "
          f"depois={quality['max_flagged_edge_after_m']:.3f} m")
    if file_name=="Areal.dae":
        assert quality["flagged_before"]>0, "Areal deveria conter face longa previamente observada"
        assert quality["edge_splits"]>0, "Areal não recebeu melhoria de conectividade"
