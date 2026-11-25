"""Verificação de seleção de faces conflitantes sem alterar o original."""
from pathlib import Path
import json

import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_terrain.pipeline import process_mesh
from solar_terrain.overlap_quality import (
    OverlapResolutionError, find_overlap_conflicts,
    overlap_summary, resolve_overlaps_xy)
from solar_terrain.dataset import export_dataset,load_dataset,read_manifest
from solar_iic.resolution import TinReference


def grid_with_isolated_overlap():
    """Superfície plana coesa 4x4 mais triângulo desconectado com outra cota."""
    xx,yy=np.meshgrid(np.arange(5,dtype=float),np.arange(5,dtype=float))
    xyz=np.column_stack((xx.ravel(),yy.ravel(),(xx+yy).ravel()))
    faces=[]
    for row in range(4):
        for col in range(4):
            a=row*5+col
            faces += [[a,a+1,a+6],[a,a+6,a+5]]
    intrusive=np.array([[1.2,1.2,100.],[1.8,1.2,100.],[1.8,1.8,100.]])
    vertices=np.concatenate((xyz,intrusive))
    mesh=TerrainMesh(vertices,
         np.asarray(faces+[[25,26,27]],np.int32),
         metadata={"units_internal":"m","source_name":"Sintetico.dae",
                   "source_sha256":"example"})
    mesh.compute_attributes()
    return mesh


def test_safe_finds_island_and_preserves_original():
    mesh=grid_with_isolated_overlap()
    original=mesh.vertices.copy()
    original_faces=mesh.faces.copy()
    summary=overlap_summary(mesh)
    assert summary["conflict_pairs"]>=1
    assert summary["affected_faces"]>=2
    assert summary["max_abs_z_difference_m"]>90
    result=resolve_overlaps_xy(mesh,policy="safe")
    assert result.n_faces==32
    assert not find_overlap_conflicts(result)
    assert TinReference(result).n_components==1
    meta=result.metadata["processing_history"][-1]
    assert meta["operation"]=="resolve_overlaps_xy"
    assert meta["policy"]=="safe"
    assert meta["removed_indices"]==[32]
    assert meta["lost_domain_fraction"]==pytest.approx(0.,abs=1e-12)
    np.testing.assert_array_equal(mesh.vertices,original)
    np.testing.assert_array_equal(mesh.faces,original_faces)


def test_safe_blocks_ambiguous_valid_competing_faces():
    vertices=np.asarray([[0,0,0],[10,0,0],[10,10,0],
                         [0,0,3],[10,0,3],[10,10,3]],float)
    mesh=TerrainMesh(vertices,np.asarray([[0,1,2],[3,4,5]],int),
                     metadata={"units_internal":"m"})
    mesh.compute_attributes()
    with pytest.raises(OverlapResolutionError,match="ambíguo"):
        resolve_overlaps_xy(mesh,policy="safe")
    result=resolve_overlaps_xy(mesh,policy="heuristic",max_removed_fraction=.6)
    assert result.n_faces==1
    assert not find_overlap_conflicts(result)


def test_limit_blocks_silent_terrain_loss():
    mesh=grid_with_isolated_overlap()
    with pytest.raises(OverlapResolutionError,match="excede limite"):
        resolve_overlaps_xy(mesh,policy="heuristic",max_removed_fraction=.001)
    result=resolve_overlaps_xy(mesh,policy="heuristic")
    assert result.n_faces==32


def test_export_filter_variant_and_combination(tmp_path):
    mesh=grid_with_isolated_overlap()
    filtered=process_mesh(mesh,overlap_policy="safe",repair="off")
    manifest=export_dataset(tmp_path,mesh,filtered)
    assert read_manifest(manifest)["selected_for_analysis"]=="filtrado"
    assert load_dataset(manifest).n_faces==32
    info=read_manifest(manifest)["artifacts"]["filtrado"]["processing"]["filter"]
    assert info["overlap_xy"]["policy"]=="safe"
    assert not find_overlap_conflicts(load_dataset(manifest))
    # Combinação com filtro de arestas, usando limite que preserva a TIN.
    result=process_mesh(mesh,max_edge_xy=10.,overlap_policy="safe",repair="off")
    assert [x["operation"] for x in result.metadata["processing_history"]]==[
        "filter_long_edges_xy","resolve_overlaps_xy"]
    export_dataset(tmp_path,mesh,result)
    assert load_dataset(manifest).n_faces==32


def test_input_source_areal_overlap_cannot_be_mistaken_for_valid():
    path=Path("data/input/Areal.dae")
    if not path.is_file():
        pytest.skip("DAE real só quando o Git LFS estiver disponível")
    from solar_terrain.dae_importer import import_dae
    imported=import_dae(path)
    pairs=find_overlap_conflicts(imported)
    assert len(pairs)>=300
    assert len({i for p in pairs for i in (p.a,p.b)})>=200
    with pytest.raises(OverlapResolutionError):
        resolve_overlaps_xy(imported,policy="safe")


def test_areal_heuristic_resolves_xy_and_is_accepted_by_iic_if_available():
    path=Path("data/input/Areal.dae")
    if not path.is_file():
        pytest.skip("Areal.dae não disponibilizado nesta máquina")
    from solar_terrain.dae_importer import import_dae
    original=import_dae(path)
    filtered=resolve_overlaps_xy(original,policy="heuristic")
    assert filtered.n_faces==3062
    assert not find_overlap_conflicts(filtered)
    assert filtered.metadata["validation"]["connected_components"]==1
    assert filtered.metadata["validation"]["non_manifold_edges"]==0
    from solar_iic.resolution import TinReference, reconstruct
    reference=TinReference(filtered)
    assert reference.n_components==1
    result=reconstruct(reference, 2.0, 100_000)
    assert result.valid_cells.any()
    op=filtered.metadata["processing_history"][-1]
    assert op["source_faces"]==3134
    assert op["removed_faces"]==72
    assert op["lost_domain_fraction"]<=.03
