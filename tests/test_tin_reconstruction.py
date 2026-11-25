"""Garantias da reconstrução 2,5D: sem lacunas/overlaps e com cota unívoca."""
from pathlib import Path
import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from solar_terrain.mesh import TerrainMesh
from solar_terrain.pipeline import process_mesh, diagnose_surface
from solar_terrain.reconstruction import reconstruct_continuous_tin, ReconstructionError
from solar_terrain.dataset import export_dataset, read_manifest, load_dataset
from solar_terrain.clip import ClipBoundary
from solar_iic.resolution import TinReference, reconstruct, ReconstructionError as E01AError


def simple_domain_with_overlap_and_hole():
    # Retângulo com 4 triângulos incompletos: lacuna de área no centro,
    # uma face espúria atravessando uma face boa e XY/z duplicado.
    xy=np.asarray([
        [0,0,0],[10,0,1],[10,10,2],[0,10,1],
        [3,3,.6],[7,3,1.0],[7,7,1.4],[3,7,1.0],
        [2,2,15],[8,2,15],[8,8,15],
        [5,5,20],[5,5,1]],float)
    faces=np.asarray([
        [0,1,4],[1,5,4],[1,2,5],[2,6,5],
        [2,3,6],[3,7,6],[3,0,7],[0,4,7],
        [8,9,10],[8,9,11],[10,12,7],
    ],int)
    mesh=TerrainMesh(xy,faces,metadata={"source_name":"synthetic.dae",
                  "source_sha256":"x", "units_internal":"m",
                  "interpreted_source_units":"m"})
    mesh.compute_attributes()
    return mesh


def test_reconstruct_recovers_interior_domain_without_overlapping_faces(tmp_path):
    source=simple_domain_with_overlap_and_hole()
    before=source.vertices.copy()
    diagnosis=diagnose_surface(source)
    assert diagnosis["xy_overlap_pairs"]>0
    result=process_mesh(source,repair="auto")
    assert result.metadata["processing_history"][-1]["operation"]=="reconstruct_surface_xy"
    validation=result.metadata["reconstruction_validation"]
    assert validation["status"]=="valid_geometry"
    assert validation["coverage_ratio"]==pytest.approx(1.)
    assert validation["unintended_interior_holes"]==0
    assert validation["overlap_pairs"]==0
    assert validation["non_manifold_edges"]==0
    # Diferença simétrica contra exterior da união fonte.
    polys=shapely.polygons(source.vertices[source.faces][:,:,:2])
    source_union=shapely.union_all(polys)
    domain=Polygon(source_union.exterior)
    repaired=shapely.union_all(shapely.polygons(result.vertices[result.faces][:,:,:2]))
    assert repaired.symmetric_difference(domain).area<1e-6
    np.testing.assert_array_equal(source.vertices,before)
    assert len(result.metadata["processing_history"][-1]["z_conflicts"])>=1
    p=export_dataset(tmp_path,source,result)
    assert read_manifest(p)["selected_for_analysis"]=="reconstruido"
    loaded=load_dataset(p)
    assert loaded.n_faces==result.n_faces


@pytest.mark.parametrize("filename",["Serro.dae","VoltaRedonda.dae"])
def test_healthy_source_is_not_unnecessarily_retriangulated(filename):
    from solar_terrain.dae_importer import import_dae
    path=Path("data/input")/filename
    if not path.exists(): pytest.skip("LFS não disponível")
    source=import_dae(path)
    result=process_mesh(source)
    assert result is source


@pytest.mark.parametrize("filename",["Areal.dae","Itauna1.dae","Palmeiras.dae"])
def test_all_problematic_original_sources_become_full_continuous_tin(filename,tmp_path):
    from solar_terrain.dae_importer import import_dae
    path=Path("data/input")/filename
    if not path.exists(): pytest.skip("LFS não disponível")
    source=import_dae(path)
    diagnosis=diagnose_surface(source)
    assert diagnosis["needs_reconstruction"]
    result=process_mesh(source,repair="auto")
    report=result.metadata["reconstruction_validation"]
    assert report["status"]=="valid_geometry"
    assert report["area_uncovered_m2"]<max(1e-6,report["expected_area_xy_m2"]*1e-8)
    assert report["area_outside_m2"]<max(1e-6,report["expected_area_xy_m2"]*1e-8)
    assert report["unintended_interior_holes"]==0
    assert report["overlap_pairs"]==0
    assert report["non_manifold_edges"]==0
    op=result.metadata["processing_history"][-1]
    assert op["source_interior_holes"]>0
    assert op["algorithm"].startswith("preserved_source_faces_local_")
    # Regressão de QUALIDADE nas três bases: preservar a maioria das
    # faces e controlar a deterioração do percentil 99 de declividade.
    # Não é um limiar universal de aceitabilidade topográfica.
    assert op["retained_faces"]/source.n_faces>0.90
    before_p99=report["slope_source_p99_percent"]
    after_p99=report["slope_result_p99_percent"]
    assert after_p99 <= max(2.0*before_p99,before_p99+25.)
    restored_manifest=export_dataset(tmp_path/source.metadata["source_name"],source,result)
    assert read_manifest(restored_manifest)["selected_for_analysis"]=="reconstruido"
    check=load_dataset(restored_manifest)
    assert check.n_faces==result.n_faces
    # O produto final precisa ser processável também pela E01A.
    ref=TinReference(check)
    from solar_iic.workflow import budget_resolution
    h=budget_resolution(ref.extent,9000)
    surface=reconstruct(ref,h,9000)
    assert surface.valid_cells.any()


def test_explicit_perimeter_is_honored_with_missing_source_coverage():
    source=simple_domain_with_overlap_and_hole()
    boundary=ClipBoundary(Polygon([(1,1),(9,1),(9,9),(1,9)]), metadata={
        "source_name":"limits.dxf","horizontal_crs":None})
    new=process_mesh(source,boundary=boundary)
    assert new.metadata["reconstruction_validation"]["expected_area_xy_m2"]==pytest.approx(64.)
    pts=shapely.polygons(new.vertices[new.faces][:,:,:2])
    assert shapely.union_all(pts).symmetric_difference(boundary.geometry).area<1e-6


def test_cli_repairs_defective_dxf_faces_and_exports_valid_manifest(tmp_path):
    import ezdxf
    from solar_terrain.cli import main
    source=simple_domain_with_overlap_and_hole()
    cad=ezdxf.new("R2010")
    for face in source.faces:
        points=[tuple(map(float,point)) for point in source.vertices[face]]
        cad.modelspace().add_3dface(points)
    inp=tmp_path/"broken.dxf"
    cad.saveas(inp)
    folder=tmp_path/"out"
    assert main([str(inp),"--units","m","--out",str(folder)])==0
    manifest=folder/"broken.manifest.json"
    assert read_manifest(manifest)["selected_for_analysis"]=="reconstruido"
    repaired=load_dataset(manifest)
    assert repaired.metadata["reconstruction_validation"]["status"]=="valid_geometry"
    TinReference(repaired)


def test_export_rejects_invalid_original_without_reconstruction(tmp_path):
    from solar_terrain.dataset import DatasetError
    source=simple_domain_with_overlap_and_hole()
    with pytest.raises(DatasetError,match="sobreposições XY ou vazios"):
        export_dataset(tmp_path,source,source)
    assert not list(tmp_path.glob("*.manifest.json"))


def test_explicit_exclusion_is_preserved_in_boundary_clip_and_manifest(tmp_path):
    from solar_terrain.mesh import TerrainMesh
    verts=np.asarray([[0,0,0],[10,0,1],[10,10,2],[0,10,1]],float)
    base=TerrainMesh(verts,np.asarray([[0,1,2],[0,2,3]]),
                     metadata={"source_name":"boundary.dae",
                               "source_sha256":"boundary",
                               "units_internal":"m"})
    base.compute_attributes()
    desired=Polygon([(0,0),(10,0),(10,10),(0,10)],
                    holes=[[(4,4),(6,4),(6,6),(4,6)]])
    limit=ClipBoundary(desired,metadata={"source_name":"boundary.dxf",
        "source_sha256":"boundary","exclusion_layers":["EXCL"],
        "exterior_layers":["LIMITE"]})
    result=process_mesh(base,boundary=limit)
    union=shapely.union_all(shapely.polygons(result.vertices[result.faces][:,:,:2]))
    assert union.symmetric_difference(desired).area<1e-7
    assert len(union.interiors)==1
    manifest=export_dataset(tmp_path,base,result)
    assert read_manifest(manifest)["selected_for_analysis"] in {"recortado","reconstruido"}
    assert load_dataset(manifest).n_faces==result.n_faces


def test_local_repair_preserves_trusted_slopes_without_boundary_fans():
    """Regressão: rejeitar triângulo isolado a 100 m acima do terreno plano."""
    from tests.test_overlap_quality import grid_with_isolated_overlap
    good=grid_with_isolated_overlap()
    repaired=process_mesh(good,repair="auto")
    report=repaired.metadata["reconstruction_validation"]
    method=repaired.metadata["processing_history"][-1]
    assert "local" in method["algorithm"]
    assert report["overlap_pairs"]==0
    assert report["area_uncovered_m2"]<1e-7
    assert method["retained_faces"]>=32
    # A altitude do triângulo espúrio não pode contaminar o terreno.
    assert np.max(repaired.vertices[:,2])<=8.0001
    assert np.min(repaired.vertices[:,2])>=-1e-5
    assert report["slope_result_p99_percent"]<200
    assert "PRESERVED" in repaired.source_handles


def test_affine_harmonic_interpolation_reproduces_planar_slope():
    """Sem vincos: se o contorno define um plano, o interior segue o plano."""
    from solar_terrain.local_repair import _smooth_interiors
    xy=[np.array(a,float) for a in [(0,0),(10,0),(10,10),(0,10),(2,4)]]
    def plane(p):
        return 100+0.16*p[0]-0.09*p[1]
    z=[plane(p) for p in xy[:4]]+[500.]
    triangles=[(0,1,4),(1,2,4),(2,3,4),(3,0,4)]
    _smooth_interiors(xy,z,triangles,{4})
    assert z[4]==pytest.approx(plane(xy[4]),abs=1e-8)
    assert z[:4]==pytest.approx([plane(p) for p in xy[:4]],abs=0)
