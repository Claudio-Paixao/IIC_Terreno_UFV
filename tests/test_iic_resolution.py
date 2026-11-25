"""Testes E01A sintéticos, sem publicar dados de levantamentos reais."""
from dataclasses import replace
import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_iic.resolution import (
    CandidateMetrics, ReconstructionError, ResolutionConfig,
    TinReference, measure_candidate, reconstruct, select_resolution,
)


def cfg(**kwargs):
    return replace(ResolutionConfig(
        min_h_m=.25, max_h_m=2, max_rmse_m=.1, max_p99_m=.2,
        max_abs_error_m=.3, sample_count=2500, min_coverage=.7,
        min_component_coverage=.7, initial_probes=9, max_evaluations=65,
        h_precision_m=.08, max_cells=50000), **kwargs)


def rectangle(x0=0., x1=10., y0=0., y1=10., z_func=lambda x, y: x*.2+y*.3):
    vertices = np.array([[x0,y0,z_func(x0,y0)],
                         [x1,y0,z_func(x1,y0)],
                         [x1,y1,z_func(x1,y1)],
                         [x0,y1,z_func(x0,y1)]], float)
    return TerrainMesh(vertices, np.array([[0,1,2],[0,2,3]], int),
                       metadata={"units_internal":"m"})


def patch(x0=0, x1=10, y0=0, y1=10, function=lambda x,y: x*.2+y*.3):
    xy = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    return np.column_stack((xy,np.array([function(x,y) for x,y in xy])))


def combined(*patches):
    verts, faces = [], []
    for tri in patches:
        shift = len(verts)
        verts.extend(tri)
        faces.extend(np.array([[0,1,2],[0,2,3]])+shift)
    return TerrainMesh(np.asarray(verts,dtype=float),np.asarray(faces,dtype=int),
                       metadata={"units_internal":"m"})


def test_plan_reconstructed_exactly_with_any_h():
    mesh = rectangle(x0=400_000,x1=400_050,y0=7_800_000,y1=7_800_050,
                     z_func=lambda x,y: 50+.12*(x-400_000)-.07*(y-7_800_000))
    ref = TinReference(mesh)
    samples = ref.validation_samples(cfg())
    for h in (.56,1.31,2.):
        metric = measure_candidate(ref,cfg(),samples,h)
        assert metric.coverage > .7
        assert metric.rmse_m < 1e-10
        assert metric.max_abs_error_m < 1e-9
        assert metric.feasible


def test_preserve_two_disconnected_components():
    mesh = combined(patch(0,10,0,10), patch(12,22,0,10))
    ref = TinReference(mesh)
    grid = reconstruct(ref, .5, 50000)
    assert ref.n_components == 2
    z, ok = grid.interpolate(np.array([[5,5], [11,5], [15,5], [30,4]]))
    assert ok.tolist() == [True, False, True, False]
    assert np.isnan(z[1]) and np.isnan(z[3])
    m = measure_candidate(ref, cfg(), ref.validation_samples(cfg()), .5)
    assert m.component_coverage.keys() == {'0','1'}
    assert min(m.component_coverage.values()) > .7


def test_rectangular_hole_remains_unreconstructed():
    # Anel de oito quadrantes; anel interno é um vazio sem faces TIN.
    coords = [(0,4,0,4),(4,6,0,4),(6,10,0,4),
              (0,4,4,6),(6,10,4,6),
              (0,4,6,10),(4,6,6,10),(6,10,6,10)]
    verts, faces = [], []
    # Vértices compartilhados para adjacência topológica real entre quadrantes.
    store = {}
    for a,b,c,d in coords:
        indices=[]
        for x,y in [(a,c),(b,c),(b,d),(a,d)]:
            if (x,y) not in store:
                store[(x,y)] = len(verts)
                verts.append([x,y,.1*x+.3*y])
            indices.append(store[(x,y)])
        faces.extend([[indices[0],indices[1],indices[2]],
                      [indices[0],indices[2],indices[3]]])
    mesh=TerrainMesh(np.asarray(verts,float),np.asarray(faces,int),
                     metadata={"units_internal":"m"})
    ref=TinReference(mesh)
    surface=reconstruct(ref,.5,50000)
    _,ok=surface.interpolate(np.asarray([[5,5],[1,1],[9,9],[4.001,5]]))
    assert not ok[0] and ok[1] and ok[2]
    # Célula cortada pela borda da exclusão também fica mascarada.
    assert not ok[3]


def test_surface_nonlinear_error_decreases_for_fine_grid():
    # TIN com muitas faces representa superfície ondulada via interpolação linear.
    xs=np.linspace(0,20,41)
    xv,yv=np.meshgrid(xs,xs)
    verts=np.column_stack((xv.ravel(),yv.ravel(),
                           (np.sin(xv*.65)*np.cos(yv*.55)).ravel()))
    faces=[]
    for j in range(40):
        for i in range(40):
            a=j*41+i
            faces.extend([[a,a+1,a+42],[a,a+42,a+41]])
    mesh=TerrainMesh(verts,np.asarray(faces,int),metadata={"units_internal":"m"})
    ref=TinReference(mesh)
    samples=ref.validation_samples(cfg())
    coarse=measure_candidate(ref,cfg(),samples,2)
    fine=measure_candidate(ref,cfg(),samples,.5)
    assert fine.rmse_m < coarse.rmse_m
    assert fine.p99_abs_error_m < coarse.p99_abs_error_m


def test_result_reproducible_and_tin_not_mutated():
    mesh=rectangle(x0=0,x1=50,y0=0,y1=50)
    old_v=mesh.vertices.copy()
    old_f=mesh.faces.copy()
    first,surf=select_resolution(mesh,cfg())
    second,_=select_resolution(mesh,cfg())
    assert first.selected is not None
    assert first.selected.h_m==second.selected.h_m
    assert first.selected.rmse_m==second.selected.rmse_m
    assert np.array_equal(mesh.vertices,old_v)
    assert np.array_equal(mesh.faces,old_f)
    assert surf is not None
    assert first.selected.estimated_grid_bytes > 0
    assert first.selected.elapsed_s >= 0


def test_non_monotone_feasibility_is_not_assumed(monkeypatch):
    import solar_iic.resolution as module
    # Uma ilha de viabilidade em h alto, separada da região de h baixo.
    def fake_metric(_ref,_cfg,samples,h):
        feasible=(.34 <= h <= .68) or (1.22 <= h <= 1.36)
        return CandidateMetrics(h, 1,1,1,1, len(samples.z_m),len(samples.z_m),1.,{'0':1.},
                                0.,0.,0.,feasible,'synthetic',0.,0,100)
    monkeypatch.setattr(module,'measure_candidate',fake_metric)
    mesh=rectangle(x1=10,y1=10)
    result,_=select_resolution(mesh,cfg(max_evaluations=150, initial_probes=12))
    assert result.selected is not None
    assert 1.22 <= result.selected.h_m <= 1.36


def test_resource_budget_and_bad_configuration():
    mesh=rectangle(x1=50,y1=50)
    ref=TinReference(mesh)
    with pytest.raises(ReconstructionError,match="max_cells"):
        reconstruct(ref,.001,1000)
    with pytest.raises(ReconstructionError):
        cfg(min_h_m=0)
    with pytest.raises(ReconstructionError):
        cfg(min_coverage=1.1)


def test_overlapping_xy_is_rejected():
    mesh=combined(patch(0,10,0,10),patch(0,10,0,10))
    with pytest.raises(ReconstructionError, match="sobrepostas|localizar|não-manifold"):
        TinReference(mesh)


def test_irregular_l_shaped_boundary_is_preserved():
    # União de três quadrados formando L, com a área superior direita excluída.
    vertices = np.array([[0,0,0],[5,0,0],[10,0,0],
                         [0,5,0],[5,5,0],[10,5,0],
                         [0,10,0],[5,10,0]],float)
    # Ordem consistente CCW; geometria não contém o quadrado (5..10, 5..10).
    faces = np.array([[0,1,4],[0,4,3],
                      [1,2,5],[1,5,4],
                      [3,4,7],[3,7,6]],int)
    mesh=TerrainMesh(vertices,faces,metadata={"units_internal":"m"})
    surface=reconstruct(TinReference(mesh),.25,50000)
    z,valid=surface.interpolate(np.array([[2,2],[8,2],[2,8],[8,8],[5.02,8.0]]))
    assert valid.tolist()==[True,True,True,False,False]
    assert np.isnan(z[-2:]).all()


def test_crease_is_detected_as_approximation_error():
    # Mudança abrupta da declividade em x=5, superfície contínua (sem salto z).
    verts=np.array([[0,0,0],[5,0,0],[10,0,10],
                    [0,10,0],[5,10,0],[10,10,10]],float)
    faces=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]],int)
    mesh=TerrainMesh(verts,faces,metadata={"units_internal":"m"})
    ref=TinReference(mesh)
    samples=ref.validation_samples(cfg())
    coarse=measure_candidate(ref,cfg(),samples,1.31)
    fine=measure_candidate(ref,cfg(),samples,.25)
    assert coarse.max_abs_error_m > .01
    assert fine.rmse_m < coarse.rmse_m


def test_manifest_loader_integration(tmp_path):
    # Executado na CI com a biblioteca solar_terrain real; sem importar CAD.
    dataset = pytest.importorskip("solar_terrain.dataset")
    mesh=rectangle(x0=0,x1=30,y0=0,y1=30)
    mesh.metadata.update(source_name="terreno_sintetico.dae",source_sha256="synthetic")
    mesh.compute_attributes()
    manifest=dataset.export_dataset(tmp_path,mesh,mesh)
    restored=dataset.load_dataset(manifest)
    result,surf=select_resolution(restored,cfg(min_coverage=.5, min_component_coverage=.5))
    assert result.selected is not None
    assert surf is not None
    assert restored.n_faces==2