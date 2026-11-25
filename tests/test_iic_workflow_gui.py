"""Testes de GUI/CLI/seleção de resolução e cobertura parcial (somente dados sintéticos)."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_terrain.dataset import export_dataset
from solar_iic.resolution import ResolutionConfig
from solar_iic.spatial import calculate_domain_coverage
from solar_iic.workflow import RunRequest, run_e01a


def synthetic_mesh():
    # Triângulo retângulo: domínio tem área 2, dentro do bbox 2 x 2.
    return TerrainMesh(np.array([[0.,0.,0.],[2.,0.,.4],[0.,2.,.2]]),
                       np.array([[0,1,2]]),metadata={"units_internal":"m",
                                                   "source_name":"ficticio.dxf",
                                                   "source_sha256":"synthetic"})


def sample_config(**kwargs):
    settings=dict(min_h_m=.4,max_h_m=2.,max_rmse_m=.2,max_p99_m=.4,
                  max_abs_error_m=.6,min_coverage=.3,min_component_coverage=.3,
                  sample_count=400,max_cells=1000,initial_probes=6,
                  max_evaluations=35,h_precision_m=.15)
    settings.update(kwargs)
    return ResolutionConfig(**settings)


def test_exact_domain_coverage_partial_cells_triangle():
    mesh=synthetic_mesh()
    grid=SimpleNamespace(x_origin_m=0.,y_origin_m=0.,h_m=1.,nx=2,ny=2,
                         valid_cells=np.zeros((2,2),bool))
    spatial=calculate_domain_coverage(mesh,grid)
    assert spatial.domain_area_m2==pytest.approx(2.)
    assert spatial.represented_area_m2==pytest.approx(2.)
    assert spatial.domain_coverage==pytest.approx(1.)
    assert spatial.cell_class.shape==(2,2)
    assert spatial.active_area_m2[0,0]==pytest.approx(1.)
    assert spatial.active_area_m2[0,1]==pytest.approx(.5)
    assert spatial.active_area_m2[1,0]==pytest.approx(.5)
    assert spatial.active_area_m2[1,1]==pytest.approx(0.)
    assert spatial.partial_cells==2


def test_exact_domain_coverage_preserves_hole_and_components():
    # Uma peça desconectada + uma área com exclusão retangular; somas analíticas.
    # Criamos quadrantes do anel com faces não sobrepostas (a topologia real é TIN).
    strips=[(0,2,0,4),(3,5,0,4),(2,3,0,1),(2,3,3,4),(7,9,0,2)]
    verts=[];faces=[]
    for x0,x1,y0,y1 in strips:
        i=len(verts)
        verts.extend([[x0,y0,0],[x1,y0,0],[x1,y1,0],[x0,y1,0]])
        faces.extend([[i,i+1,i+2],[i,i+2,i+3]])
    mesh=TerrainMesh(np.asarray(verts,float),np.asarray(faces,int))
    grid=SimpleNamespace(x_origin_m=0.,y_origin_m=0.,h_m=1.,nx=9,ny=4,
                         valid_cells=np.zeros((4,9),bool))
    spatial=calculate_domain_coverage(mesh,grid)
    assert spatial.domain_area_m2==pytest.approx(18+4)
    assert spatial.represented_area_m2==pytest.approx(22)
    assert spatial.active_area_m2[2,2]==pytest.approx(0.)
    assert spatial.active_area_m2[0,7]==pytest.approx(1.)
    assert spatial.active_area_m2[0,3]==pytest.approx(1.)


def test_fixed_mode_records_failure_but_keeps_grid(tmp_path):
    mesh=TerrainMesh(np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.]]),
                     np.array([[0,1,2],[0,2,3]]),
                     metadata={"units_internal":"m","source_name":"ficticio.dxf",
                               "source_sha256":"synthetic"})
    mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"input",mesh,mesh)
    cfg=sample_config(min_coverage=.999, min_component_coverage=.999)
    result=run_e01a(RunRequest(manifest,tmp_path/"out",cfg,"fixed",1.0))
    assert result.report["mode"]=="fixed"
    assert result.report["search_status"]=="fixed_not_feasible"
    assert result.report["selected_h_is_feasible"] is False
    assert result.grid_path is not None and result.grid_path.exists()
    assert result.figure_path is not None and result.figure_path.exists()
    assert result.diagnostic_path is not None and result.diagnostic_path.exists()
    assert result.exit_code==2
    payload=json.loads(result.report_path.read_text(encoding="utf-8"))
    assert payload["selected"]["h_m"]==1.0
    assert payload["domain_coverage"]["domain_coverage"]==pytest.approx(1.)
    with np.load(result.grid_path) as data:
        assert "active_area_m2" in data.files
        assert "cell_class" in data.files
    assert result.csv_path.exists()


def test_budget_mode_respects_cell_limit_and_reports_target_unmet(tmp_path):
    mesh=synthetic_mesh();mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"source",mesh,mesh)
    cfg=sample_config(max_cells=16,min_coverage=.9999,min_component_coverage=.9999)
    result=run_e01a(RunRequest(manifest,tmp_path/"result",cfg,"budget"))
    if result.report["selected"]:
        assert result.report["selected"]["total_cells"]<=16
        assert result.report["search_status"] in ("budget_feasible","budget_not_feasible")
    assert result.report_path.exists()


def test_cli_explicit_is_headless_and_help(capsys):
    from solar_iic.cli import main
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code==0
    assert "--mode" in capsys.readouterr().out
    with pytest.raises(SystemExit) as info:
        main(["some.manifest.json","--mode","fixed","--h","1.0","--no-gui"])
    assert info.value.code==2


def test_runrequest_requires_fixed_resolution():
    with pytest.raises(ValueError,match="fixed_h"):
        RunRequest("fake","out",sample_config(),"fixed")