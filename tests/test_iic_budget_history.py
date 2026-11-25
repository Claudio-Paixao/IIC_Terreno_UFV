"""Regressão E01A: orçamento geométrico, snapshots por modo e CLI modal."""
from dataclasses import replace
import json
import math
import numpy as np
import pytest

from solar_terrain.mesh import TerrainMesh
from solar_terrain.dataset import export_dataset
from solar_iic.resolution import ResolutionConfig
from solar_iic.workflow import RunRequest, run_e01a, budget_resolution
from solar_iic.history import load_last_valid, newest_last_valid


def config(**kwargs):
    args=dict(min_h_m=.4,max_h_m=2.,max_rmse_m=.5,max_p99_m=.6,
              max_abs_error_m=.8,min_coverage=.3,min_component_coverage=.3,
              sample_count=400,max_cells=36,initial_probes=6,
              max_evaluations=35,h_precision_m=.15,seed=2026)
    args.update(kwargs)
    return ResolutionConfig(**args)


def terrain(tmp_path):
    vertices=np.array([[0.,0.,0.],[10.,0.,1.],[10.,10.,2.],[0.,10.,1.]])
    mesh=TerrainMesh(vertices,np.array([[0,1,2],[0,2,3]]),
                     metadata={"units_internal":"m","source_name":"synthetic.dxf",
                               "source_sha256":"synthetic"})
    mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"tin",mesh,mesh)
    return manifest


@pytest.mark.parametrize("lx,ly,budget",[
    (10.,10.,36),(10.,10.,40),(30.,2.,17),(2.,30.,17),
    (90.,13.,800),(27.,71.,1000),(1.3,.77,11)])
def test_budget_chooses_finest_feasible_h(lx,ly,budget):
    h=budget_resolution((lx,ly),budget)
    n=lambda hh: math.ceil(lx/hh)*math.ceil(ly/hh)
    assert n(h)<=budget
    # Varredura completa das combinacoes integrais para conferir otimalidade.
    candidates=[max(lx/a,ly/b) for a in range(1,budget+1)
                for b in range(1,budget//a+1)]
    assert h==pytest.approx(min(candidates),rel=1e-12,abs=1e-13)
    assert n(h*(1-1e-6))>budget


def test_budget_is_one_candidate_even_when_error_limits_pass(tmp_path):
    manifest=terrain(tmp_path)
    out=run_e01a(RunRequest(manifest,tmp_path/"out",config(),"budget"))
    metric=out.report["selected"]
    assert len(out.report["candidates"])==1
    assert metric["total_cells"]<=36
    assert metric["total_cells"]>=25
    assert metric["h_m"]==pytest.approx(budget_resolution((10,10),36))
    assert out.report["selection_policy"]=="finest_h_within_cell_budget"
    assert out.report["mode"]=="budget"


def test_last_valid_three_modes_and_failed_run_never_replaces(tmp_path):
    manifest=terrain(tmp_path)
    destination=tmp_path/"results"
    cfg=config(max_cells=400,min_coverage=.3)
    saved={}
    for mode,h in (("fixed",1.),("budget",None),("auto",None)):
        output=run_e01a(RunRequest(manifest,destination,cfg,mode,h))
        assert output.exit_code==0, (mode,output.report["search_status"],output.report["selected"])
        restored=load_last_valid(destination,manifest,mode)
        assert restored is not None
        assert restored.report["mode"]==mode
        assert restored.figure_path.is_file()
        assert restored.grid_path.is_file()
        saved[mode]=restored.report["run_utc"]
    assert newest_last_valid(destination,manifest) is not None
    bad=run_e01a(RunRequest(manifest,destination,
               replace(cfg,min_coverage=.9999,min_component_coverage=.9999),"fixed",2.))
    assert bad.exit_code==2
    assert load_last_valid(destination,manifest,"fixed").report["run_utc"]==saved["fixed"]
    latest=json.loads((destination/"modes"/"fixed"/"latest.json").read_text(encoding="utf8"))
    assert latest["parameters"]["mode"]=="fixed"
    assert latest["parameters"]["fixed_h_m"]==1.
    assert latest["checksums"]["figure"]
    # Fonte diferente não deve apresentar resultados antigos como atuais.
    other=tmp_path/"outdated.manifest.json"
    other.write_text(manifest.read_text(encoding="utf8")+"\n",encoding="utf8")
    assert load_last_valid(destination,other,"fixed") is None
    # Corrupção de snapshot bloqueia a recuperação.
    path=load_last_valid(destination,manifest,"auto").grid_path
    path.write_bytes(b"corrupted")
    assert load_last_valid(destination,manifest,"auto") is None


def test_incomplete_cli_opens_prefilled_gui(monkeypatch):
    from solar_iic.cli import main
    import solar_iic.gui
    called=[]
    monkeypatch.setattr(solar_iic.gui,"main",lambda preset: called.append(preset) or 0)
    assert main(["land.manifest.json","--mode","budget","--max-cells","40000"])==0
    assert called[0]["mode"]=="budget"
    assert called[0]["cells"]==40000
    assert called[0]["manifest"]=="land.manifest.json"


def test_cli_mode_specific_parameters_without_gui(tmp_path,monkeypatch):
    manifest=terrain(tmp_path)
    import solar_iic.gui
    monkeypatch.setattr(solar_iic.gui,"main",lambda *_: pytest.fail("GUI não deve abrir"))
    from solar_iic.cli import main
    dest=tmp_path/"runs"
    code=main([str(manifest),"--out",str(dest),
               "--mode","budget","--max-cells","36",
               "--rmse",".5","--p99",".6","--max-error",".8",
               "--coverage",".3","--component-coverage",".3",
               "--samples","400"])
    assert code==0
    report=json.loads((dest/"e01a_report.json").read_text(encoding="utf8"))
    assert report["mode"]=="budget"
    assert report["selected"]["total_cells"]<=36
