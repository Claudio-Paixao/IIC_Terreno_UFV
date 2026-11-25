"""Integração real entre E01A e E01B sobre TIN sintética reproduzível."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from solar_terrain.dataset import export_dataset
from solar_terrain.mesh import TerrainMesh
from solar_iic.resolution import ResolutionConfig
from solar_iic.workflow import RunRequest,run_e01a
from solar_iic.features import FeatureConfig
from solar_iic.features_workflow import FeatureRequest,run_e01b
from solar_iic.features_cli import main as cli_main


def fixture_e01a(tmp_path, *, canonical=False, render_plots=False):
    mesh=TerrainMesh(
        np.array([[0.,0.,0.],[20.,0.,2.],[20.,20.,3.],[0.,20.,1.]]),
        np.array([[0,1,2],[0,2,3]],dtype=int),
        metadata={"units_internal":"m","source_name":"e01b_synthetic.dxf",
                  "source_sha256":"e01b_synthetic"})
    mesh.compute_attributes()
    manifest_folder=(tmp_path/"data"/"output"/"e01b_synthetic" if canonical
                     else tmp_path/"tin")
    e01a_folder=(tmp_path/"data"/"output"/"iic"/"e01b_synthetic"/"e01a"
                 if canonical else tmp_path/"e01a")
    manifest=export_dataset(manifest_folder,mesh,mesh)
    cfg=ResolutionConfig(min_h_m=.4,max_h_m=2.5,max_rmse_m=.5,
                         max_p99_m=.5,max_abs_error_m=.6,
                         min_coverage=.25,min_component_coverage=.25,
                         sample_count=300,max_cells=3000,
                         initial_probes=5,max_evaluations=20)
    e01a=run_e01a(RunRequest(manifest,e01a_folder,cfg,"fixed",1.),
                  render_plots=render_plots)
    assert e01a.exit_code==0
    return manifest,e01a


def test_e01b_pipeline_writes_complete_independent_snapshot(tmp_path):
    manifest,e01a=fixture_e01a(tmp_path)
    request=FeatureRequest(
        manifest,e01a.report_path,e01a.grid_path,tmp_path/"e01b",
        FeatureConfig(table_length_m=4,table_width_m=3,
                      medium_window_cells=5))
    first=run_e01b(request,render_plots=False)
    second=run_e01b(request,render_plots=False)
    assert first.directory!=second.directory
    for path in (first.csv_path,first.maps_path,first.report_path,
                 first.descriptive_path,first.predictor_sets_path,first.omo_path):
        assert path.is_file()
    with first.csv_path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert rows and "s4_valid_fraction" in rows[0]
    assert "s1_aspect_sin" in rows[0]
    assert "target" not in rows[0] and "label" not in rows[0]
    with np.load(first.maps_path,allow_pickle=False) as arr:
        assert arr["s4_plane_roughness_rmse_m"].shape == arr["cell_class"].shape
        assert np.nanmin(arr["s4_valid_fraction"])>=0
        assert np.nanmax(arr["s4_valid_fraction"])<=1
    report=json.loads(first.report_path.read_text(encoding="utf-8"))
    assert report["schema"]=="e01b/1.0"
    assert report["data_policy"].startswith("no favorability")
    pointer=json.loads((tmp_path/"e01b"/"latest.json").read_text(encoding="utf-8"))
    assert pointer["relative_run"].endswith(second.directory.name)
    assert first.directory.is_dir()


def test_e01b_rejects_stale_or_damaged_upstream(tmp_path):
    manifest,e01a=fixture_e01a(tmp_path)
    altered=tmp_path/"tin"/"altered.manifest.json"
    altered.write_text(manifest.read_text(encoding="utf-8")+"\n",encoding="utf-8")
    request=FeatureRequest(altered,e01a.report_path,e01a.grid_path,
                           tmp_path/"bad",FeatureConfig(4,3))
    with pytest.raises(ValueError,match="manifesto"):
        run_e01b(request,render_plots=False)
    assert not (tmp_path/"bad"/"latest.json").exists()


def test_e01b_cli_is_explicit_and_headless(tmp_path,capsys):
    manifest,e01a=fixture_e01a(tmp_path)
    dest=tmp_path/"cli"
    assert cli_main(["--manifest",str(manifest),
                     "--e01a-report",str(e01a.report_path),
                     "--e01a-grid",str(e01a.grid_path),
                     "--out",str(dest),"--length","4","--width","3",
                     "--medium-m","5","--no-figures"])==0
    assert "Base:" in capsys.readouterr().out
    assert (dest/"latest.json").is_file()

def test_autodiscovery_of_approved_snapshot_and_manifest_only_cli(tmp_path,capsys):
    from solar_iic.features_sources import discover_e01a,default_e01b_dir
    manifest,e01a=fixture_e01a(tmp_path,canonical=True,render_plots=True)
    detected=discover_e01a(manifest)
    assert detected.origin=="snapshot"
    assert detected.mode=="fixed"
    assert detected.report.is_file()
    assert detected.grid.is_file()
    assert detected.e01a_dir.name=="e01a"
    assert default_e01b_dir(manifest)==detected.e01a_dir.parent/"e01b"
    output_dir=default_e01b_dir(manifest)
    assert cli_main(["--manifest",str(manifest),
                     "--length","4","--width","3","--no-figures"])==0
    assert output_dir.joinpath("latest.json").is_file()
    assert "automaticamente" in capsys.readouterr().out


def test_autodiscovery_of_compatible_direct_e01a_without_snapshot(tmp_path):
    from solar_iic.features_sources import discover_e01a
    manifest,e01a=fixture_e01a(tmp_path,canonical=True,render_plots=False)
    detected=discover_e01a(manifest)
    assert detected.origin=="direto"
    assert detected.report==e01a.report_path
    assert detected.grid==e01a.grid_path


def test_autodiscovery_rejects_stale_manifest_and_wrong_artifact(tmp_path):
    from solar_iic.features_sources import discover_e01a
    manifest,e01a=fixture_e01a(tmp_path,canonical=True,render_plots=False)
    original=manifest.read_text(encoding="utf-8")
    manifest.write_text(original+"\n",encoding="utf-8")
    with pytest.raises(FileNotFoundError,match="Não foi encontrada"):
        discover_e01a(manifest)
    manifest.write_text(original,encoding="utf-8")
    with pytest.raises(ValueError,match="não consta no manifesto"):
        discover_e01a(manifest,artifact="reconstruido")


def test_autodiscovery_requires_real_e01a_and_shows_expected_folder(tmp_path):
    from solar_iic.features_sources import discover_e01a
    manifest,e01a=fixture_e01a(tmp_path,canonical=True,render_plots=False)
    e01a.grid_path.unlink()
    with pytest.raises(FileNotFoundError,match="Pasta examinada"):
        discover_e01a(manifest)

def test_autodiscovery_rejects_corrupt_legacy_grid(tmp_path):
    from solar_iic.features_sources import discover_e01a
    manifest,e01a=fixture_e01a(tmp_path,canonical=True,render_plots=False)
    e01a.grid_path.write_bytes(b"not-a-npz")
    with pytest.raises(FileNotFoundError,match="Não foi encontrada"):
        discover_e01a(manifest)

def test_e01a_progress_and_execution_metadata(tmp_path):
    manifest,_=fixture_e01a(tmp_path)
    from solar_iic.resolution import ResolutionConfig
    statuses=[]
    cfg=ResolutionConfig(min_h_m=.5,max_h_m=2.,max_rmse_m=.6,
                         max_p99_m=.7,max_abs_error_m=.9,
                         min_coverage=.3,min_component_coverage=.3,
                         sample_count=300,max_cells=3000,
                         initial_probes=5,max_evaluations=20)
    output=run_e01a(
        RunRequest(manifest,tmp_path/"timed_a",cfg,"auto"),
        render_plots=False,
        progress_update=lambda p,msg:statuses.append((p,msg)))
    assert statuses[0][0]==0
    assert [p for p,_ in statuses]==sorted(p for p,_ in statuses)
    assert statuses[-1][0]>=90
    assert any("candidatos" in msg for _,msg in statuses)
    execution=output.report["execution"]
    assert execution["elapsed_s"]>0
    assert execution["started_utc"] and execution["finished_utc"]
    assert execution["environment"]["python"]
    assert execution["checkpoints_elapsed_s"]["resolution"]>=0
    persisted=json.loads(output.report_path.read_text(encoding="utf-8"))
    assert persisted["execution"]["elapsed_s"]>0
    assert persisted["config"]["max_evaluations"]==20


def test_e01b_progress_and_phase_timings(tmp_path):
    manifest,e01a=fixture_e01a(tmp_path)
    progresses=[]
    finished=run_e01b(FeatureRequest(
        manifest,e01a.report_path,e01a.grid_path,tmp_path/"timed_b",
        FeatureConfig(table_length_m=3,table_width_m=3)),
        render_plots=False,
        progress_update=lambda p,msg:progresses.append((p,msg)))
    assert progresses[0][0]==0
    assert progresses[-1][0]==100
    assert [p for p,_ in progresses]==sorted(p for p,_ in progresses)
    assert any("células válidas" in msg for _,msg in progresses)
    summary=json.loads(finished.report_path.read_text(encoding="utf-8"))
    timing=summary["execution"]
    assert timing["elapsed_s"]>0
    assert timing["work_units"]["bilinear_valid_cells"]>0
    assert timing["phase_elapsed_s"]["feature_extraction_s"]>0
    assert timing["phase_elapsed_s"]["validation_s"]>=0
    assert timing["environment"]["numpy"]
    assert summary["feature_config"]["table_length_m"]==3
