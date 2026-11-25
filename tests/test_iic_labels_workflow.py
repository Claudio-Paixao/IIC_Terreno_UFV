"""E02: cadeia real E01A->E01B->E02, hashes, CLI e persistencia."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from solar_terrain.dataset import export_dataset
from solar_terrain.mesh import TerrainMesh
from solar_iic.resolution import ResolutionConfig
from solar_iic.workflow import RunRequest, run_e01a
from solar_iic.features import FeatureConfig
from solar_iic.features_workflow import FeatureRequest, run_e01b
from solar_iic.labels import LabelConfig
from solar_iic.labels_sources import resolve_sources
from solar_iic.labels_workflow import LabelRequest, run_e02
from solar_iic.labels_cli import main as cli_main


def fixture_pipeline(tmp_path):
    mesh = TerrainMesh(
        np.array([[0., 0., 0.], [20., 0., 1.], [20., 20., 2.], [0., 20., 1.]]),
        np.array([[0, 1, 2], [0, 2, 3]], dtype=int),
        metadata={"units_internal": "m", "source_name": "e02_synthetic.dxf",
                  "source_sha256": "e02_synthetic"})
    mesh.compute_attributes()
    folder = tmp_path/"data"/"output"/"e02_synthetic"
    manifest = export_dataset(folder, mesh, mesh)
    root = tmp_path/"data"/"output"/"iic"/"e02_synthetic"
    config = ResolutionConfig(
        min_h_m=.4, max_h_m=2.5, max_rmse_m=.5,
        max_p99_m=.5, max_abs_error_m=.6,
        min_coverage=.25, min_component_coverage=.25,
        sample_count=300, max_cells=3000,
        initial_probes=5, max_evaluations=20)
    e01a = run_e01a(RunRequest(manifest, root/"e01a", config, "fixed", 1.),
                    render_plots=False)
    assert e01a.exit_code == 0
    e01b = run_e01b(FeatureRequest(
        manifest, e01a.report_path, e01a.grid_path, root/"e01b",
        FeatureConfig(table_length_m=4., table_width_m=3.)),
        render_plots=False)
    return manifest, root, e01a, e01b


def test_pipeline_creates_distinct_snapshots_and_e03_dataset(tmp_path):
    manifest, root, e01a, e01b = fixture_pipeline(tmp_path)
    before_a = e01a.grid_path.read_bytes()
    before_b = e01b.maps_path.read_bytes()
    req = LabelRequest(manifest, LabelConfig(10., 10., max_abs_residual_m=.05),
                       tin_validation_candidates=8, tin_validation_grid=7)
    first = run_e02(req, render_plots=False)
    second = run_e02(req, render_plots=False)
    assert first.directory != second.directory
    assert first.directory.parent == root/"e02"/"runs"
    assert first.labels_path.is_file()
    assert first.e03_path.is_file()
    assert first.maps_path.is_file()
    assert first.figure_path is None
    assert e01a.grid_path.read_bytes() == before_a
    assert e01b.maps_path.read_bytes() == before_b
    report = json.loads(first.report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "e02/1.0"
    assert report["counts"]["favorable"] > 0
    assert report["counts"]["not_evaluable"] > 0
    assert report["evaluable_count"] == (report["counts"]["favorable"]
                                         + report["counts"]["unfavorable"])
    assert report["provenance_sha256"]["e01b_maps"]
    assert report["tin_validation"]["selected_candidates"] > 0
    assert report["tin_validation"]["compared_candidates"] > 0
    assert report["tin_validation"]["agreement_fraction"] == pytest.approx(1.)
    assert (first.directory/"e02_tin_validation.csv").is_file()
    assert report["execution"]["elapsed_s"] >= 0
    with first.e03_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == report["evaluable_count"]
    assert rows and "s1_gx_mpm" in rows[0]
    assert "s4_plane_max_abs_residual_m" in rows[0]
    assert {row["label_binary"] for row in rows} <= {"0", "1"}
    with first.labels_path.open(encoding="utf-8-sig", newline="") as stream:
        labeled_rows = list(csv.DictReader(stream))
    assert any(row["status_code"] == "-1" and not row["label_binary"]
               for row in labeled_rows)
    pointer = json.loads((root/"e02"/"latest.json").read_text(encoding="utf-8"))
    assert pointer["relative_run"].endswith(second.directory.name)
    assert first.directory.exists()



def test_clearance_mode_pipeline_exports_and_tin_audits(tmp_path):
    manifest, root, _a, e01b = fixture_pipeline(tmp_path)
    original_report = json.loads(e01b.report_path.read_text(encoding="utf-8"))
    assert original_report["s4_s5_integration_method"] == "clipped_bilinear_gauss2x2_v2"
    cfg = LabelConfig(
        max_longitudinal_pct=100., max_transverse_pct=None,
        max_rmse_m=1., max_abs_residual_m=1.,
        max_transverse_north_pct=0.,max_transverse_south_pct=0.,
        table_tilt_deg=15., north_is_positive_y=True,
        axis_height_m=2.,min_panel_clearance_m=0.)
    result = run_e02(LabelRequest(
        manifest, cfg, tin_validation_candidates=6, tin_validation_grid=9),
        render_plots=False)
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["classification_rule"] == "panel_ground_min_clearance"
    assert report["e01b_integration_method"] == "clipped_bilinear_gauss2x2_v2"
    assert report["panel_projected_width_m"] == pytest.approx(
        3*np.cos(np.radians(15)))
    assert report["counts"]["favorable"] > 0
    assert report["counts"]["violations_panel_relative_north"] == 0
    assert report["counts"]["angle_diagnostic_north_excess"] > 0
    assert report["tin_validation"]["selected_candidates"] > 0
    with result.labels_path.open(encoding="utf-8-sig",newline="") as fh:
        rows=list(csv.DictReader(fh))
    assert "s4_panel_min_clearance_m" in rows[0]
    assert "s4_axis_height_required_no_contact_m" in rows[0]
    with result.e03_path.open(encoding="utf-8-sig",newline="") as fh:
        first=next(csv.DictReader(fh))
    assert "s4_panel_min_clearance_m" in first
    with (result.directory/"e02_tin_validation.csv").open(
            encoding="utf-8-sig",newline="") as fh:
        sample=next(csv.DictReader(fh))
    assert "tin_sample_min_panel_clearance_m" in sample
    assert "e02_bilinear_min_panel_clearance_m" in sample
    from solar_iic.labels_preferences import last_parameters
    last=last_parameters(root/"e02")
    assert last["label_config"]["axis_height_m"] == 2.
    assert last["label_config"]["min_panel_clearance_m"] == 0.


def test_different_thresholds_change_scenarios_not_e01b(tmp_path):
    manifest, root, _a, e01b = fixture_pipeline(tmp_path)
    first = run_e02(LabelRequest(
        manifest, LabelConfig(3., 3., max_rmse_m=.1)), render_plots=False)
    second = run_e02(LabelRequest(
        manifest, LabelConfig(10., 10., max_rmse_m=.1)), render_plots=False)
    a = json.loads(first.report_path.read_text(encoding="utf-8"))
    b = json.loads(second.report_path.read_text(encoding="utf-8"))
    assert a["scenario_id"] != b["scenario_id"]
    assert a["provenance_sha256"]["e01b_maps"] == b["provenance_sha256"]["e01b_maps"]
    assert e01b.maps_path.exists()


def test_rejects_tampered_e01b_and_does_not_update_latest(tmp_path):
    manifest, root, _a, e01b = fixture_pipeline(tmp_path)
    request = LabelRequest(manifest, LabelConfig(5., 5., max_rmse_m=.1))
    baseline = run_e02(request, render_plots=False)
    pointer = (root/"e02"/"latest.json").read_bytes()
    with e01b.maps_path.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="Hash E01B"):
        run_e02(request, render_plots=False)
    assert (root/"e02"/"latest.json").read_bytes() == pointer
    assert baseline.directory.is_dir()


def test_rejects_stale_manifest_and_mixed_e01a(tmp_path):
    manifest, root, a, b = fixture_pipeline(tmp_path)
    other = tmp_path/"altered.manifest.json"
    other.write_text(manifest.read_text(encoding="utf-8")+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifesto|versao"):
        resolve_sources(other, e01b_run=b.directory)
    # Relatorio errado fornecido explicitamente nunca pode substituir o original.
    wrong_report = tmp_path/"wrong_report.json"
    wrong_report.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="E01A"):
        resolve_sources(manifest, e01a_report=wrong_report, e01a_grid=a.grid_path)


def test_cli_no_gui_and_error_codes(tmp_path, capsys):
    manifest, root, _a, _b = fixture_pipeline(tmp_path)
    assert cli_main([
        "--manifest", str(manifest), "--max-longitudinal-pct", "5",
        "--max-transverse-pct", "5", "--max-rmse-m", "0.2",
        "--no-figures"]) == 0
    output = capsys.readouterr().out
    assert "Base E03:" in output
    assert (root/"e02"/"latest.json").is_file()
    with pytest.raises(SystemExit) as error:
        cli_main(["--manifest", str(manifest),
                  "--max-longitudinal-pct", "5",
                  "--max-transverse-pct", "5"])
    assert error.value.code == 2


@pytest.mark.parametrize("terrain", ["Areal", "Serro"])
def test_validated_real_artifacts_when_available(terrain):
    """Nao computa sobre ponteiro Git LFS nem declara validacao inexistente."""
    from pathlib import Path
    folder = Path("data/output")/terrain
    manifest = folder/(terrain+".manifest.json")
    e01b = Path("data/output/iic")/terrain/"e01b"/"latest.json"
    if not manifest.is_file() or not e01b.is_file():
        pytest.skip("E01B real ainda nao esta publicada localmente")
    try:
        sources = resolve_sources(manifest)
    except (ValueError, FileNotFoundError) as exc:
        pytest.fail(f"Fontes E01A/E01B reais inconsistentes: {exc}")
    with np.load(sources.e01b_maps, allow_pickle=False) as maps:
        assert "s4_plane_roughness_rmse_m" in maps.files
    with np.load(sources.e01a_grid, allow_pickle=False) as grid:
        assert "valid_cells" in grid.files
    result = run_e02(
        LabelRequest(manifest, LabelConfig(100., 100., max_abs_residual_m=10.)),
        render_plots=False)
    summary = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert summary["evaluable_count"] > 0




def test_cli_directional_rules_and_visible_elapsed(tmp_path, capsys):
    manifest, root, _a, _b = fixture_pipeline(tmp_path)
    args = [
        "--manifest", str(manifest),
        "--max-longitudinal-pct", "100",
        "--max-transverse-north-pct", "30",
        "--max-transverse-south-pct", "30",
        "--table-tilt-deg", "15",
        "--max-rmse-m", "1",
        "--no-figures",
    ]
    with pytest.raises(SystemExit) as rejected:
        cli_main(args)  # norte da grade ainda nao confirmado
    assert rejected.value.code == 2
    assert cli_main(args + ["--confirm-y-north"]) == 0
    captured = capsys.readouterr().out
    assert "Tempo de execucao E02:" in captured
    assert (root/"e02"/"latest.json").is_file()
    from solar_iic.labels_preferences import last_parameters
    assert last_parameters(root/"e02")["label_config"]["table_tilt_deg"] == 15.

def test_directional_run_exports_information_and_recovers_last_settings(tmp_path):
    from solar_iic.labels_preferences import last_parameters
    manifest, root, _a, _b = fixture_pipeline(tmp_path)
    cfg = LabelConfig(
        max_longitudinal_pct=8., max_transverse_pct=None,
        max_rmse_m=.5, max_abs_residual_m=.4,
        max_transverse_north_pct=28., max_transverse_south_pct=16.,
        table_tilt_deg=12., north_is_positive_y=True)
    request = LabelRequest(manifest, cfg, tin_validation_candidates=4)
    output = run_e02(request, render_plots=False)
    report = json.loads(output.report_path.read_text(encoding="utf-8"))
    assert report["classification_rule"] == "directional_panel_relative"
    assert report["execution"]["elapsed_s"] >= 0
    with output.labels_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert "s4_local_max_longitudinal_pct" in rows[0]
    assert "s4_local_max_transverse_pct" in rows[0]
    assert "s4_local_max_north_rise_pct" in rows[0]
    assert "s4_local_max_south_rise_pct" in rows[0]
    assert "s4_table_relative_north_angle_deg" in rows[0]
    with output.e03_path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert "s4_local_max_longitudinal_pct" in row
    assert "s4_local_max_transverse_pct" in row
    assert "s4_local_max_north_rise_pct" in row
    assert "s4_local_max_south_rise_pct" in row
    assert "s4_table_relative_north_angle_deg" in row
    loaded = last_parameters(root / "e02")
    assert loaded is not None
    assert loaded["label_config"]["table_tilt_deg"] == 12.
    assert loaded["label_config"]["max_transverse_north_pct"] == 28.
    assert loaded["label_config"]["max_transverse_south_pct"] == 16.
    assert loaded["label_config"]["north_is_positive_y"] is True
    assert loaded["tin_validation_request"]["candidates"] == 4

    # Parametros sao restaurados somente de snapshots concluidos e com hash.
    config_path = output.directory / "e02_configuration.json"
    config_path.write_text("{}", encoding="utf-8")
    assert last_parameters(root / "e02") is None


def test_gui_recovers_previous_values_and_preserves_edits(tmp_path):
    import tkinter as tk
    from solar_iic.labels_gui import LabelsWindow
    manifest, root, _a, _b = fixture_pipeline(tmp_path)
    config = LabelConfig(
        7., None, max_rmse_m=.3, max_abs_residual_m=.8,
        max_transverse_north_pct=22., max_transverse_south_pct=35.,
        table_tilt_deg=15., north_is_positive_y=True,
        axis_height_m=2.1, min_panel_clearance_m=.12)
    run_e02(LabelRequest(manifest, config), render_plots=False)
    try:
        root_tk = tk.Tk()
    except tk.TclError:
        pytest.skip("Servidor grafico nao disponivel")
    try:
        win = LabelsWindow(root_tk)
        win.vars["out"].set(str(root / "e02"))
        win._restore_previous(str(manifest))
        assert float(win.vars["long"].get()) == 7.
        assert float(win.vars["north"].get()) == 22.
        assert float(win.vars["south"].get()) == 35.
        assert float(win.vars["tilt"].get()) == 15.
        assert float(win.vars["axis"].get()) == 2.1
        assert float(win.vars["clearance"].get()) == .12
        assert win.vars["confirm_north"].get() is True
        win.vars["north"].set("40")
        win._restore_previous(str(manifest))
        assert win.vars["north"].get() == "40"
    finally:
        root_tk.destroy()

def test_gui_smoke_without_starting_worker():
    import tkinter as tk
    from solar_iic.labels_gui import LabelsWindow
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Servidor grafico nao disponivel")
    try:
        window = LabelsWindow(root)
        root.update_idletasks()
        assert not window.running
        assert not window.vars["long"].get()
        assert not window.vars["cross"].get()
    finally:
        root.destroy()
