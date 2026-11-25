"""Validações CLI/GUI E03 sem display X11 e sem inicializar outras GUIs."""
import json
import subprocess
import sys
from pathlib import Path

from solar_iic.e03_cli import main
from solar_iic.e03_experiment import Experiment, save_experiment
from solar_iic.e03_gui import format_preflight


def test_import_gui_does_not_create_root_or_launch_other_interfaces():
    program = ("import tkinter as tk; import solar_iic.e03_gui; "
               "assert tk._default_root is None")
    result = subprocess.run([sys.executable, "-c", program],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cli_audit_reads_project_without_opening_gui(tmp_path, capsys):
    manifest = tmp_path / "data" / "output" / "Areal" / "Areal.manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "dataset_id": "Areal", "source_sha256": "9" * 64,
        "selected_for_analysis": "original", "artifacts": {"original": {}}
    }), encoding="utf-8")
    config = Experiment().with_added_manifest(manifest, tmp_path)
    config_path = tmp_path / "e03_project.json"
    save_experiment(config, config_path)
    rc = main(["--audit", "--experiment", str(config_path),
               "--workspace", str(tmp_path)])
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["datasets"][0]["status"] == "inspected"
    assert result["strategies"]["between"]["eligible"] is False
    assert result["note"].startswith("Apenas triagem")


def test_cli_audit_missing_manifest_is_error(tmp_path, capsys):
    config = Experiment((str(tmp_path / "ghost.manifest.json"),))
    config_path = tmp_path / "plan.json"
    save_experiment(config, config_path)
    assert main(["--audit", "--experiment", str(config_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["datasets"][0]["status"] == "error"


def test_format_readonly_preflight_shows_candidate_status():
    result = {"independent_sources": 1, "datasets": [
        {"manifest": "Areal.manifest.json", "status": "inspected",
         "dataset_id": "Areal", "artifact": "reconstruido", "stages": {
             "e01b": {"state": "candidate_unverified", "candidates": 1}
         }}], "strategies": {"spatial": {"status": "pending_class_and_geometry_audit"}},
         "duplicate_source_datasets": [], "note": "Somente leitura"}
    report = format_preflight(result)
    assert "candidate_unverified" in report
    assert "pending_class_and_geometry_audit" in report
    assert "Somente leitura" in report
