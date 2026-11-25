"""Teste funcional da interface E01B usando só o manifesto TIN."""
from __future__ import annotations

import os
import sys
import time
import tkinter as tk

import numpy as np
import pytest

pytestmark=pytest.mark.skipif(
    sys.platform!="win32" and not os.getenv("DISPLAY"),
    reason="Requer interface gráfica ou xvfb-run")

from solar_terrain.mesh import TerrainMesh
from solar_terrain.dataset import export_dataset
from solar_iic.resolution import ResolutionConfig
from solar_iic.workflow import RunRequest,run_e01a
from solar_iic.features_gui import FeaturesWindow


def test_gui_manifest_only_autodetects_e01a_and_exports(tmp_path):
    mesh=TerrainMesh(np.array([[0.,0.,0.],[10.,0.,1.],
                               [10.,10.,2.],[0.,10.,1.]]),
                     np.array([[0,1,2],[0,2,3]],dtype=int),
                     metadata={"units_internal":"m",
                               "source_name":"gui_e01b.dxf",
                               "source_sha256":"synthetic"})
    mesh.compute_attributes()
    manifest=export_dataset(
        tmp_path/"data"/"output"/"gui_e01b",mesh,mesh)
    e01a_dir=tmp_path/"data"/"output"/"iic"/"gui_e01b"/"e01a"
    cfg=ResolutionConfig(
        min_h_m=.5,max_h_m=2,max_rmse_m=.5,max_p99_m=.6,
        max_abs_error_m=.8,min_coverage=.3,min_component_coverage=.3,
        sample_count=300,max_cells=500,initial_probes=5,max_evaluations=20)
    generated=run_e01a(
        RunRequest(manifest,e01a_dir,cfg,"fixed",1.),
        render_plots=False)
    assert generated.exit_code==0
    root=tk.Tk()
    root.deiconify()
    try:
        gui=FeaturesWindow(root)
        assert "report" not in gui.vars
        assert "grid" not in gui.vars
        gui.vars["manifest"].set(str(manifest))
        gui._manifest_selected()
        deadline=time.monotonic()+20
        while "Encontrada" not in gui.source_text.get() and time.monotonic()<deadline:
            root.update()
            time.sleep(.03)
        assert "Encontrada" in gui.source_text.get(),gui.source_text.get()
        assert gui.vars["out"].get().endswith("gui_e01b/e01b") or (
            gui.vars["out"].get().replace("\\","/").endswith("gui_e01b/e01b"))
        gui.vars["length"].set("4")
        gui.vars["width"].set("3")
        gui._start()
        deadline=time.monotonic()+45
        while gui.running and time.monotonic()<deadline:
            root.update()
            time.sleep(.05)
        root.update()
        assert not gui.running,gui.status.get()
        assert "E01B concluída" in gui.status.get(),gui.status.get()
        assert gui.progress_pct.get()==100
        assert " s | Base:" in gui.status.get()
        assert (tmp_path/"data"/"output"/"iic"/"gui_e01b"/"e01b"/"latest.json").is_file()
    finally:
        root.destroy()

def test_gui_can_open_e01a_with_manifest_and_refresh(tmp_path,monkeypatch):
    from solar_iic import features_gui
    mesh=TerrainMesh(
        np.array([[0.,0.,0.],[8.,0.,.8],[8.,8.,1.6],[0.,8.,.8]]),
        np.array([[0,1,2],[0,2,3]],dtype=int),
        metadata={"units_internal":"m","source_name":"gui_source.dxf",
                  "source_sha256":"synthetic"})
    mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"data"/"output"/"gui_source",mesh,mesh)
    commands=[]
    class Process:
        def poll(self): return None
        def wait(self): return 0
    def fake_popen(cmd, **kwargs):
        commands.append(cmd)
        return Process()
    monkeypatch.setattr(features_gui.subprocess,"Popen",fake_popen)
    root=tk.Tk()
    try:
        gui=FeaturesWindow(root)
        gui.vars["manifest"].set(str(manifest))
        gui._manifest_selected()
        gui._launch_e01a()
        assert commands
        assert "-m" in commands[0]
        assert "solar_iic.cli" in commands[0]
        assert str(manifest.resolve()) in commands[0]
        assert "--gui" in commands[0]
        deadline=time.monotonic()+10
        while gui.e01a_process is not None and time.monotonic()<deadline:
            root.update()
            time.sleep(.02)
        assert gui.e01a_process is None
        assert "disabled" not in gui.e01a_button.state()
    finally:
        root.destroy()
