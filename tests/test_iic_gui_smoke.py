"""Smoke real da interface Tk: executado com xvfb-run no GitHub Actions."""
import time
import os
import sys
import tkinter as tk
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32" and not os.getenv("DISPLAY"),
                                reason="Requer display ou xvfb-run")

import numpy as np

from solar_terrain.mesh import TerrainMesh
from solar_terrain.dataset import export_dataset
from solar_iic.gui import IICWindow


def _pump(root, gui, max_wait=18.0):
    deadline = time.monotonic() + max_wait
    while gui.running and time.monotonic() < deadline:
        root.update()
        time.sleep(.025)
    root.update()
    if gui.running:
        import faulthandler
        print("GUI status no timeout:", gui.status.get(), file=sys.stderr, flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    assert not gui.running, "A GUI não concluiu o processamento em tempo hábil"


def test_gui_reprocess_and_refresh(tmp_path):
    vertices=np.array([[0,0,0],[10,0,1],[10,10,2],[0,10,1]],float)
    mesh=TerrainMesh(vertices,np.array([[0,1,2],[0,2,3]],int),
       metadata={"source_name":"sintetico.dxf","source_sha256":"fake", "units_internal":"m"})
    mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"tin",mesh,mesh)
    root=tk.Tk()
    root.deiconify()
    try:
        gui=IICWindow(root)
        gui.vars["manifest"].set(str(manifest))
        gui.vars["out"].set(str(tmp_path/"results"))
        gui.vars["mode"].set("Fixo — validar um h escolhido")
        gui.vars["coverage"].set("0.3")
        gui.vars["component_coverage"].set("0.3")
        gui.vars["samples"].set("300")
        gui.vars["h"].set("1.0")
        gui.run()
        _pump(root,gui)
        assert gui.tree.get_children()
        assert "h=1.00000" in gui.summary.get()
        assert gui.progress_pct.get()==100
        assert "tempo de processamento" in gui.status.get()
        assert (tmp_path/"results"/"e01a_comparison.png").exists()
        gui.vars["h"].set("0.5")
        gui.run()
        _pump(root,gui)
        assert "h=0.50000" in gui.summary.get()
        assert len(gui.tree.get_children())==1
    finally:
        root.destroy()


def test_gui_recovers_last_valid_per_mode_without_reprocessing(tmp_path):
    from solar_iic.resolution import ResolutionConfig
    from solar_iic.workflow import RunRequest, run_e01a
    from solar_iic.gui import MODE_LABELS

    vertices=np.array([[0,0,0],[10,0,1],[10,10,2],[0,10,1]],float)
    mesh=TerrainMesh(vertices,np.array([[0,1,2],[0,2,3]],int),
        metadata={"source_name":"synthetic.dae","source_sha256":"synthetic",
                  "units_internal":"m"})
    mesh.compute_attributes()
    manifest=export_dataset(tmp_path/"TIN",mesh,mesh)
    out=tmp_path/"iic"
    cfg=ResolutionConfig(min_h_m=.5,max_h_m=2.,
         max_rmse_m=.5,max_p99_m=.6,max_abs_error_m=.8,
         min_coverage=.3,min_component_coverage=.3,max_cells=36,
         sample_count=300,seed=2026,initial_probes=6,
         max_evaluations=30,h_precision_m=.1)
    first=run_e01a(RunRequest(manifest,out,cfg,"budget"))
    second=run_e01a(RunRequest(manifest,out,cfg,"fixed",2.0))
    assert first.exit_code==0 and second.exit_code==0
    root=tk.Tk()
    root.deiconify()
    try:
        gui=IICWindow(root)
        gui.manual_out=True
        gui.vars["out"].set(str(out))
        gui.vars["manifest"].set(str(manifest))
        gui._manifest_selected()
        assert not gui.running
        assert MODE_LABELS[gui.vars["mode"].get()]=="fixed"
        assert "h=2.00000" in gui.summary.get()
        assert gui.field_inputs["h"].cget("state")=="normal"
        assert gui.field_inputs["min_h"].cget("state")=="disabled"
        budget_label=next(x for x,y in MODE_LABELS.items() if y=="budget")
        gui.vars["mode"].set(budget_label)
        root.update()
        assert MODE_LABELS[gui.vars["mode"].get()]=="budget"
        assert gui.field_inputs["h"].cget("state")=="disabled"
        assert gui.field_inputs["cells"].cget("state")=="normal"
        assert "h=" in gui.summary.get() and "budget" in gui.summary.get()
        assert len(gui.tree.get_children())==1
    finally:
        root.destroy()
