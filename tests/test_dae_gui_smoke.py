"""Teste de fluxo gráfico COLLADA com Tkinter (requer DISPLAY/Xvfb)."""
from __future__ import annotations

import os
import time

import pytest


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Requer Xvfb ou tela gráfica")
def test_dae_gui_end_to_end(tmp_path, monkeypatch):
    from solar_terrain.app import TerrainApp
    import solar_terrain.app as app_module

    path = tmp_path / "smoke.dae"
    path.write_text('''<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_geometries><geometry id="g"><mesh>
<source id="p"><float_array id="a" count="9">0 0 0 1 0 0 0 1 0.2</float_array>
<technique_common><accessor source="#a" count="3" stride="3">
<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
</accessor></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s"><node><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene>
</COLLADA>''', encoding='utf-8')

    monkeypatch.setattr(app_module.filedialog, "askopenfilename", lambda **_: str(path))
    gui_errors=[]
    monkeypatch.setattr(app_module.messagebox,"showerror",
                        lambda *args,**kw:gui_errors.append((args,kw)))
    ui = TerrainApp()
    try:
        ui._choose()
        assert ui.path_var.get() == str(path)
        assert ui.unit_var.get() == "auto"
        assert ui.layer_box.instate(["disabled"])

        def wait(predicate):
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                ui.update()
                if gui_errors:
                    pytest.fail(f"Erro do módulo TIN: {gui_errors}")
                if predicate():
                    return
                time.sleep(.05)
            pytest.fail(f"GUI não concluiu: status={ui.status_var.get()}, "
                        f"ocupado={ui.busy}, pct={ui.progress_percent.get()}")

        ui._inspect()
        wait(lambda: ui.status_var.get().startswith("Inspeção concluída."))
        assert "COLLADA/DAE" in ui.diagnostic.get("1.0", "end")

        ui._import()
        wait(lambda: ui.mesh is not None and not ui.busy)
        assert ui.mesh.n_faces == 1
        assert ui.mesh.metadata["units_internal"] == "m"
        assert ui.progress_percent.get() == 100
        assert "Tempo total:" in ui.status_var.get()
        original = ui.original_mesh
        ui.edge_limit_var.set("2")
        ui._preview_long_edges()
        assert ui.mesh is original
        assert ui.flagged_faces.tolist() == [False]
        ui._apply_long_edges()
        wait(lambda: ui.mesh is not original and not ui.busy)
        assert ui.mesh.n_faces == 1
        assert ui.mesh.metadata["processing_history"][-1]["removed_faces"] == 0
        assert ui.mesh is not original
        ui._restore_original()
        wait(lambda: not ui.busy and ui.mesh is original)
        # Novo filtro XY, inclusive diagnóstico sem alterar a TIN.
        ui._preview_overlaps()
        wait(lambda: not ui.busy and "Auditoria XY" in ui.status_var.get())
        assert ui.mesh is original
        assert ui.flagged_faces.tolist() == [False]
        ui._apply_overlaps("safe")
        wait(lambda: not ui.busy and ui.mesh is not original)
        assert ui.mesh.n_faces == 1
        assert ui.mesh.metadata["processing_history"][-1]["operation"] == "resolve_overlaps_xy"
        ui._deactivate_overlaps()
        wait(lambda: not ui.busy and ui.mesh is original)
        ui.view_var.set("Planta 2D")
        ui._draw()
        image = tmp_path / "terrain_gui.png"
        ui.figure.savefig(image)
        assert image.stat().st_size > 2000
        # A exportação gráfica grava agora a raiz e o manifesto padronizados.
        monkeypatch.setattr(app_module.filedialog, "askdirectory", lambda **_: str(tmp_path))
        ui._save_tin()
        wait(lambda: (tmp_path / "smoke.manifest.json").is_file() and not ui.busy)
        assert (tmp_path / "smoke.original.npz").is_file()
        assert (tmp_path / "terrain_execution_runs.jsonl").is_file()
        import json
        log=json.loads((tmp_path / "terrain_execution_runs.jsonl").read_text(
            encoding="utf-8").splitlines()[-1])
        assert log["schema"] == "terrain_execution/1.0"
        assert log["last_processing_elapsed_s"] > 0
        assert log["operations"][0]["action"] in ("inspect", "import")
        assert log["settings"]["source_file"] == "smoke.dae"
        assert log["environment"]["python"]
        from solar_terrain.dataset import load_dataset
        assert load_dataset(tmp_path / "smoke").n_faces == 1
    finally:
        ui.destroy()


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="Requer Xvfb ou tela gráfica")
def test_gui_auto_repairs_invalid_dxf_before_manifest(tmp_path,monkeypatch):
    """Fluxo real usuário: importar arquivo defeituoso, reparar e exportar."""
    import ezdxf
    from solar_terrain.app import TerrainApp
    import solar_terrain.app as app_module
    # Quadrado com duas faces cruzadas e alturas concorrentes em XY.
    path=tmp_path/"broken.dxf"
    doc=ezdxf.new("R2010")
    ms=doc.modelspace()
    ms.add_3dface([(0,0,0),(10,0,1),(10,10,2)])
    ms.add_3dface([(0,0,0),(10,10,2),(0,10,1)])
    ms.add_3dface([(2,2,10),(8,2,10),(8,8,10)])
    doc.saveas(path)
    monkeypatch.setattr(app_module.filedialog,"askdirectory",lambda **_:str(tmp_path/"results"))
    gui_errors=[]
    monkeypatch.setattr(app_module.messagebox,"showerror",
                        lambda *args,**kw:gui_errors.append((args,kw)))
    ui=TerrainApp()
    try:
        ui.path_var.set(str(path))
        ui.unit_var.set("m")
        ui._import()
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            ui.update()
            if gui_errors:
                pytest.fail(f"Erro do módulo TIN: {gui_errors}")
            if (not ui.busy and ui.mesh is not None and
                  ui.mesh.metadata.get("reconstruction_validation",{}).get("status")=="valid_geometry"):
                break
            time.sleep(.04)
        else:
            import faulthandler
            import sys
            faulthandler.dump_traceback(file=sys.stderr,all_threads=True)
            pytest.fail(
                f"Reconstrução não concluiu: status={ui.status_var.get()}, "
                f"busy={ui.busy}, pct={ui.progress_percent.get()}")
        assert ui.mesh is not ui.original_mesh
        assert ui.mesh.metadata["reconstruction_validation"]["overlap_pairs"]==0
        ui._save_tin()
        target=tmp_path/"results"/"broken.manifest.json"
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            ui.update()
            if not ui.busy and target.exists():
                break
            time.sleep(.04)
        else:
            pytest.fail("GUI não exportou manifesto reparado")
        from solar_terrain.dataset import read_manifest,load_dataset
        assert read_manifest(target)["selected_for_analysis"]=="reconstruido"
        assert load_dataset(target).metadata["reconstruction_validation"]["status"]=="valid_geometry"
    finally:
        ui.destroy()
