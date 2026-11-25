"""Teste real da janela sob Xvfb, pulado quando nao ha display."""
import os
from pathlib import Path

import pytest

from solar_iic.e03_experiment import Experiment


@pytest.mark.skipif(os.name != "nt" and not os.environ.get("DISPLAY"),
                    reason="Teste visual exige servidor X / Xvfb")
def test_window_add_audit_and_collect_without_reprocessing(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import filedialog

    from solar_iic.e03_gui import E03Window

    manifest = tmp_path / "data" / "output" / "Areal" / "Areal.manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"dataset_id":"Areal","source_sha256":"' + "1"*64 +
                        '","selected_for_analysis":"original",'
                        '"artifacts":{"original":{}}}', encoding="utf-8")
    root = tk.Tk()
    try:
        app = E03Window(root, workspace=tmp_path)
        monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kw: (str(manifest),))
        app.add()
        assert len(app._collect().manifests) == 1
        app.variables["random"].set(False)
        app.block.set("30")
        app.buffer.set("12")
        assert app._collect().strategies == ("between", "spatial")
        assert app._collect().spatial.block_size_m == 30
        app.audit()
        report = app.output.get("1.0", "end")
        assert "Areal" in report and "profile_missing" in report
        assert "Triagem concluída" in app.status.get()
        root.update_idletasks()
        app.manifests.selection_set(0)
        app.remove()
        assert not app._collect().manifests
    finally:
        root.destroy()



@pytest.mark.skipif(os.name != "nt" and not os.environ.get("DISPLAY"),
                    reason="Teste de formulário exige Xvfb")
def test_typed_profile_form_and_plan_without_processing(tmp_path):
    from dataclasses import asdict
    import tkinter as tk

    from solar_iic.e03_gui import E03Window
    from solar_iic.e03_profile_gui import ProfileEditor
    from solar_iic.e03_profiles import FIELD_SETS
    from solar_iic.resolution import ResolutionConfig
    from solar_iic.features import FeatureConfig
    from solar_iic.labels import LabelConfig

    root = tk.Tk()
    try:
        gui = E03Window(root, workspace=tmp_path)
        a = {"mode": "fixed", "fixed_h_m": 1.0,
             "config": asdict(ResolutionConfig(.5, 5., .1, .2, .3))}
        b = {"feature_config": FeatureConfig(16., 4.).as_dict()}
        c = {"label_config": LabelConfig(7., 5., max_rmse_m=.1).as_dict()}
        exp = {"e01a": a, "e01b": b, "e02": c}
        editor = ProfileEditor(root, exp, (), gui._apply_profiles)
        assert set(editor.variables) == set(FIELD_SETS)
        assert editor.variables["e01b"]["table_length_m"].get() == "16.0"
        editor.apply()
        assert gui.profile == exp
        assert "validados" in gui.status.get()
    finally:
        root.destroy()
