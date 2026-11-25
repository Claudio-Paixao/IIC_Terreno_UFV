"""Regressoes da interface E03: acesso a arquivos, geometria e feedback de cache."""
from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from solar_iic.e03_profiles import FIELD_SETS
from solar_iic.e03_ui import PROFILE_HELP, STRATEGY_HELP, VALIDATION_HELP


def test_all_technical_fields_have_specific_help():
    for stage, fields in FIELD_SETS.items():
        assert set(PROFILE_HELP[stage]) == {p.key for p in fields}
        assert all(len(PROFILE_HELP[stage][p.key]) >= 35 for p in fields)
    assert set(STRATEGY_HELP) == {"between", "spatial", "grown", "random"}
    assert set(VALIDATION_HELP) == {
        "block", "buffer", "folds", "seed", "orientation", "block_width",
        "block_height", "region_fraction", "repeats", "region_area",
    }


display_required = pytest.mark.skipif(
    os.name != "nt" and not os.environ.get("DISPLAY"),
    reason="Teste de interface requer display ou Xvfb",
)


@display_required
def test_project_import_from_any_directory_preserves_terrains(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from solar_iic.e03_experiment import Experiment, save_experiment
    from solar_iic.e03_profile_gui import ProfileEditor
    from solar_iic.features import FeatureConfig
    from solar_iic.labels import LabelConfig
    from solar_iic.resolution import ResolutionConfig

    profile = {
        "e01a": {"mode": "fixed", "fixed_h_m": 1.,
                 "config": asdict(ResolutionConfig(.5, 5., .1, .2, .3))},
        "e01b": {"feature_config": FeatureConfig(16., 4.).as_dict()},
        "e02": {"label_config": LabelConfig(7., 5., max_rmse_m=.1).as_dict()},
    }
    other = tmp_path / "outro_projeto" / "config"
    other.mkdir(parents=True)
    source = other / "previous.json"
    save_experiment(Experiment(manifests=("nao_importar.manifest.json",),
                               stage_profiles=profile), source)
    root = tk.Tk()
    applied = []
    try:
        editor = ProfileEditor(root, {}, (tmp_path / "terreno.manifest.json",),
                               applied.append, workspace=tmp_path)
        seen = {}
        def choose(**kwargs):
            seen.update(kwargs)
            return str(source)
        monkeypatch.setattr(filedialog, "askopenfilename", choose)
        monkeypatch.setattr(messagebox, "showinfo", lambda *a, **kw: None)
        editor.import_project()
        assert seen["initialdir"] == str(tmp_path)
        assert editor.variables["e01b"]["table_length_m"].get() == "16.0"
        assert editor.variables["e01a"]["mode"].get() == "fixed"
        editor.apply()
        assert applied == [profile]
    finally:
        root.destroy()


@display_required
def test_history_picker_is_bounded_and_footer_exists(tmp_path):
    import tkinter as tk
    from tkinter import ttk
    from solar_iic.e03_profile_gui import ProfileEditor

    root = tk.Tk()
    try:
        manifests = tuple(tmp_path / ("terribly_long_dataset_" * 9 + str(i))
                          for i in range(7))
        editor = ProfileEditor(root, {}, manifests, lambda _: None,
                               workspace=tmp_path)
        editor.load_existing()
        picker = editor._reference_list.winfo_toplevel()
        picker.update_idletasks()
        assert picker.winfo_width() <= picker.winfo_screenwidth()
        assert picker.winfo_height() <= picker.winfo_screenheight()
        assert editor._reference_list.size() == len(manifests)
        assert any(isinstance(w, ttk.Button) and w.cget("text") == "Importar"
                   for w in picker.winfo_children()[0].winfo_children()[-1].winfo_children())
        picker.destroy()
    finally:
        root.destroy()


@display_required
def test_main_window_has_help_scrolling_and_cache_feedback(tmp_path, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox
    import solar_iic.e03_gui as module

    root = tk.Tk()
    try:
        gui = module.E03Window(root, workspace=tmp_path)
        root.update_idletasks()
        assert gui.form_scroller.canvas.winfo_exists()
        assert len(gui.help_buttons) == 10
        assert root.winfo_width() <= root.winfo_screenwidth()
        assert root.winfo_height() <= root.winfo_screenheight()
        plan = SimpleNamespace(
            terrains=(SimpleNamespace(dataset_id="Areal",
                                      actions=("reuse", "reuse", "reuse")),),
            profiles={}, as_dict=lambda: {"plan": "same"},
        )
        gui.current_plan = plan
        monkeypatch.setattr(module, "plan_processing", lambda *_args: plan)
        seen = []
        monkeypatch.setattr(messagebox, "showinfo",
                            lambda title, message, **kwargs: seen.append((title, message)))
        monkeypatch.setattr(module, "execute_processing",
                            lambda *_args, **_kwargs: pytest.fail("must reuse cache"))
        gui.run()
        assert "reaproveitados" in gui.status.get()
        assert "E01A=REUTILIZADO" in gui.output.get("1.0", "end")
        assert seen and "Nenhum processamento necessário" in seen[0][1]
    finally:
        root.destroy()


@display_required
def test_help_button_creates_readable_scrollable_window(tmp_path):
    import tkinter as tk
    from solar_iic.e03_gui import E03Window

    root = tk.Tk()
    try:
        gui = E03Window(root, workspace=tmp_path)
        gui.help_buttons["orientation"].invoke()
        dialogs = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
        assert len(dialogs) == 1
        assert "Orientação B1" in dialogs[0].title()
        dialogs[0].destroy()
    finally:
        root.destroy()
