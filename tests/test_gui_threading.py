"""Testes de isolamento entre o worker DXF e as variáveis Tkinter.

Usam dublês de GUI para rodar no CI sem servidor gráfico.
"""
from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import pytest

from solar_terrain import app


class MainThreadVariable:
    """Simula uma StringVar que só pode ser lida na thread principal."""

    def __init__(self, value):
        self.value = value
        self.main_thread = threading.get_ident()

    def get(self):
        assert threading.get_ident() == self.main_thread, (
            "Uma variável Tkinter foi lida pela thread de trabalho"
        )
        return self.value

    def set(self, value):
        assert threading.get_ident() == self.main_thread
        self.value = value


class MainThreadUI:
    """Detecta consultas ao objeto da GUI feitas pela thread de trabalho."""

    def __init__(self):
        self.main_thread = threading.get_ident()
        self.busy = False
        self.events = queue.Queue()
        self.status_var = MainThreadVariable("Pronto")

    def __getattribute__(self, name):
        if name == "events" and threading.get_ident() != object.__getattribute__(
            self, "main_thread"
        ):
            raise AssertionError("Worker acessou a fila pelo objeto Tkinter")
        return object.__getattribute__(self, name)


@pytest.mark.parametrize("fail", [False, True])
def test_background_uses_queue_without_accessing_gui_from_worker(fail):
    gui = MainThreadUI()

    def work():
        if fail:
            raise ValueError("Falha de teste")
        return 123

    app.TerrainApp._background(gui, "import", work)
    action, result, exc = gui.events.get(timeout=5)
    assert gui.busy is True
    assert gui.status_var.get() == "Processando topografia…"
    assert action == "import"
    if fail:
        assert result is None
        assert isinstance(exc, ValueError)
        assert str(exc) == "Falha de teste"
    else:
        assert result == 123
        assert exc is None


def test_import_reads_all_tk_variables_before_worker(monkeypatch):
    calls = []
    monkeypatch.setattr(
        app,
        "import_dxf",
        lambda path, *, units, layer, crs: calls.append((path, units, layer, crs)),
    )
    background_tasks = []
    gui = SimpleNamespace(
        path_var=MainThreadVariable("  levantamento.dxf  "),
        layer_var=MainThreadVariable("TIN"),
        unit_var=MainThreadVariable("m"),
        crs_var=MainThreadVariable("  EPSG:31983  "),
        _background=lambda action, fn: background_tasks.append((action, fn)),
    )

    app.TerrainApp._import(gui)
    assert len(background_tasks) == 1
    action, worker = background_tasks[0]
    assert action == "import"
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert calls == [("levantamento.dxf", "m", "TIN", "EPSG:31983")]


def test_import_all_layers_and_empty_crs(monkeypatch):
    captured = []
    monkeypatch.setattr(
        app,
        "import_dxf",
        lambda path, *, units, layer, crs: captured.append((units, layer, crs)),
    )
    tasks = []
    gui = SimpleNamespace(
        path_var=MainThreadVariable("levantamento.dxf"),
        layer_var=MainThreadVariable("(todas)"),
        unit_var=MainThreadVariable("auto"),
        crs_var=MainThreadVariable(""),
        _background=lambda action, fn: tasks.append(fn),
    )
    app.TerrainApp._import(gui)
    worker = threading.Thread(target=tasks[0])
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert captured == [("auto", None, None)]
