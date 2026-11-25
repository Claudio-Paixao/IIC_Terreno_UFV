"""Editor grafico E03 para os parametros efetivos dos modulos precedentes."""
from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .e03_experiment import load_experiment
from .e03_profiles import (
    FIELD_SETS, build_profile, profile_values, profiles_from_history,
)
from .e03_ui import PROFILE_HELP, ScrollableFrame, fit_window, show_help


class ProfileEditor(tk.Toplevel):
    def __init__(self, parent: tk.Misc, profiles: dict, manifests: tuple[Path, ...],
                 on_apply, workspace: Path | str = "."):
        super().__init__(parent)
        self.title("E03 — Parâmetros comuns E01A / E01B / E02")
        fit_window(self, 1110, 750)
        self.transient(parent)
        self._on_apply = on_apply
        self._manifest_paths = manifests
        self._workspace = Path(workspace).resolve()
        self.variables: dict[str, dict[str, tk.Variable]] = {}

        shell = ttk.Frame(self, padding=12)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="Defina uma configuração única para todos os terrenos.",
                  font=("TkDefaultFont", 12, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Label(shell, text="Limites de engenharia ausentes não serão presumidos. "
                  "Use ? para consultar cada parâmetro; confira os valores importados.",
                  wraplength=1000).pack(anchor="w", pady=(0, 10))
        tabs = ttk.Notebook(shell)
        tabs.pack(fill="both", expand=True)
        for stage, title in (("e01a", "E01A — Grade"),
                             ("e01b", "E01B — Mesa e atributos"),
                             ("e02", "E02 — Critérios geométricos")):
            scroll = ScrollableFrame(tabs, padding=8)
            tabs.add(scroll, text=title)
            tab = scroll.body
            self.variables[stage] = {}
            values = profile_values(profiles, stage)
            for i, param in enumerate(FIELD_SETS[stage]):
                col = (i % 2) * 3
                row = i // 2
                ttk.Label(tab, text=param.label, wraplength=225).grid(
                    row=row, column=col, sticky="w", padx=(4, 3), pady=9)
                initial = values.get(param.key)
                if param.kind == "bool":
                    var = tk.BooleanVar(value=bool(initial))
                    ttk.Checkbutton(tab, variable=var).grid(
                        row=row, column=col+1, sticky="w", padx=3)
                elif stage == "e01a" and param.key == "mode":
                    var = tk.StringVar(value=str(initial or "fixed"))
                    ttk.Combobox(tab, textvariable=var, state="readonly",
                                 values=("fixed", "auto", "budget"), width=13).grid(
                        row=row, column=col+1, sticky="w", padx=3)
                else:
                    var = tk.StringVar(value="" if initial is None else str(initial))
                    ttk.Entry(tab, textvariable=var, width=17).grid(
                        row=row, column=col+1, sticky="w", padx=3)
                ttk.Button(tab, text="?", width=2, takefocus=True,
                           command=lambda s=stage, p=param:
                               show_help(self, p.label, PROFILE_HELP[s][p.key])).grid(
                    row=row, column=col+2, sticky="w", padx=(3, 18))
                self.variables[stage][param.key] = var
            tab.columnconfigure(1, weight=1)
            tab.columnconfigure(4, weight=1)

        ttk.Label(shell,
                  text="E01B: preencha S3 em células OU metros. "
                  "E02: confirme +Y como norte ao utilizar critérios direcionais.",
                  wraplength=1000).pack(anchor="w", pady=(8, 6))
        # Rodape fora do Notebook: os botoes permanecem visiveis mesmo
        # quando a aba do formulario precisa de rolagem vertical/horizontal.
        foot = ttk.Frame(shell)
        foot.pack(fill="x")
        ttk.Button(foot, text="Importar projeto JSON…",
                   command=self.import_project).pack(side="left", padx=(0, 5))
        ttk.Button(foot, text="Recuperar última execução…",
                   command=self.load_existing).pack(side="left")
        ttk.Button(foot, text="Cancelar", command=self.destroy).pack(side="right", padx=5)
        ttk.Button(foot, text="Validar e aplicar", command=self.apply).pack(
            side="right", padx=5)

    def _put(self, profiles: dict) -> None:
        for stage in FIELD_SETS:
            content = profile_values(profiles, stage)
            for name, var in self.variables[stage].items():
                value = content[name]
                var.set(value if isinstance(var, tk.BooleanVar)
                        else "" if value is None else str(value))

    def import_project(self) -> None:
        """Importa apenas os perfis; nao troca os manifestos do projeto ativo."""
        default_dir = self._workspace / "config" / "e03"
        if not default_dir.is_dir():
            default_dir = self._workspace
        filename = filedialog.askopenfilename(
            parent=self, title="Importar parâmetros de projeto E03",
            initialdir=str(default_dir),
            filetypes=[("Configurações E03", "*.json"), ("Todos os arquivos", "*.*")])
        if not filename:
            return
        try:
            experiment = load_experiment(filename)
            stages = list(experiment.stage_profiles)
            if not stages:
                raise ValueError("Este arquivo não contém perfis E01A/E01B/E02. "
                                 "Escolha um projeto E03 com stage_profiles preenchido.")
            for stage in stages:
                if stage not in FIELD_SETS:
                    raise ValueError(f"Perfil desconhecido no arquivo: {stage}")
            # Importacao parcial preserva os demais perfis ja exibidos.
            for stage in stages:
                values = profile_values(dict(experiment.stage_profiles), stage)
                for name, var in self.variables[stage].items():
                    value = values[name]
                    var.set(value if isinstance(var, tk.BooleanVar)
                            else "" if value is None else str(value))
            messagebox.showinfo(
                "Parâmetros importados",
                "Arquivo: " + str(filename) + "\n"
                + "Etapas: " + ", ".join(stage.upper() for stage in stages)
                + "\nSomente os parâmetros foram importados; os terrenos não foram alterados. "
                "Revise e clique em Validar e aplicar.",
                parent=self)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            messagebox.showerror("Importar parâmetros", str(exc), parent=self)

    def load_existing(self) -> None:
        """Recupera o ultimo registro da origem escolhida, quando disponivel."""
        if not self._manifest_paths:
            messagebox.showwarning("Importar parâmetros",
                                   "Selecione um manifesto ou use Importar projeto JSON.",
                                   parent=self)
            return
        if len(self._manifest_paths) == 1:
            self._import(self._manifest_paths[0])
            return
        picker = tk.Toplevel(self)
        picker.title("Selecionar terreno de referência")
        fit_window(picker, 900, 345)
        picker.transient(self)
        shell = ttk.Frame(picker, padding=12)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell,
                  text="Escolha o manifesto do qual recuperar a última execução. "
                       "Os outros terrenos não serão consultados.",
                  wraplength=800).pack(anchor="w", pady=(0, 9))
        listing = ttk.Frame(shell)
        listing.pack(fill="both", expand=True)
        listing.rowconfigure(0, weight=1)
        listing.columnconfigure(0, weight=1)
        names = [str(p) for p in self._manifest_paths]
        self._reference_list = tk.Listbox(listing, selectmode=tk.BROWSE,
                                          exportselection=False, height=6)
        for value in names:
            self._reference_list.insert("end", value)
        self._reference_list.selection_set(0)
        self._reference_list.grid(row=0, column=0, sticky="nsew")
        scroll_y = ttk.Scrollbar(listing, orient="vertical",
                                command=self._reference_list.yview)
        scroll_x = ttk.Scrollbar(listing, orient="horizontal",
                                command=self._reference_list.xview)
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        self._reference_list.configure(yscrollcommand=scroll_y.set,
                                       xscrollcommand=scroll_x.set)
        buttons = ttk.Frame(shell)
        buttons.pack(fill="x", pady=(9, 0))

        def confirm() -> None:
            selection = self._reference_list.curselection()
            if not selection:
                messagebox.showwarning("Selecionar terreno",
                                       "Selecione um manifesto.", parent=picker)
                return
            chosen = Path(names[selection[0]])
            picker.destroy()
            self._import(chosen)

        ttk.Button(buttons, text="Cancelar", command=picker.destroy).pack(side="right")
        ttk.Button(buttons, text="Importar", command=confirm).pack(
            side="right", padx=(0, 8))
        # O dialogo nao toma grab antes de ficar visivel (falharia em alguns WMs).
        picker.focus_set()

    def _import(self, path: Path) -> None:
        try:
            found = profiles_from_history(path)
            if not found:
                raise FileNotFoundError("Nenhum relatório de execução anterior localizado.")
            for stage in found:
                content = profile_values(found, stage)
                for key, var in self.variables[stage].items():
                    value = content[key]
                    var.set(value if isinstance(var, tk.BooleanVar)
                            else "" if value is None else str(value))
            messagebox.showinfo("Parâmetros recuperados",
                                "Etapas encontradas: " + ", ".join(
                                    stage.upper() for stage in found)
                                + ". Confira os valores e valide antes de processar.",
                                parent=self)
        except (ValueError, OSError, TypeError) as exc:
            messagebox.showerror("Importar parâmetros", str(exc), parent=self)

    def apply(self) -> None:
        try:
            profiles = {}
            for stage in FIELD_SETS:
                values = {key: variable.get()
                          for key, variable in self.variables[stage].items()}
                profiles[stage] = build_profile(stage, values)
            self._on_apply(profiles)
            self.destroy()
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Parâmetros incompatíveis", str(exc), parent=self)
