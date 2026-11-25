"""Interface E03: parametros, plano, cache e processamento seletivo.

Nenhuma interface E01A/E01B/E02 e aberta; chamadas numericas ficam em thread
trabalhadora e somente a thread Tk recebe atualizacoes da interface.
"""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .e03_experiment import Experiment, SpatialSettings, load_experiment, save_experiment
from .e03_preflight import inspect
from .e03_pipeline import plan_processing, execute_processing
from .e03_validation import load_samples, diagnose_partitions
from .e03_learning import load_learning_base
from .e03_protocols import create_protocols
from .e03_runs import prepare_run
from .e03_profiles import normalize_profiles
from .e03_profile_gui import ProfileEditor
from .e03_ui import (ScrollableFrame, STRATEGY_HELP, VALIDATION_HELP,
                     fit_window, show_help)


def format_preflight(result: dict) -> str:
    lines = [f"Fontes topograficas distintas por hash: {result['independent_sources']} "
             "(independencia espacial ainda nao confirmada)"]
    for record in result["datasets"]:
        lines.append("")
        lines.append(f"Manifesto: {record['manifest']}")
        if record["status"] != "inspected":
            lines.append(f"  ERRO: {record.get('error', 'indeterminado')}")
            continue
        lines.append(f"  Terreno: {record['dataset_id']} | TIN: {record['artifact']}")
        for stage, state in record["stages"].items():
            lines.append(f"  {stage.upper()}: {state['state']} "
                         f"(candidatos: {state['candidates']})")
    lines.append("\nEstratégias solicitadas:")
    for name, state in result["strategies"].items():
        lines.append(f"  {name}: {state['status']}")
    if result["duplicate_source_datasets"]:
        lines.append(f"Fontes duplicadas: {', '.join(result['duplicate_source_datasets'])}")
    lines.append("\n" + result["note"])
    return "\n".join(lines)


class E03Window:
    def __init__(self, root: tk.Tk, *, initial: Experiment | None = None,
                 workspace: Path | str = "."):
        self.root = root
        self.workspace = Path(workspace).resolve()
        self.experiment = initial or Experiment()
        self.profile = dict(self.experiment.stage_profiles)
        self.current_plan = None
        self.worker_events = queue.Queue()
        self._busy = False
        self._worker_started = 0.
        root.title("IIC E03 — Gerenciador de experimentos")
        fit_window(root, 1040, 860)
        self.variables = {
            name: tk.BooleanVar(value=name in self.experiment.strategies)
            for name in ("between", "spatial", "grown", "random")
        }
        self.block = tk.StringVar()
        self.buffer = tk.StringVar()
        self.folds = tk.StringVar()
        self.seed = tk.StringVar()
        self.orientation = tk.StringVar()
        self.block_width = tk.StringVar()
        self.block_height = tk.StringVar()
        self.region_fraction = tk.StringVar()
        self.region_area = tk.StringVar()
        self.repeats = tk.StringVar()
        self.status = tk.StringVar(value="Configure parâmetros, verifique o plano e execute somente o necessário.")
        self._build()
        self._load_values(self.experiment)

    def _build(self) -> None:
        # Acao, feedback e resultados sao fixos; os formularios rolam
        # independentemente do painel de resultados (que tem scrollbar propria).
        foot = ttk.Frame(self.root, padding=(12, 5, 12, 8))
        foot.pack(side="bottom", fill="x")
        commands = ttk.Frame(foot)
        commands.pack(fill="x", pady=(5, 6))
        actions = (
            ("Pré-auditar", self.audit),
            ("Verificar cache / Plano", self.plan),
            ("Executar processamento", self.run),
            ("Avaliar partições", self.splits),
            ("Gerar base / partições", self.prepare),
            ("Treinar / comparar modelos…", self.train_models),
        )
        for i, (caption, callback) in enumerate(actions):
            widget = ttk.Button(commands, text=caption, command=callback)
            widget.grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 6), pady=2)
            if i == 1:
                self.plan_button = widget
            elif i == 2:
                self.run_button = widget
            elif i == 3:
                self.splits_button = widget
            elif i == 4:
                self.prepare_button = widget
            elif i == 5:
                self.training_button = widget
        ttk.Label(foot, textvariable=self.status, wraplength=920).pack(
            anchor="w", pady=(3, 4))
        self.output = scrolledtext.ScrolledText(foot, height=9, wrap="word",
                                               state="disabled")
        self.output.pack(fill="x", pady=(2, 0))
        ttk.Label(foot, text="A preparação audita P1/P2/P3; o treinamento E03.5 utiliza "
                  "o snapshot resultante, sem modificar as partições.",
                  foreground="#666666", wraplength=920).pack(
            anchor="w", pady=(5, 0))

        scroller = ScrollableFrame(self.root, padding=14)
        scroller.pack(side="top", fill="both", expand=True)
        self.form_scroller = scroller
        main = scroller.body
        ttk.Label(main, text="E03 | Preparação e validação dos experimentos",
                  font=("TkDefaultFont", 13, "bold")).pack(anchor="w", pady=(0, 10))
        ttk.Label(main, text="1. Manifestos topográficos selecionados").pack(anchor="w")
        group = ttk.Frame(main)
        group.pack(fill="x", pady=(4, 10))
        listing = ttk.Frame(group)
        listing.pack(side="left", fill="both", expand=True)
        listing.rowconfigure(0, weight=1)
        listing.columnconfigure(0, weight=1)
        self.manifests = tk.Listbox(listing, height=5, selectmode=tk.EXTENDED,
                                    exportselection=False)
        self.manifests.grid(row=0, column=0, sticky="nsew")
        scroll_y = ttk.Scrollbar(listing, orient="vertical", command=self.manifests.yview)
        scroll_x = ttk.Scrollbar(listing, orient="horizontal", command=self.manifests.xview)
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")
        self.manifests.configure(yscrollcommand=scroll_y.set,
                                 xscrollcommand=scroll_x.set)
        actions_frame = ttk.Frame(group, padding=(9, 0))
        actions_frame.pack(side="left", fill="y")
        ttk.Button(actions_frame, text="Adicionar…", command=self.add).pack(
            fill="x", pady=2)
        ttk.Button(actions_frame, text="Remover", command=self.remove).pack(
            fill="x", pady=2)
        ttk.Button(actions_frame, text="Abrir projeto…", command=self.load).pack(
            fill="x", pady=2)
        ttk.Button(actions_frame, text="Salvar projeto…", command=self.save).pack(
            fill="x", pady=2)
        ttk.Button(actions_frame, text="Perfil E01A/B/E02…",
                   command=self.edit_profile).pack(fill="x", pady=2)

        ttk.Label(main, text="2. Estratégias de validação").pack(anchor="w")
        validation = ttk.Frame(main)
        validation.pack(fill="x", pady=5)
        for key, desc in (("between", "Between — separar levantamentos completos"),
                          ("spatial", "B1 — blocos/faixas regulares com buffer"),
                          ("grown", "B2 — crescimento de regiões (repetições, não K-fold)"),
                          ("random", "Random — comparação metodológica, não avaliação principal")):
            line = ttk.Frame(validation)
            line.pack(fill="x")
            ttk.Checkbutton(line, text=desc, variable=self.variables[key]).pack(
                side="left", anchor="w")
            title, description = STRATEGY_HELP[key]
            ttk.Button(line, text="?", width=2,
                       command=lambda t=title, d=description:
                           show_help(self.root, t, d)).pack(side="left", padx=(8, 0))

        parameters = ttk.LabelFrame(main, text="Configuração da validação espacial")
        parameters.pack(fill="x", pady=8)
        parameters.columnconfigure(1, weight=1)
        parameters.columnconfigure(4, weight=1)
        fields = (
            ("Bloco (m)", "block", self.block),
            ("Buffer (m)", "buffer", self.buffer),
            ("Partições", "folds", self.folds),
            ("Semente", "seed", self.seed),
            ("Orientação B1", "orientation", self.orientation),
            ("Bloco X (m)", "block_width", self.block_width),
            ("Bloco Y (m)", "block_height", self.block_height),
            ("Fração B2", "region_fraction", self.region_fraction),
            ("Repetições B2", "repeats", self.repeats),
            ("Área B2 (m²)", "region_area", self.region_area),
        )
        self.help_buttons = {}
        for i, (caption, key, variable) in enumerate(fields):
            row, column = i // 2, (i % 2) * 3
            ttk.Label(parameters, text=caption, wraplength=155).grid(
                row=row, column=column, sticky="w", padx=(8, 3), pady=7)
            if key == "orientation":
                control = ttk.Combobox(parameters, state="readonly",
                                       values=("x", "y", "grid"), width=13,
                                       textvariable=variable)
            else:
                control = ttk.Entry(parameters, width=16, textvariable=variable)
            control.grid(row=row, column=column+1, sticky="w", padx=(0, 3), pady=7)
            title, description = VALIDATION_HELP[key]
            button = ttk.Button(parameters, text="?", width=2,
                                command=lambda t=title, d=description:
                                    show_help(self.root, t, d))
            button.grid(row=row, column=column+2, sticky="w", padx=(2, 15))
            self.help_buttons[key] = button
        ttk.Label(main, text="B1: orientação x, y ou grid. B2: crescimento 4-conexo "
                  "de regiões repetidas.", foreground="#666666",
                  wraplength=900).pack(anchor="w")

    def _show(self, content: str) -> None:
        self.output.config(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("end", content)
        self.output.config(state="disabled")

    def _load_values(self, exp: Experiment) -> None:
        self.experiment = exp
        self.profile = dict(exp.stage_profiles)
        self.current_plan = None
        self.manifests.delete(0, "end")
        for path in exp.manifests:
            self.manifests.insert("end", path)
        for name, value in self.variables.items():
            value.set(name in exp.strategies)
        self.block.set("" if exp.spatial.block_size_m is None else str(exp.spatial.block_size_m))
        self.buffer.set("" if exp.spatial.buffer_m is None else str(exp.spatial.buffer_m))
        self.folds.set(str(exp.spatial.folds))
        self.seed.set(str(exp.seed))
        self.orientation.set(exp.spatial.orientation)
        self.block_width.set("" if exp.spatial.block_width_m is None
                             else str(exp.spatial.block_width_m))
        self.block_height.set("" if exp.spatial.block_height_m is None
                              else str(exp.spatial.block_height_m))
        self.region_fraction.set(str(exp.spatial.region_fraction))
        self.region_area.set("" if exp.spatial.region_area_m2 is None
                             else str(exp.spatial.region_area_m2))
        self.repeats.set(str(exp.spatial.repeats))

    def _collect(self) -> Experiment:
        block = self.block.get().strip()
        buffer = self.buffer.get().strip()
        return Experiment(
            tuple(self.manifests.get(0, "end")),
            tuple(key for key in ("between", "spatial", "grown", "random")
                  if self.variables[key].get()),
            SpatialSettings(None if not block else float(block),
                            None if not buffer else float(buffer),
                            int(self.folds.get().strip()),
                            orientation=self.orientation.get().strip(),
                            block_width_m=(float(self.block_width.get()) if
                                           self.block_width.get().strip() else None),
                            block_height_m=(float(self.block_height.get()) if
                                            self.block_height.get().strip() else None),
                            region_fraction=float(self.region_fraction.get()),
                            repeats=int(self.repeats.get()),
                            region_area_m2=(float(self.region_area.get()) if
                                            self.region_area.get().strip() else None)),
            int(self.seed.get().strip()), self.profile)

    def add(self) -> None:
        names = filedialog.askopenfilenames(
            parent=self.root, title="Selecionar manifestos topográficos",
            filetypes=[("Manifestos topográficos", "*.manifest.json"),
                       ("JSON", "*.json")])
        if not names:
            return
        try:
            exp = self._collect()
            for name in names:
                exp = exp.with_added_manifest(name, self.workspace)
            self._load_values(exp)
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Manifestos", str(exc), parent=self.root)

    def remove(self) -> None:
        try:
            exp = self._collect().without_indices(set(self.manifests.curselection()))
            self._load_values(exp)
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Manifestos", str(exc), parent=self.root)

    def edit_profile(self) -> None:
        try:
            if self._busy:
                raise ValueError("Aguarde a finalização do processamento")
            manifest_paths = self._collect().resolved_manifests(self.workspace)
            ProfileEditor(self.root, self.profile, manifest_paths,
                          on_apply=self._apply_profiles, workspace=self.workspace)
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Parâmetros", str(exc), parent=self.root)

    def _apply_profiles(self, profiles: dict) -> None:
        normalize_profiles(profiles)
        self.profile = profiles
        self.current_plan = None
        self.status.set("Parâmetros validados. Verifique o plano antes de executar.")

    def plan(self) -> None:
        if self._busy:
            return
        try:
            exp = self._collect()
            plan = plan_processing(exp, self.workspace)
            self.current_plan = plan
            lines = ["Plano de processamento E03 (somente leitura):"]
            for row in plan.terrains:
                lines.append(f"\n{row.dataset_id} ({row.artifact}):")
                for stage, action in zip(("E01A", "E01B", "E02"), row.actions):
                    lines.append(f"  {stage}: {'REUTILIZAR' if action == 'reuse' else 'PROCESSAR'}")
            lines.append("\nClique em 'Executar processamento' para confirmar o plano.")
            lines.append("Uma etapa existente so e reutilizada apos verificacao de "
                         "configuracao, proveniencia e integridade minima dos arquivos.")
            self._show("\n".join(lines))
            self.status.set("Plano elaborado. Nenhum arquivo alterado.")
        except (ValueError, FileNotFoundError, OSError, TypeError) as exc:
            self.current_plan = None
            messagebox.showerror("Planejamento E03", str(exc), parent=self.root)

    def splits(self) -> None:
        if self._busy:
            return
        try:
            exp = self._collect()
            plan = plan_processing(exp, self.workspace)
            self._busy = True
            self._worker_started = time.perf_counter()
            self.plan_button.config(state="disabled")
            self.run_button.config(state="disabled")
            self.splits_button.config(state="disabled")
            self.prepare_button.config(state="disabled")
            self.training_button.config(state="disabled")
            self._show("Auditando a base e calculando particoes sem persistir...\n")

            def worker():
                try:
                    base = load_learning_base(
                        plan, progress=lambda d, n, m: self.worker_events.put(
                            ("log", f"[{d}/{n}] {m}")))
                    partitions = create_protocols(exp, plan, base)
                    lines = [f"Exemplos: {len(base.samples)} | P1=9, P2=14, P3=22",
                             "Particoes (classes 0=desfavoravel, 1=favoravel):"]
                    for name, parts in partitions.items():
                        lines.append(f"\n{name}: {len(parts)} particoes")
                        for part in parts:
                            s = part.summary(base.samples.label)
                            lines.append(
                                f"  {s['name']}: treino={s['train']}, teste={s['test']}, "
                                f"excluidas={s['excluded']}, treino 0/1={s['train_classes_0_1']}, "
                                f"teste 0/1={s['test_classes_0_1']}, avisos={s['notes']}")
                    self.worker_events.put(("diagnostic", "\n".join(lines)))
                except Exception as exc:
                    self.worker_events.put(("error", str(exc)))
            threading.Thread(target=worker, daemon=True, name="E03-splits").start()
            self.root.after(120, self._poll_worker)
        except (ValueError, OSError, TypeError) as exc:
            messagebox.showerror("Validacao espacial E03", str(exc), parent=self.root)

    def prepare(self) -> None:
        if self._busy:
            return
        try:
            exp = self._collect()
            # E03.4 e' executada somente apos uma cadeia de dados completa.
            plan_processing(exp, self.workspace)
            self._busy = True
            self._worker_started = time.perf_counter()
            self.plan_button.config(state="disabled")
            self.run_button.config(state="disabled")
            self.splits_button.config(state="disabled")
            self.prepare_button.config(state="disabled")
            self.training_button.config(state="disabled")
            self._show("Preparando base, protocolos e snapshot E03...\n")

            def worker():
                try:
                    report = prepare_run(
                        exp, self.workspace, progress=lambda msg:
                        self.worker_events.put(("log", msg)))
                    self.worker_events.put(("prepared", report))
                except Exception as exc:
                    self.worker_events.put(("error", str(exc)))
            threading.Thread(target=worker, daemon=True, name="E03-prepare").start()
            self.root.after(120, self._poll_worker)
        except (ValueError, OSError, TypeError) as exc:
            messagebox.showerror("Preparacao E03", str(exc), parent=self.root)

    def run(self) -> None:
        if self._busy:
            return
        try:
            exp = self._collect()
            plan = plan_processing(exp, self.workspace)
            if (self.current_plan is None or
                    self.current_plan.as_dict() != plan.as_dict() or
                    self.current_plan.profiles != plan.profiles):
                raise ValueError("Verifique o plano novamente antes de executar")
            if not any(action == "process" for row in plan.terrains for action in row.actions):
                rows = [
                    f"{row.dataset_id}: E01A=REUTILIZADO, E01B=REUTILIZADO, E02=REUTILIZADO"
                    for row in plan.terrains
                ]
                message = ("Nenhum processamento necessário. Todos os dados de "
                           "E01A, E01B e E02 foram validados e reutilizados.\n\n"
                           + "\n".join(rows)
                           + "\n\nPara preparar a base de aprendizado, "
                           "utilize 'Gerar base / partições'.")
                self._show(message)
                self.status.set("Execução dispensada: resultados já existentes foram reaproveitados.")
                messagebox.showinfo("Processamento E03 — reutilização", message,
                                    parent=self.root)
                return
            summary = "\n".join(
                f"{r.dataset_id}: " + ", ".join(
                    f"{stage}={action}" for stage, action
                    in zip(("E01A", "E01B", "E02"), r.actions))
                for r in plan.terrains)
            if not messagebox.askyesno("Confirmar processamento",
                        "Executar somente as etapas indicadas?\n\n" + summary,
                        parent=self.root):
                return
            self._busy = True
            self._worker_started = time.perf_counter()
            self.prepare_button.config(state="disabled")
            self.training_button.config(state="disabled")
            self.plan_button.config(state="disabled")
            self.run_button.config(state="disabled")
            self.splits_button.config(state="disabled")
            self.status.set("Processamento em andamento...")
            self._show("Execução E03 iniciada.\n")
            def worker():
                try:
                    result = execute_processing(
                        exp, plan, self.workspace,
                        progress=lambda message: self.worker_events.put(("log", message)))
                    self.worker_events.put(("complete", result))
                except Exception as exc:
                    self.worker_events.put(("error", str(exc)))
            threading.Thread(target=worker, name="E03-processing", daemon=True).start()
            self.root.after(120, self._poll_worker)
        except (ValueError, FileNotFoundError, OSError, TypeError) as exc:
            messagebox.showerror("Executar E03", str(exc), parent=self.root)

    def _poll_worker(self) -> None:
        finished = False
        while True:
            try:
                kind, value = self.worker_events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.output.config(state="normal")
                self.output.insert("end", value + "\n")
                self.output.see("end")
                self.output.config(state="disabled")
            elif kind == "prepared":
                self._show(json.dumps(value, ensure_ascii=False, indent=2))
                self.status.set("Base e particoes publicadas; treinamento nao executado.")
                finished = True
            elif kind == "diagnostic":
                self._show(value)
                self.status.set("Diagnostico calculado. Nenhum arquivo foi gravado.")
                finished = True
            elif kind == "complete":
                self.current_plan = value
                self.status.set("Preparação concluída; todas as etapas reutilizáveis.")
                finished = True
            elif kind == "error":
                self.current_plan = None
                self.status.set("Erro durante o processamento; examine a mensagem.")
                messagebox.showerror("Processamento E03", value, parent=self.root)
                finished = True
        if finished:
            self._busy = False
            self.plan_button.config(state="normal")
            self.run_button.config(state="normal")
            self.splits_button.config(state="normal")
            self.prepare_button.config(state="normal")
            self.training_button.config(state="normal")
        elif self._busy:
            elapsed = time.perf_counter()-self._worker_started
            self.status.set(f"Processamento ativo | {elapsed:.1f} s decorridos")
            self.root.after(120, self._poll_worker)

    def train_models(self) -> None:
        if self._busy:
            return
        try:
            from .e03_training_gui import TrainingDialog
            TrainingDialog(self.root, workspace=self.workspace)
        except (ImportError, ValueError, OSError) as exc:
            messagebox.showerror("Treinamento E03.5",
                                 f"{exc}\n\nDependência necessária: pip install -e .[learning]",
                                 parent=self.root)

    def load(self) -> None:
        directory = self.workspace / "config" / "e03"
        file = filedialog.askopenfilename(
            parent=self.root, title="Abrir projeto E03",
            initialdir=str(directory if directory.is_dir() else self.workspace),
            filetypes=[("Projeto E03", "*.json")])
        if file:
            try:
                self._load_values(load_experiment(file))
                self.status.set("Configuração carregada.")
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("Carregar projeto", str(exc), parent=self.root)

    def save(self) -> None:
        directory = self.workspace / "config" / "e03"
        file = filedialog.asksaveasfilename(
            parent=self.root, title="Salvar projeto E03",
            initialdir=str(directory if directory.is_dir() else self.workspace),
            defaultextension=".json",
            filetypes=[("Projeto E03", "*.json")])
        if file:
            try:
                save_experiment(self._collect(), file)
                self.status.set("Configuração salva.")
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("Salvar projeto", str(exc), parent=self.root)

    def audit(self) -> None:
        try:
            if self._busy:
                return
            exp = self._collect()
            if not exp.manifests:
                raise ValueError("Adicione pelo menos um manifesto")
            result = inspect(exp, self.workspace)
            self._show(format_preflight(result))
            self.status.set("Triagem concluída (somente leitura).")
        except (OSError, ValueError, TypeError) as exc:
            messagebox.showerror("Pré-auditoria", str(exc), parent=self.root)


def main(*, experiment: Experiment | None = None, workspace: Path | str = ".") -> int:
    root = tk.Tk()
    E03Window(root, initial=experiment, workspace=workspace)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
