"""Interface E02: consulta fontes, valida parametros e processa fora da thread Tk."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.image import imread

from .features_sources import default_e01b_dir
from .labels import LabelConfig
from .labels_preferences import last_parameters
from .labels_sources import resolve_sources
from .labels_workflow import LabelRequest, run_e02


class LabelsWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("IIC — E02 | Favorabilidade geometrica")
        self.root.geometry("1120x760")
        self.root.minsize(920, 600)
        self.events = queue.Queue()
        self.running = False
        self.user_out = False
        self.probe_id = 0
        self._loaded_parameters_key = None
        self.e01b_process = None
        self.vars = {
            "manifest": tk.StringVar(),
            "e01b_run": tk.StringVar(),
            "out": tk.StringVar(),
            "long": tk.StringVar(),
            "cross": tk.StringVar(),  # legado (apenas historico)
            "north": tk.StringVar(),
            "south": tk.StringVar(),
            "tilt": tk.StringVar(),
            "axis": tk.StringVar(),
            "clearance": tk.StringVar(value="0"),
            "confirm_north": tk.BooleanVar(value=False),
            "rmse": tk.StringVar(),
            "abs": tk.StringVar(),
            "audit": tk.StringVar(value="0"),
        }
        self.source = tk.StringVar(
            value="Selecione um manifesto e processe E01A/E01B antes da E02.")
        self.status = tk.StringVar(value="Nenhum rotulo calculado.")
        self.progress_value = tk.DoubleVar(value=0)
        self.progress_message = tk.StringVar(value="0%")
        self._build()
        self.root.after(100, self._poll)

    def _entry(self, parent, row, title, key, button=None):
        ttk.Label(parent, text=title, wraplength=300).grid(
            row=row, column=0, sticky="w")
        row += 1
        outer = ttk.Frame(parent)
        outer.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        outer.columnconfigure(0, weight=1)
        entry = ttk.Entry(outer, textvariable=self.vars[key])
        entry.grid(row=0, column=0, sticky="ew")
        if button is not None:
            ttk.Button(outer, text="...", width=4, command=button).grid(
                row=0, column=1, padx=(5, 0))
        if key == "manifest":
            entry.bind("<Return>", lambda _: self._refresh_source())
            entry.bind("<FocusOut>", lambda _: self._refresh_source())
        return row+1

    def _manifest(self):
        chosen = filedialog.askopenfilename(
            filetypes=[("Manifestos TIN", "*.manifest.json"), ("JSON", "*.json")])
        if chosen:
            self.vars["manifest"].set(chosen)
            self._refresh_source()

    def _browse_run(self):
        chosen = filedialog.askdirectory(title="Selecione e01b/runs/<run_id>")
        if chosen:
            self.vars["e01b_run"].set(chosen)
            self._refresh_source()

    def _browse_out(self):
        chosen = filedialog.askdirectory(title="Destino E02")
        if chosen:
            self.vars["out"].set(chosen)
            self.user_out = True

    def _build(self):
        split = ttk.Panedwindow(self.root, orient="horizontal")
        split.pack(fill="both", expand=True, padx=8, pady=8)
        left = ttk.Frame(split, width=350, padding=6)
        right = ttk.Frame(split, padding=6)
        split.add(left, weight=0)
        split.add(right, weight=1)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        scroll_canvas = tk.Canvas(left, highlightthickness=0, width=325)
        sc = ttk.Scrollbar(left, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=sc.set)
        scroll_canvas.grid(row=0, column=0, sticky="nsew")
        sc.grid(row=0, column=1, sticky="ns")
        form = ttk.Frame(scroll_canvas, padding=4)
        form.columnconfigure(0, weight=1)
        scroll_canvas.create_window((0, 0), anchor="nw", window=form, tags="form")
        form.bind("<Configure>", lambda _e: scroll_canvas.configure(
            scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(
            "form", width=e.width))
        r = 0
        ttk.Label(form, text="Fontes validadas E01A / E01B",
                  font=("Segoe UI", 10, "bold")).grid(
                      row=r, column=0, sticky="w", pady=(0, 8))
        r += 1
        r = self._entry(form, r, "Manifesto (*.manifest.json)", "manifest", self._manifest)
        r = self._entry(form, r, "Pasta de uma execucao E01B (opcional)",
                        "e01b_run", self._browse_run)
        ttk.Label(form, textvariable=self.source, wraplength=310).grid(
            row=r, column=0, sticky="w", pady=(0, 7))
        r += 1
        ttk.Button(form, text="Verificar fontes e hashes",
                   command=self._refresh_source).grid(
                       row=r, column=0, sticky="ew", pady=(0, 6))
        r += 1
        self.e01b_button = ttk.Button(form, text="Abrir extracao E01B",
                                       command=self._launch_e01b)
        self.e01b_button.grid(row=r, column=0, sticky="ew", pady=(0, 10))
        r += 1
        ttk.Separator(form).grid(row=r, column=0, sticky="ew", pady=5)
        r += 1
        ttk.Label(form, text="Limites de engenharia (sem valores presumidos)",
                  font=("Segoe UI", 10, "bold"), wraplength=310).grid(
                      row=r, column=0, sticky="w", pady=(5, 9))
        r += 1
        for key, title in (
            ("long", "Inclinacao longitudinal maxima (%) — obrigatorio"),
            ("north", "Limite angular NORTE (%) — somente diagnostico"),
            ("south", "Limite angular SUL (%) — somente diagnostico"),
            ("tilt", "Inclinacao fisica da mesa (graus; 0 a 90)"),
            ("axis", "Altura do eixo sobre o terreno central (m) — obrigatoria"),
            ("clearance", "Folga vertical minima mesa/solo (m; 0 = sem contato)"),
            ("rmse", "RMSE maximo do plano (m) — opcional"),
            ("abs", "Desvio maximo absoluto do plano (m) — opcional"),
        ):
            r = self._entry(form, r, title, key)
        ttk.Checkbutton(
            form, text="Confirmo: eixo +Y da topografia aponta para o NORTE",
            variable=self.vars["confirm_north"]).grid(
                row=r, column=0, sticky="w", pady=(0, 5))
        r += 1
        ttk.Label(
            form, text=("A mesa gira em torno do eixo longitudinal central. "
                        "A aceitacao transversal depende da menor folga da mesa "
                        "acima da superficie E01A, nao do angulo isolado. "
                        "A largura fisica projeta W*cos(beta) no solo. "
                        "Limites angulares Norte/Sul permanecem informativos."),
            wraplength=310).grid(row=r, column=0, sticky="w", pady=(0, 8))
        r += 1
        r = self._entry(form, r, "Mesas para auditoria direta na TIN (0=desligada)",
                        "audit")
        ttk.Label(
            form, text="Preencha ao menos um limite de rugosidade. "
            "Os parametros e dimensoes da mesa sao herdados da E01B. "
            "Maximos locais sao informativos, sem rejeicao. "
            "Reexecute a E01B com quadratura nova antes desta E02.",
            wraplength=310).grid(row=r, column=0, sticky="w", pady=(0, 9))
        r += 1
        r = self._entry(form, r, "Diretorio de resultados E02", "out",
                        self._browse_out)
        self.button = ttk.Button(form, text="Gerar rotulos E02",
                                 command=self._start)
        self.button.grid(row=r, column=0, sticky="ew", pady=(8, 10))
        ttk.Label(right, textvariable=self.status, wraplength=700).pack(
            fill="x", pady=(0, 8))
        ttk.Progressbar(right, maximum=100, variable=self.progress_value).pack(
            fill="x")
        ttk.Label(right, textvariable=self.progress_message).pack(
            fill="x", pady=(0, 7))
        notebook = ttk.Notebook(right)
        notebook.pack(fill="both", expand=True)
        tab_map = ttk.Frame(notebook)
        tab_info = ttk.Frame(notebook)
        notebook.add(tab_map, text="Mapas de favorabilidade")
        notebook.add(tab_info, text="Relatorio e hashes")
        self.figure = Figure(figsize=(8, 5.5), dpi=100)
        ax = self.figure.add_subplot(111)
        ax.axis("off")
        ax.text(.5, .5, "Os mapas serao exibidos apos executar a E02.",
                ha="center", va="center", transform=ax.transAxes)
        self.chart = FigureCanvasTkAgg(self.figure, master=tab_map)
        self.chart.draw()
        self.chart.get_tk_widget().pack(fill="both", expand=True)
        self.info = tk.Text(tab_info, wrap="word", font=("Consolas", 10))
        self.info.pack(fill="both", expand=True)

    def _restore_previous(self, manifest_raw: str) -> None:
        """Recarrega apenas ao mudar terreno/destino; nao apaga edicoes em curso."""
        raw_dir = self.vars["out"].get().strip()
        if not raw_dir:
            return
        key = (str(Path(manifest_raw).resolve()), str(Path(raw_dir).resolve()))
        if self._loaded_parameters_key == key:
            return
        self._loaded_parameters_key = key
        previous = last_parameters(raw_dir)
        if previous is None:
            return
        cfg = previous["label_config"]
        def set_number(key: str, value) -> None:
            self.vars[key].set("" if value is None else str(value))
        set_number("long", cfg.get("max_longitudinal_pct"))
        # Compatibilidade: os dois limites antigos eram absolutos e iguais.
        old_cross = cfg.get("max_transverse_pct")
        set_number("north", cfg.get("max_transverse_north_pct", None)
                   if cfg.get("max_transverse_north_pct") is not None else old_cross)
        set_number("south", cfg.get("max_transverse_south_pct", None)
                   if cfg.get("max_transverse_south_pct") is not None else old_cross)
        set_number("tilt", cfg.get("table_tilt_deg", 0.0))
        set_number("axis", cfg.get("axis_height_m"))
        set_number("clearance", cfg.get("min_panel_clearance_m", 0.0))
        set_number("rmse", cfg.get("max_rmse_m"))
        set_number("abs", cfg.get("max_abs_residual_m"))
        audit = previous.get("tin_validation_request", {}).get("candidates", 0)
        set_number("audit", audit)
        self.vars["confirm_north"].set(bool(cfg.get("north_is_positive_y", False)))
        self.status.set("Parametros da ultima execucao concluida recuperados.")

    def _refresh_source(self):
        manifest_raw = self.vars["manifest"].get().strip()
        if not manifest_raw or not Path(manifest_raw).is_file():
            self.source.set("Selecione primeiro um manifesto valido.")
            return
        if not self.user_out:
            try:
                self.vars["out"].set(str(default_e01b_dir(manifest_raw).parent/"e02"))
            except (ValueError, OSError):
                pass
        self._restore_previous(manifest_raw)
        self.probe_id += 1
        probe = self.probe_id
        run = self.vars["e01b_run"].get().strip() or None
        self.source.set("Verificando correspondencia entre os hashes de E01A, E01B e TIN...")
        def worker():
            try:
                source = resolve_sources(manifest_raw, e01b_run=run)
                cfg = source.e01b_info["feature_config"]
                self.events.put(("source", (probe, source, cfg, None)))
            except Exception as exc:
                self.events.put(("source", (probe, None, None, str(exc))))
        threading.Thread(target=worker, daemon=True).start()

    def _launch_e01b(self):
        manifest = self.vars["manifest"].get().strip()
        if not manifest or not Path(manifest).is_file():
            messagebox.showerror("Manifesto", "Selecione um manifesto existente.")
            return
        if self.e01b_process is not None and self.e01b_process.poll() is None:
            messagebox.showinfo("E01B", "A interface E01B ja esta aberta.")
            return
        command = [sys.executable, "-m", "solar_iic.features_cli", "--gui"]
        try:
            self.e01b_process = subprocess.Popen(command, cwd=str(Path.cwd()))
        except OSError as exc:
            messagebox.showerror("Erro E01B", str(exc))
            return
        self.e01b_button.configure(state="disabled")
        self.status.set("E01B aberta. Selecione o mesmo manifesto e processe os atributos.")
        def monitor(proc):
            code = proc.wait()
            self.events.put(("e01b_closed", code))
        threading.Thread(target=monitor, args=(self.e01b_process,), daemon=True).start()

    def _start(self):
        if self.running:
            return
        try:
            raw = self.vars
            manifest = Path(raw["manifest"].get().strip())
            if not manifest.is_file():
                raise ValueError("Selecione um manifesto valido.")
            def number(key, required):
                text = raw[key].get().strip().replace(",", ".")
                return float(text) if text else (None if not required else float(text))
            config = LabelConfig(
                max_longitudinal_pct=number("long", True),
                max_transverse_pct=None,
                max_rmse_m=number("rmse", False),
                max_abs_residual_m=number("abs", False),
                max_transverse_north_pct=number("north", False),
                max_transverse_south_pct=number("south", False),
                table_tilt_deg=number("tilt", True),
                north_is_positive_y=bool(raw["confirm_north"].get()),
                axis_height_m=number("axis", True),
                min_panel_clearance_m=number("clearance", True),
            )
            request = LabelRequest(
                manifest, config,
                Path(raw["out"].get().strip()) if raw["out"].get().strip() else None,
                Path(raw["e01b_run"].get().strip()) if raw["e01b_run"].get().strip()
                else None,
                tin_validation_candidates=int(raw["audit"].get().strip()))
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Parametros invalidos", str(exc))
            return
        self.running = True
        self.button.configure(state="disabled")
        self.progress_value.set(0)
        self.progress_message.set("0% — verificando entradas")
        self.status.set("Executando E02...")
        def worker():
            try:
                output = run_e02(
                    request, progress=lambda pct, msg:
                    self.events.put(("progress", (pct, msg))))
                self.events.put(("result", output))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def _display(self, output):
        report = json.loads(output.report_path.read_text(encoding="utf-8"))
        self.info.delete("1.0", "end")
        self.info.insert("end", json.dumps(report, ensure_ascii=False, indent=2))
        if output.figure_path is not None and output.figure_path.is_file():
            rgb = imread(output.figure_path)
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            ax.imshow(rgb)
            ax.axis("off")
            self.chart.draw_idle()
        self.status.set(
            f"E02 concluida: {report['counts']['favorable']} favoraveis, "
            f"{report['counts']['unfavorable']} desfavoraveis, "
            f"{report['counts']['not_evaluable']} nao avaliaveis. "
            f"Tempo E02: {report['execution']['elapsed_s']:.2f} s. "
            f"Base E03: {output.e03_path}")

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "source":
                    probe, source, cfg, error = value
                    if probe == self.probe_id:
                        if error:
                            self.source.set("Insumos nao verificados: " + error)
                        else:
                            self.source.set(
                                f"E01B: {source.e01b_run.name}; "
                                f"mesa {cfg['table_length_m']} x {cfg['table_width_m']} m; "
                                f"orientacao {cfg['table_azimuth_deg']} graus; "
                                f"E01A h={source.e01b_info['e01a_selected_h_m']:.4g} m; "
                                f"quadratura S4: "
                                f"{source.e01b_info.get('s4_s5_integration_method', 'LEGADA — REFAZER E01B')}")
                elif kind == "e01b_closed":
                    self.e01b_process = None
                    self.e01b_button.configure(state="normal")
                    self._refresh_source()
                elif kind == "progress":
                    pct, message = value
                    self.progress_value.set(max(self.progress_value.get(), pct))
                    self.progress_message.set(f"{int(self.progress_value.get())}% — {message}")
                elif kind == "result":
                    self.running = False
                    self.button.configure(state="normal")
                    self.progress_value.set(100)
                    self._display(value)
                elif kind == "error":
                    self.running = False
                    self.button.configure(state="normal")
                    self.status.set("E02 nao concluida.")
                    self.progress_message.set("Execucao interrompida")
                    messagebox.showerror("Erro E02", value)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)


def main() -> int:
    root = tk.Tk()
    LabelsWindow(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
