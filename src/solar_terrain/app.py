"""Interface Tkinter com visualizador Matplotlib integrado (Windows/macOS/Linux)."""
from __future__ import annotations

import queue
import threading
import time
import json
import platform
import sys
import os
from datetime import datetime, timezone
import tkinter as tk
import numpy as np
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .dxf_importer import import_dxf, inspect_dxf
from .dae_importer import import_dae, inspect_dae
from .plotting import LAYERS, plot_terrain
from .mesh_quality import long_edge_summary, flag_long_edges
from .overlap_quality import find_overlap_conflicts, overlap_summary
from .clip import import_boundary_dxf, inspect_boundary_dxf
from .pipeline import process_mesh, diagnose_surface
from .dataset import export_dataset


class TerrainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mestrado | 01 — Topografia e TIN | v0.5.0")
        self.geometry("1280x810")
        self.minsize(960, 620)
        self.mesh = None
        self.original_mesh = None
        self.flagged_faces = None
        self.edge_limit_var = tk.StringVar()
        self.edge_limit_applied = None
        self.overlap_policy = None
        self.repair_mode = tk.StringVar(value="auto")
        self.repair_fill_holes = tk.BooleanVar(value=True)
        self.overlap_max_removed_var = tk.StringVar(value="15")
        self.overlap_max_domain_loss_var = tk.StringVar(value="3")
        self.overlap_max_removed = .15
        self.overlap_max_domain_loss = .03
        self.boundary = None
        self.boundary_active = False
        self.boundary_path_var = tk.StringVar()
        self.boundary_exterior_var = tk.StringVar()
        self.boundary_exclusion_var = tk.StringVar()
        self.boundary_units_var = tk.StringVar(value="m")
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.progress_percent=tk.DoubleVar(value=0)
        self.progress_text=tk.StringVar(value="Sem processamento")
        self._operation_timings=[]
        self._import_chain_start=None
        self._last_total_processing_s=None
        self.path_var = tk.StringVar()
        self.unit_var = tk.StringVar(value="m")
        self.layer_var = tk.StringVar(value="(todas)")
        self.crs_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="Elevação (m)")
        self.view_var = tk.StringVar(value="3D")
        self.vertical_var = tk.StringVar(value="1")
        self.edges_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Selecione um DXF (3DFACE) ou DAE (triangles).")
        self._build()
        self.after(150, self._poll)

    def _build(self):
        main = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        main.pack(fill="both", expand=True, padx=8, pady=8)
        controls = ttk.Frame(main, padding=10)
        main.add(controls, weight=0)
        viewport = ttk.Frame(main, padding=4)
        main.add(viewport, weight=1)

        ttk.Label(controls, text="01 — TOPOGRAFIA / TIN", font=("Arial", 13, "bold")).pack(anchor="w", pady=(0, 12))
        ttk.Label(controls, text="Arquivo de topografia (.dxf ou .dae)").pack(anchor="w")
        self.path_entry = ttk.Entry(controls, textvariable=self.path_var, width=39)
        self.path_entry.pack(fill="x", pady=(2, 4))
        ttk.Button(controls, text="Selecionar DXF / DAE…", command=self._choose).pack(fill="x", pady=2)
        ttk.Button(controls, text="Examinar camadas", command=self._inspect).pack(fill="x", pady=2)

        ttk.Separator(controls).pack(fill="x", pady=11)
        ttk.Label(controls, text="Unidade das coordenadas na origem").pack(anchor="w")
        units = ttk.Combobox(controls, textvariable=self.unit_var,
                             values=["m", "mm", "cm", "ft", "in", "km", "auto"], state="readonly")
        units.pack(fill="x", pady=(2, 6))
        ttk.Label(controls, text="DXF: metros por padrão. DAE: auto usa a escala COLLADA.", wraplength=270,
                  foreground="#555555").pack(anchor="w", pady=(0, 9))
        ttk.Label(controls, text="Camada de triângulos").pack(anchor="w")
        self.layer_box = ttk.Combobox(controls, textvariable=self.layer_var,
                                      values=["(todas)"], state="readonly")
        self.layer_box.pack(fill="x", pady=(2, 7))
        ttk.Label(controls, text="CRS (opcional, ex.: EPSG:31983)").pack(anchor="w")
        ttk.Entry(controls, textvariable=self.crs_var).pack(fill="x", pady=(2, 7))
        ttk.Button(controls, text="Importar e exibir TIN", command=self._import).pack(fill="x", pady=5)

        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Label(controls, text="Visualização", font=("Arial", 10, "bold")).pack(anchor="w")
        ttk.Label(controls, text="Atributo exibido").pack(anchor="w", pady=(6, 1))
        ttk.Combobox(controls, textvariable=self.mode_var, values=list(LAYERS),
                     state="readonly").pack(fill="x")
        ttk.Label(controls, text="Tipo de vista").pack(anchor="w", pady=(6, 1))
        ttk.Combobox(controls, textvariable=self.view_var, values=["3D", "Planta 2D"],
                     state="readonly").pack(fill="x")
        ttk.Label(controls, text="Exagero vertical (somente desenho)").pack(anchor="w", pady=(6, 1))
        ttk.Combobox(controls, textvariable=self.vertical_var, values=["1", "2", "3", "5", "10"],
                     state="readonly").pack(fill="x")
        ttk.Checkbutton(controls, text="Exibir arestas dos triângulos", variable=self.edges_var).pack(anchor="w", pady=7)
        ttk.Button(controls, text="Atualizar visualização", command=self._draw).pack(fill="x", pady=3)
        ttk.Button(controls, text="Analisar / filtrar triângulos longos…",
                   command=self._open_quality).pack(fill="x", pady=3)
        ttk.Button(controls, text="Diagnosticar / reconstruir superfície 2,5D…",
                   command=self._open_reconstruction).pack(fill="x", pady=3)
        ttk.Button(controls, text="Delimitar / recortar TIN…",
                   command=self._open_boundary).pack(fill="x", pady=3)
        ttk.Button(controls, text="Salvar imagem PNG…", command=self._save_png).pack(fill="x", pady=3)
        ttk.Button(controls, text="Exportar conjunto TIN (manifesto)…", command=self._save_tin).pack(fill="x", pady=3)

        ttk.Label(controls, text="Diagnóstico da importação", font=("Arial", 10, "bold")).pack(anchor="w", pady=(12, 3))
        diag_frame = ttk.Frame(controls)
        diag_frame.pack(fill="both", expand=True)
        self.diagnostic = tk.Text(diag_frame, wrap="word", width=36, height=8, state="disabled", font=("Consolas", 9))
        scroll = ttk.Scrollbar(diag_frame, command=self.diagnostic.yview)
        self.diagnostic.configure(yscrollcommand=scroll.set)
        self.diagnostic.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.figure = Figure(figsize=(9, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=viewport)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, viewport, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="bottom", fill="x")
        ttk.Label(self, textvariable=self.status_var, anchor="w", relief="sunken").pack(fill="x", side="bottom")
        progress_box=ttk.Frame(self,padding=(8,2))
        progress_box.pack(side="bottom",fill="x")
        ttk.Progressbar(progress_box,maximum=100,mode="determinate",
                        variable=self.progress_percent).pack(side="left",fill="x",expand=True)
        ttk.Label(progress_box,textvariable=self.progress_text,width=52,
                  anchor="w").pack(side="left",padx=(8,0))
        self.figure.text(0.5, 0.5, "Selecione um DXF para visualizar a topografia.",
                         ha="center", va="center", fontsize=14, color="#777777")
        self.canvas.draw_idle()

    def _choose(self):
        chosen = filedialog.askopenfilename(
            title="Abrir topografia", filetypes=[
                ("Topografia DXF/DAE", "*.dxf *.dae"),
                ("AutoCAD DXF", "*.dxf"),
                ("COLLADA DAE", "*.dae"),
                ("Todos", "*.*"),
            ])
        if chosen:
            self.path_var.set(chosen)
            self.mesh = None
            self.original_mesh = None
            self.flagged_faces = None
            self.edge_limit_var.set("")
            self.edge_limit_applied = None
            self.overlap_policy = None
            self.boundary = None
            self.boundary_active = False
            self.boundary_path_var.set("")
            self.boundary_exterior_var.set("")
            self.boundary_exclusion_var.set("")
            is_dae = Path(chosen).suffix.lower() == ".dae"
            # Os exemplos COLLADA declaram polegadas; respeitar a escala do arquivo.
            self.unit_var.set("auto" if is_dae else "m")
            self.layer_var.set("(todas)")
            self.layer_box["values"] = ["(todas)"]
            self.layer_box.configure(state="disabled" if is_dae else "readonly")
            self._operation_timings.clear()
            self._import_chain_start=None
            self._last_total_processing_s=None
            self.progress_percent.set(0)
            self.progress_text.set("Sem processamento")
            self._set_diagnostic("Arquivo selecionado. Clique em 'Examinar camadas' ou 'Importar e exibir TIN'.")

    def _set_progress(self,pct,message):
        pct=max(0,min(100,int(pct)))
        self.progress_percent.set(max(pct,self.progress_percent.get()))
        self.progress_text.set(
            f"{int(self.progress_percent.get())}% — {message} (marcos)")

    def _background(self, action: str, fn):
        if self.busy:
            return
        self.busy = True
        if action=="import":
            self._import_chain_start=time.perf_counter()
        if action=="process" and getattr(self,"_import_chain_start",None) is not None:
            if hasattr(self,"progress_percent"):
                self._set_progress(49,"Iniciando validação da TIN importada")
        elif hasattr(self,"progress_percent"):
            self.progress_percent.set(0)
            self.progress_text.set(f"0% — Iniciando {action} (marcos)")
        self.status_var.set("Processando topografia…")
        # Somente o worker escreve na fila; apenas o Tk manipula os widgets.
        events = self.events

        self._action_started_perf=time.perf_counter()
        def run():
            try:
                result=fn()
                events.put((action,result,None))
            except Exception as exc:
                events.put((action,None,exc))

        threading.Thread(target=run,daemon=True).start()

    def _poll(self):
        try:
            while True:
                action,result,exc=self.events.get_nowait()
                if action=="stage":
                    self._set_progress(*result)
                    continue
                elapsed=time.perf_counter()-self._action_started_perf
                self.busy=False
                self._operation_timings.append({
                    "action":action,
                    "duration_s":round(float(elapsed),6),
                    "finished_utc":datetime.now(timezone.utc).isoformat(),
                    "success":exc is None,
                })
                if exc is not None:
                    self._import_chain_start=None
                    self.progress_text.set(
                        f"{int(self.progress_percent.get())}% — Interrompido ({action})")
                    self.status_var.set("Erro durante o processamento.")
                    messagebox.showerror("Erro ao processar topografia", str(exc))
                elif action == "inspect":
                    if result.get("format") == "COLLADA/DAE":
                        lines = [
                            f"Formato: {result['format']}",
                            f"Geometrias: {result['geometries']}",
                            f"Triângulos declarados: {result['triangles_declared']:,}",
                            f"Unidade: {result['declared_units']}",
                            f"Escala: {result['unit_scale_to_m']:.9g} m/unidade",
                            f"Eixo vertical: {result['up_axis']}",
                            "CRS e datum vertical não são inferidos.",
                        ]
                    else:
                        layers = result["face_layers"]
                        self.layer_box["values"] = ["(todas)"] + sorted(layers)
                        self.layer_var.set("(todas)")
                        lines = [f"Entidades: {result['entities']}", f"Camadas 3DFACE: {layers}",
                                 f"$INSUNITS: {result['insunits_code']} ({result['declared_units']})"]
                        if not layers:
                            lines.append("Sem 3DFACE: importação de curvas não disponível nesta versão.")
                    self._set_diagnostic("\n".join(lines))
                    self.status_var.set("Inspeção concluída.")
                elif action == "boundary":
                    self.boundary = result
                    self.boundary_active = True
                    self._recompute()
                elif action == "overlap_audit":
                    summary, flagged = result
                    self.mesh = self.original_mesh
                    self.flagged_faces = flagged
                    self._draw()
                    self._set_diagnostic(
                        f"Auditoria de sobreposições XY — TIN original\n"
                        f"Faces: {summary['face_count']:,}\n"
                        f"Pares sobrepostos: {summary['conflict_pairs']:,}\n"
                        f"Faces envolvidas: {summary['affected_faces']:,}\n"
                        f"Maior interseção: {summary['max_overlap_area_m2']:.4f} m²\n"
                        f"Maior divergência de cotas: {summary['max_abs_z_difference_m']:.4f} m\n"
                        "Triângulos destacados em laranja; nenhuma face foi excluída.")
                    self.status_var.set(
                        f"Auditoria XY: {summary['conflict_pairs']} conflitos envolvendo "
                        f"{summary['affected_faces']} faces. A TIN permanece intacta.")
                elif action == "export":
                    self._set_progress(100,"Manifesto TIN exportado")
                    note=""
                    try:
                        log_file=self._save_execution_history(result)
                        note=f" | registro de desempenho: {log_file.name}"
                    except OSError as error:
                        note=f" | aviso: histórico de tempo não salvo ({error})"
                    self.status_var.set(
                        f"TIN validada e manifesto exportado em {elapsed:.2f} s: "
                        f"{result}{note}")
                elif action == "process":
                    self._set_progress(96,"TIN calculada; preparando visualização")
                    self.update_idletasks()
                    self.mesh = result
                    self.flagged_faces = None
                    self._draw()
                    area = result.metadata["validation"]["area_xy_total_m2"]
                    status=(f"TIN processada: {result.n_faces:,} faces, "
                            f"área XY {area:,.3f} m². Origem preservada.")
                    overlap_ops=[op for op in result.metadata.get("processing_history",[])
                                 if op.get("operation")=="resolve_overlaps_xy"]
                    if overlap_ops:
                        op=overlap_ops[-1]
                        status+=(f" Filtro XY {op['policy']}: {op['removed_faces']} "
                                 f"faces retiradas, perda de área única "
                                 f"{100*op['lost_domain_fraction']:.3f}%.")
                        self._set_diagnostic(
                            f"Filtro XY: {op['policy']}\n"
                            f"Faces originais na etapa: {op['source_faces']}\n"
                            f"Pares sobrepostos: {op['conflict_pairs_before']}\n"
                            f"Faces removidas: {op['removed_faces']}\n"
                            f"Área de domínio perdida: {op['lost_domain_area_xy_m2']:.3f} m² "
                            f"({100*op['lost_domain_fraction']:.3f}%)\n"
                            f"Maior divergência de cotas: {op['max_z_conflict_m']:.3f} m\n"
                            + ("ATENÇÃO: seleção heurística experimental; "
                               "inspecione os resultados antes da E01B."
                               if op['policy']=="heuristic" else
                               "Filtro conservador, com critérios topológicos."))
                    recon=result.metadata.get("reconstruction_validation")
                    if recon:
                        op=next(op for op in result.metadata["processing_history"]
                                if op.get("operation")=="reconstruct_surface_xy")
                        status=(f"TIN reconstruída e validada: {result.n_faces} faces; "
                                f"cobertura {100*recon['coverage_ratio']:.6f}%; "
                                f"área sem cobertura {recon['area_uncovered_m2']:.6g} m²; "
                                f"sobreposições: 0; cotas conflitantes "
                                f"{op['z_conflict_count']}.")
                        quality=op.get("triangulation_quality") or {}
                        quality_note=(
                            f"Faces locais longas/estreitas antes: "
                            f"{quality.get('flagged_before',0)}\n"
                            f"Após refinamento: {quality.get('flagged_after',0)}\n"
                            f"Arestas subdivididas: {quality.get('edge_splits',0)}\n"
                            f"Maior aresta suspeita antes: "
                            f"{quality.get('max_flagged_edge_before_m',0):.3f} m\n"
                            f"Maior aresta suspeita depois: "
                            f"{quality.get('max_flagged_edge_after_m',0):.3f} m\n"
                            if quality else "")
                        self._set_diagnostic(
                            f"Reconstrução 2,5D — GEOMETRIA VALIDADA\n"
                            f"Domínio XY: {recon['expected_area_xy_m2']:.3f} m²\n"
                            f"Área não coberta: {recon['area_uncovered_m2']:.9g} m²\n"
                            f"Área fora dos limites: {recon['area_outside_m2']:.9g} m²\n"
                            f"Sobreposição: {recon['overlap_pairs']}\n"
                            f"Vazios acima da tolerância: {recon['unintended_interior_holes']}\n"
                            f"Microlacunas numéricas (≤ 2 mm²): "
                            f"{recon.get('sub_resolution_hole_count',0)}\n"
                            f"Contorno reparado: {op.get('repaired_patch_count',0)} regiões; "
                            f"área {op.get('patched_area_m2',0):.3f} m²\n"
                            f"Faces da origem preservadas: "
                            f"{op.get('retained_faces',0)}\n"
                            f"Vazios presentes na origem: {op['source_interior_holes']}\n"
                            f"Vértices interpolados: {op['interpolated_vertices']}\n"
                            f"Conflitos de altitude resolvidos: {op['z_conflict_count']}\n"
                            f"Declividade p99 das faces preservadas: "
                            f"{recon.get('slope_source_p99_percent',0):.2f}%\n"
                            f"Declividade p99 após reparo: "
                            f"{recon.get('slope_result_p99_percent',0):.2f}%\n"
                            "Reparo LOCAL com interpolação da tendência altimétrica; "
                            "conferir as regiões modificadas e cotas antes da E01B.\n"
                            + quality_note)
                    if self._import_chain_start is not None:
                        total=time.perf_counter()-self._import_chain_start
                        self._import_chain_start=None
                    else:
                        total=time.perf_counter()-self._action_started_perf
                    self._last_total_processing_s=round(float(total),6)
                    self._set_progress(100,"Processamento da TIN concluído")
                    self.status_var.set(status+f" | Tempo total: {total:.2f} s")
                else:
                    self._set_progress(48,"Importação concluída; preparando validação")
                    self.original_mesh = result
                    self.mesh = result
                    self.flagged_faces = None
                    self.edge_limit_var.set("")
                    self.edge_limit_applied = None
                    self.overlap_policy = None
                    self.boundary = None
                    self.boundary_active = False
                    v = result.metadata["validation"]
                    self._set_diagnostic(
                        f"Arquivo: {result.metadata['source_name']}\n"
                        f"Vértices: {result.n_vertices:,}\nTriângulos: {result.n_faces:,}\n"
                        f"Área XY: {v['area_xy_total_m2']:,.1f} m²\n"
                        f"Cotas: {v['elevation_min_m']:.3f} a {v['elevation_max_m']:.3f} m\n"
                        f"Componentes: {v['connected_components']}\n"
                        f"Arestas de borda: {v['boundary_edges']}\n"
                        f"Arestas não-manifold: {v['non_manifold_edges']}\n"
                        f"Unidade utilizada: {result.metadata['interpreted_source_units']}\n"
                        f"Triângulos descartados: {result.metadata['import_stats'].get('degenerate_triangles', 0)}\n"
                        f"CRS: {result.metadata['horizontal_crs'] or 'não informado'}\n"
                        f"{result.metadata.get('warning') or ''}"
                    )
                    # A TIN importada ainda não passou pela validação XY.
                    # Evitar exibir uma geometria provisória como resultado
                    # e depois trocá-la por outra ao concluir o worker.
                    self.figure.clear()
                    self.canvas.draw_idle()
                    self.status_var.set("TIN importada. Validando e reconstruindo a superfície…")
                    self._recompute()
                if action not in ("import","process","export","boundary") and exc is None:
                    self._set_progress(100,f"Operação {action} concluída")
                    if action=="inspect":
                        self.status_var.set(
                            self.status_var.get()+f" | Tempo: {elapsed:.2f} s")
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def _save_execution_history(self,manifest_path):
        """Registra tempo e parâmetros fora dos artefatos TIN imutáveis."""
        manifest_path=Path(manifest_path)
        from .dataset import read_manifest
        info=read_manifest(manifest_path)
        execution={
            "schema":"terrain_execution/1.0",
            "finished_utc":datetime.now(timezone.utc).isoformat(),
            "dataset_id":info["dataset_id"],
            "artifact":info["selected_for_analysis"],
            "source_sha256":info.get("source_sha256"),
            "source_fingerprint":info.get("source_fingerprint"),
            "operations":self._operation_timings.copy(),
            "last_processing_elapsed_s":self._last_total_processing_s,
            "settings":{
                "source_file":Path(self.path_var.get()).name,
                "units":self.unit_var.get(),
                "layer":self.layer_var.get(),
                "horizontal_crs":self.crs_var.get().strip() or None,
                "max_edge_xy_m":self.edge_limit_applied,
                "overlap_policy":self.overlap_policy,
                "repair_mode":self.repair_mode.get(),
                "fill_source_holes":bool(self.repair_fill_holes.get()),
                "boundary_active":bool(self.boundary_active),
            },
            "environment":{
                "python":sys.version.split()[0],
                "numpy":np.__version__,
                "os":platform.system(),
                "os_release":platform.release(),
                "cpu_logical":os.cpu_count(),
            },
            "scope":"tempos dos workers; desenho de interface medido apenas na duracao geral do processamento",
        }
        log_file=manifest_path.parent/"terrain_execution_runs.jsonl"
        with log_file.open("a",encoding="utf-8") as file:
            file.write(json.dumps(execution,ensure_ascii=False,allow_nan=False)+"\n")
        return log_file

    def _set_diagnostic(self, text):
        self.diagnostic.configure(state="normal")
        self.diagnostic.delete("1.0", "end")
        self.diagnostic.insert("end", text)
        self.diagnostic.configure(state="disabled")

    def _inspect(self):
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("Arquivo ausente", "Selecione um arquivo DXF ou DAE.")
            return
        inspector = inspect_dae if Path(path).suffix.lower() == ".dae" else inspect_dxf
        self._background("inspect", lambda: inspector(path))

    def _import(self):
        path = self.path_var.get().strip()
        if not path:
            messagebox.showwarning("Arquivo ausente", "Selecione um arquivo DXF ou DAE.")
            return

        # Capturar todas as variáveis Tk na thread principal antes de iniciar o worker.
        layer = self.layer_var.get()
        units = self.unit_var.get()
        crs = self.crs_var.get().strip() or None
        selected_layer = None if layer == "(todas)" else layer
        importer = import_dae if Path(path).suffix.lower() == ".dae" else import_dxf
        self._background("import", lambda: importer(
            path, units=units, layer=selected_layer, crs=crs))

    def _draw(self):
        if self.mesh is None:
            return
        try:
            plot_terrain(self.mesh, self.figure, mode=self.mode_var.get(),
                         three_d=self.view_var.get() == "3D", show_edges=self.edges_var.get(),
                         exaggeration=float(self.vertical_var.get()),
                         flagged_faces=self.flagged_faces,
                         boundary=self.boundary)
            self.canvas.draw_idle()
        except Exception as e:
            messagebox.showerror("Falha na visualização", str(e))


    def _recompute(self):
        """Recomeça sempre da TIN importada, sem recortes acumulativos."""
        if self.original_mesh is None or self.busy:
            return
        limit = self.edge_limit_applied
        bound = self.boundary if self.boundary_active else None
        overlap_policy = self.overlap_policy
        overlap_max_removed = self.overlap_max_removed
        overlap_max_domain_loss = self.overlap_max_domain_loss
        original = self.original_mesh
        repair=self.repair_mode.get()
        fill_holes=bool(self.repair_fill_holes.get())
        chain=self._import_chain_start is not None
        progress_events=self.events
        def stage(pct,msg):
            # A importação e a validação formam uma tarefa contínua.
            effective=48+int(0.44*pct) if chain else int(.92*pct)
            progress_events.put(("stage",(effective,msg),None))
        self._background("process", lambda: process_mesh(
            original, max_edge_xy=limit, boundary=bound,
            overlap_policy=overlap_policy,
            overlap_max_removed_fraction=overlap_max_removed,
            overlap_max_domain_loss_fraction=overlap_max_domain_loss,
            repair=repair,fill_holes=fill_holes,
            progress_update=stage))

    def _open_boundary(self):
        if self.original_mesh is None:
            messagebox.showwarning("Sem superfície", "Importe a topografia antes de definir limites.")
            return
        win = tk.Toplevel(self)
        win.title("Delimitar e recortar TIN — DXF")
        win.geometry("570x390")
        win.transient(self)
        frame = ttk.Frame(win, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="DXF com polilinhas fechadas (LWPOLYLINE / POLYLINE)").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.boundary_path_var).pack(fill="x", pady=(3, 5))
        details = tk.StringVar(value="Selecione o DXF para consultar as camadas disponíveis.")

        def choose():
            name = filedialog.askopenfilename(parent=win, title="DXF de limites",
                                              filetypes=[("AutoCAD DXF", "*.dxf")])
            if name:
                self.boundary_path_var.set(name)
                try:
                    info = inspect_boundary_dxf(name)
                    details.set(f"Camadas: {info['layers']} | Unidade declarada: {info['declared_units']}")
                except Exception as exc:
                    details.set(f"Erro: {exc}")

        ttk.Button(frame, text="Selecionar DXF / examinar camadas", command=choose).pack(fill="x")
        ttk.Label(frame, textvariable=details, wraplength=535).pack(anchor="w", pady=(5, 9))
        ttk.Label(frame, text="Camadas externas (nomes exatos, separados por vírgula)").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.boundary_exterior_var).pack(fill="x", pady=(2, 6))
        ttk.Label(frame, text="Camadas de exclusão (opcional, separadas por vírgula)").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.boundary_exclusion_var).pack(fill="x", pady=(2, 6))
        ttk.Label(frame, text="Unidade das coordenadas do DXF de limites").pack(anchor="w")
        ttk.Combobox(frame, textvariable=self.boundary_units_var,
                     values=["m", "mm", "cm", "ft", "in", "km", "auto"],
                     state="readonly").pack(fill="x", pady=(2, 8))
        ttk.Label(frame, text="Limites e terreno devem usar o mesmo CRS e datum XY. "
                  "Em 3D, os limites são projetados no plano inferior; as cotas recortadas "
                  "são interpoladas na TIN.", wraplength=540,
                  foreground="#555555").pack(anchor="w", pady=(0, 8))

        def apply():
            filename = self.boundary_path_var.get().strip()
            exterior = [x.strip() for x in self.boundary_exterior_var.get().split(",") if x.strip()]
            exclusion = [x.strip() for x in self.boundary_exclusion_var.get().split(",") if x.strip()]
            if not filename or not exterior:
                messagebox.showwarning("Limites incompletos",
                                       "Selecione um DXF e informe a(s) camada(s) do perímetro.",
                                       parent=win)
                return
            units = self.boundary_units_var.get()
            crs = self.original_mesh.metadata.get("horizontal_crs")
            self._background("boundary", lambda: import_boundary_dxf(
                filename, exterior_layers=exterior, exclusion_layers=exclusion,
                units=units, crs=crs))
            win.destroy()

        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        ttk.Button(actions, text="Importar e aplicar", command=apply).pack(side="left", padx=(0, 5))
        def deactivate():
            self.boundary_active = False
            self._recompute()
            win.destroy()
        ttk.Button(actions, text="Desativar recorte", command=deactivate).pack(side="left", padx=5)
        ttk.Button(actions, text="Fechar", command=win.destroy).pack(side="right")

    def _open_overlaps(self):
        if self.original_mesh is None:
            messagebox.showwarning("Sem superfície", "Importe uma TIN antes de analisar sobreposições.")
            return
        win=tk.Toplevel(self)
        win.title("Controle de qualidade — faces sobrepostas em XY")
        win.geometry("620x515")
        win.transient(self)
        frame=ttk.Frame(win,padding=15)
        frame.pack(fill="both",expand=True)
        ttk.Label(frame,text="Resolver sobreposições entre triângulos",
                  font=("Arial",11,"bold")).pack(anchor="w")
        ttk.Label(frame,
                  text=("Triângulos podem cruzar-se em XY, embora a visualização 3D "
                        "pareça correta. A análise destaca as faces suspeitas "
                        "sem modificar o levantamento."),
                  wraplength=580).pack(anchor="w",pady=(8,12))
        ttk.Button(frame,text="Analisar e destacar faces conflitantes",
                   command=self._preview_overlaps).pack(fill="x",pady=(0,10))
        ttk.Label(frame,text="Política de exclusão",
                  font=("Arial",10,"bold")).pack(anchor="w",pady=(0,5))
        ttk.Label(frame,text=(
            "CONSERVADOR: elimina apenas ilhas ou faces com suporte topológico "
            "claramente inferior. Interrompe se houver ambiguidade."),
                  wraplength=580).pack(anchor="w",pady=(0,8))
        ttk.Button(frame,text="Aplicar filtro conservador",
                   command=lambda: self._apply_overlaps("safe")).pack(fill="x",pady=2)
        ttk.Label(frame,text=(
            "HEURÍSTICO EXPERIMENTAL: decide pela continuidade e "
            "área. Não garante a topografia física correta: examine a saída."),
                  wraplength=580,foreground="#7a4910").pack(anchor="w",pady=(10,8))
        limit_frame=ttk.Frame(frame)
        limit_frame.pack(fill="x",pady=(0,6))
        ttk.Label(limit_frame,text="Máximo de faces removidas (%)").grid(row=0,column=0,sticky="w")
        ttk.Entry(limit_frame,textvariable=self.overlap_max_removed_var,width=10).grid(
            row=1,column=0,sticky="w",padx=(0,25))
        ttk.Label(limit_frame,text="Perda máxima de área XY (%)").grid(row=0,column=1,sticky="w")
        ttk.Entry(limit_frame,textvariable=self.overlap_max_domain_loss_var,width=10).grid(
            row=1,column=1,sticky="w")
        ttk.Label(frame,text=(
            "Limites são travas de segurança; não são metas de exclusão. "
            "O filtro será interrompido ao excedê-los."),
                  wraplength=580,foreground="#555555").pack(anchor="w",pady=(0,5))
        ttk.Button(frame,text="Aplicar filtro heurístico experimental…",
                   command=lambda: self._apply_overlaps("heuristic")).pack(fill="x",pady=2)
        buttons=ttk.Frame(frame)
        buttons.pack(fill="x",pady=(12,0))
        ttk.Button(buttons,text="Desativar filtro XY",
                   command=self._deactivate_overlaps).pack(side="left")
        ttk.Button(buttons,text="Fechar",
                   command=win.destroy).pack(side="right")

    def _preview_overlaps(self):
        if self.original_mesh is None or self.busy:
            return
        original=self.original_mesh
        def examine():
            pairs=find_overlap_conflicts(original)
            flagged=np.zeros(original.n_faces,dtype=bool)
            for pair in pairs:
                flagged[pair.a]=True
                flagged[pair.b]=True
            return overlap_summary(original,pairs), flagged
        self._background("overlap_audit",examine)

    def _apply_overlaps(self, policy):
        if self.original_mesh is None or self.busy:
            return
        try:
            removed=float(self.overlap_max_removed_var.get().strip().replace(",", "."))/100
            domain=float(self.overlap_max_domain_loss_var.get().strip().replace(",", "."))/100
            if not (np.isfinite(removed) and np.isfinite(domain) and
                    0 <= removed < 1 and 0 <= domain < 1):
                raise ValueError("Limites devem estar entre 0 e 100%, excluindo 100")
        except ValueError:
            messagebox.showwarning(
                "Limites inválidos",
                "Informe percentuais entre 0 e 100 (sem incluir 100).",
                parent=self)
            return
        if policy == "heuristic":
            approved=messagebox.askyesno(
                "Filtro XY experimental",
                "Esta opção escolhe automaticamente quais triângulos manter "
                "usando conectividade. A decisão não garante a altitude "
                "topográfica correta nas regiões conflitantes.\n\n"
                "Os arquivos originais serão preservados. "
                "A TIN modificada poderá ser exportada como 'filtrado'. "
                "Confirma a aplicação experimental?",
                parent=self)
            if not approved:
                return
        self.overlap_policy=policy
        self.repair_mode.set("off")  # legado somente para diagnóstico
        self.overlap_max_removed=removed
        self.overlap_max_domain_loss=domain
        self._recompute()

    def _deactivate_overlaps(self):
        self.overlap_policy=None
        self.repair_mode.set("auto")
        self._recompute()

    def _open_reconstruction(self):
        if self.original_mesh is None:
            messagebox.showwarning("Sem superfície", "Importe a TIN antes do diagnóstico.")
            return
        win=tk.Toplevel(self)
        win.title("Reconstrução da superfície topográfica 2,5D")
        win.geometry("660x375")
        win.transient(self)
        frm=ttk.Frame(win,padding=15)
        frm.pack(fill="both",expand=True)
        ttk.Label(frm,text="TIN contínua, sem sobreposições e sem vazios internos",
                  font=("Arial",11,"bold")).pack(anchor="w",pady=(0,9))
        ttk.Label(frm,text=(
            "Modo Automático: avalia sobreposições e vazios; preserva a TIN "
            "original quando válida e reconstrói a triangulação quando necessário. "
            "Modo Sempre: refaz a triangulação mesmo sem conflitos."),
            wraplength=610).pack(anchor="w",pady=(0,7))
        ttk.Radiobutton(frm,text="Automático (recomendado)",
                        variable=self.repair_mode,value="auto").pack(anchor="w")
        ttk.Radiobutton(frm,text="Sempre reconstruir",
                        variable=self.repair_mode,value="always").pack(anchor="w")
        ttk.Checkbutton(frm,text="Preencher vazios interiores inferidos do DAE "
                        "(exceto exclusões expressas no perímetro DXF)",
                        variable=self.repair_fill_holes).pack(anchor="w",pady=(8,8))
        ttk.Label(frm,text=(
            "Limites: usa o contorno XY inferido das faces ou, quando escolhido, "
            "o perímetro DXF. A reconstrução preserva pontos XYZ sempre que "
            "possível e registra as cotas conflitantes/interpoladas. "
            "A continuidade geométrica não assegura precisão altimétrica."),
            wraplength=610,foreground="#6b4a17").pack(anchor="w",pady=(5,10))
        ttk.Button(frm,text="Diagnosticar e reconstruir",
                   command=self._activate_reconstruction).pack(fill="x")
        ttk.Button(frm,text="Fechar",command=win.destroy).pack(anchor="e",pady=(10,0))

    def _activate_reconstruction(self):
        self.overlap_policy=None
        self._recompute()

    def _open_quality(self):
        if self.original_mesh is None:
            messagebox.showwarning("Sem superfície", "Importe um DXF ou DAE antes de analisar a TIN.")
            return
        stats = long_edge_summary(self.original_mesh)
        win = tk.Toplevel(self)
        win.title("Controle de qualidade — arestas horizontais")
        win.geometry("495x290")
        win.transient(self)
        frame = ttk.Frame(win, padding=15)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Diagnóstico da malha ORIGINAL",
                  font=("Arial", 11, "bold")).pack(anchor="w")
        ttk.Label(frame, text=(
            f"Faces: {stats['faces']:,}   "
            f"Mediana da maior aresta: {stats['median_max_edge_xy_m']:.2f} m\n"
            f"Percentil 95: {stats['p95_max_edge_xy_m']:.2f} m   "
            f"Percentil 99: {stats['p99_max_edge_xy_m']:.2f} m\n"
            f"Maior aresta observada: {stats['max_edge_xy_m']:.2f} m"
        )).pack(anchor="w", pady=(8, 12))
        ttk.Label(frame, text="Limite máximo de aresta horizontal (metros):").pack(anchor="w")
        ttk.Entry(frame, textvariable=self.edge_limit_var).pack(fill="x", pady=(2, 5))
        ttk.Label(frame, text=(
            "O limite é definido manualmente. Destacar não remove faces.\n"
            "Filtrar cria outra TIN em memória; Restaurar recupera a original."
        ), foreground="#555555").pack(anchor="w", pady=(0, 8))
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Destacar", command=self._preview_long_edges).pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text="Filtrar", command=self._apply_long_edges).pack(side="left", padx=5)
        ttk.Button(buttons, text="Desativar filtro", command=self._restore_original).pack(side="left", padx=5)
        ttk.Button(buttons, text="Fechar", command=win.destroy).pack(side="right")

    def _edge_limit(self):
        try:
            value = float(self.edge_limit_var.get().strip().replace(",", "."))
            if not (np.isfinite(value) and value > 0):
                raise ValueError()
            return value
        except ValueError:
            messagebox.showwarning("Limite inválido", "Informe um comprimento positivo em metros.")
            return None

    def _preview_long_edges(self):
        if self.original_mesh is None:
            return
        limit = self._edge_limit()
        if limit is None:
            return
        stats = long_edge_summary(self.original_mesh, limit)
        self.mesh = self.original_mesh
        self.flagged_faces = flag_long_edges(self.original_mesh, limit)
        self._draw()
        self.status_var.set(
            f"Suspeitos destacados em laranja: {stats['flagged_faces']} faces "
            f"({stats['flagged_area_xy_m2']:.1f} m²) com aresta XY > {limit:g} m. "
            "Nenhuma face removida."
        )

    def _apply_long_edges(self):
        if self.original_mesh is None:
            return
        limit = self._edge_limit()
        if limit is None:
            return
        self.edge_limit_applied = limit
        self._recompute()

    def _restore_original(self):
        if self.original_mesh is None:
            return
        self.edge_limit_applied = None
        self._recompute()

    def _save_png(self):
        if self.mesh is None:
            messagebox.showwarning("Sem superfície", "Importe um TIN primeiro.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("Imagem PNG", "*.png")])
        if path:
            self.figure.savefig(path, dpi=160)
            self.status_var.set(f"Imagem salva: {path}")

    def _save_tin(self):
        if self.mesh is None or self.busy:
            messagebox.showwarning("Sem superfície pronta",
                                   "Conclua a importação/reconstrução antes de exportar.")
            return
        folder = filedialog.askdirectory(title="Selecionar pasta para exportar TIN")
        if folder:
            original=self.original_mesh
            current=self.mesh
            bound=self.boundary if self.boundary_active else None
            repair_mode=self.repair_mode.get()
            events=self.events
            def prepare_and_export():
                events.put(("stage",(15,"Verificando consistência do domínio"),None))
                needs=diagnose_surface(current,boundary=bound)
                validated=current.metadata.get("reconstruction_validation",{}).get("status")=="valid_geometry"
                exclusions=any(
                    op.get("operation")=="clip_polygon_xy" and
                    op.get("boundary",{}).get("exclusion_layers")
                    for op in current.metadata.get("processing_history",[]))
                unexpected=(needs["xy_overlap_pairs"] or
                            (needs["inferred_source_interior_holes"] and
                             not exclusions and not validated))
                if unexpected:
                    # Nunca exportar uma TIN incompleta; não confundir
                    # exclusões legítimas com vazios não documentados.
                    if repair_mode=="off":
                        raise ValueError(
                            "A superfície possui vazios/overlaps. Reconstrua "
                            "antes de exportar: use o modo Automático.")
                    raise ValueError(
                        "A superfície ainda está incompleta. Execute e valide "
                        "a reconstrução antes da exportação.")
                events.put(("stage",(55,"Gravando TIN e manifesto padronizado"),None))
                saved=export_dataset(folder,original,current)
                events.put(("stage",(95,"Verificando os arquivos exportados"),None))
                return saved
            self._background("export",prepare_and_export)


def main():
    TerrainApp().mainloop()


if __name__ == "__main__":
    main()
