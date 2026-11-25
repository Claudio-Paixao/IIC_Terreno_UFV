"""Interface local E01A: formulário, reprocessamento, imagens e tabela.

Executada somente quando 'python -m solar_iic' é chamado sem argumentos ou
explicitamente com --gui. Execuções CLI e importações de API não criam janela.
"""
from __future__ import annotations

# O backend Agg gera PNG sem acessar o Tk fora da thread principal.
import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import gc
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib import image as mpimg

from .resolution import ResolutionConfig
from .workflow import RunRequest, run_e01a, render_output_figures, RunOutput
from .history import load_last_valid, newest_last_valid


MODE_LABELS = {
    "Automático — maior h admissível": "auto",
    "Fixo — validar um h escolhido": "fixed",
    "Orçamento — menor h com limite de células": "budget",
}


class IICWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("IIC · E01A — Grade regular / TIN")
        root.geometry("1300x850")
        root.minsize(950,650)
        self.messages: queue.Queue = queue.Queue()
        self.running = False
        self.progress_pct=tk.DoubleVar(value=0)
        self.progress_text=tk.StringVar(value="Sem processamento")
        self.manual_out = False
        self._restoring = False
        self.field_inputs = {}
        self.field_labels = {}
        self.vars = {
            "manifest": tk.StringVar(),
            "out": tk.StringVar(),
            "artifact": tk.StringVar(value="Ativo no manifesto"),
            "mode": tk.StringVar(value="Orçamento — cobertura-alvo e máximo de células"),
            "h": tk.StringVar(value="2.5"),
            "min_h": tk.StringVar(value="0.50"),
            "max_h": tk.StringVar(value="5.00"),
            "precision": tk.StringVar(value="0.05"),
            "rmse": tk.StringVar(value="0.10"),
            "p99": tk.StringVar(value="0.20"),
            "max_error": tk.StringVar(value="0.50"),
            "coverage": tk.StringVar(value="0.99"),
            "component_coverage": tk.StringVar(value="0.90"),
            "cells": tk.StringVar(value="40000"),
            "samples": tk.StringVar(value="8192"),
            "seed": tk.StringVar(value="2026"),
        }
        self._build()
        self.vars["mode"].trace_add("write",lambda *_: self._on_mode_change())
        self._update_fields()
        root.after(100,self._poll)

    def _build(self):
        outer = ttk.Panedwindow(self.root, orient="horizontal")
        outer.pack(fill="both",expand=True,padx=8,pady=8)
        sidebar = ttk.Frame(outer, width=345)
        outer.add(sidebar,weight=0)
        center = ttk.Frame(outer)
        outer.add(center,weight=1)
        scroll = tk.Canvas(sidebar, highlightthickness=0, width=340)
        vs = ttk.Scrollbar(sidebar, orient="vertical",command=scroll.yview)
        scroll.configure(yscrollcommand=vs.set)
        scroll.pack(side="left",fill="both",expand=True)
        vs.pack(side="right",fill="y")
        form = ttk.Frame(scroll,padding=(5,5,10,10))
        formid = scroll.create_window((0,0),window=form,anchor="nw")
        form.bind("<Configure>",lambda _: scroll.configure(scrollregion=scroll.bbox("all")))
        scroll.bind("<Configure>",lambda e: scroll.itemconfigure(formid,width=e.width))
        form.columnconfigure(0,weight=1)
        r=0
        ttk.Label(form,text="TIN exportada pelo módulo topográfico",font=("Segoe UI",10,"bold")).grid(row=r,column=0,sticky="w",pady=(0,4));r+=1
        self._row_with_browse(form,r,"Manifesto *.manifest.json","manifest",self._choose_manifest);r+=1
        self._row_with_browse(form,r,"Pasta de resultados","out",self._choose_out);r+=1
        ttk.Label(form,text="Artefato TIN").grid(row=r,column=0,sticky="w");r+=1
        ttk.Combobox(form,values=["Ativo no manifesto","original","filtrado","recortado","filtrado.recortado","reconstruido"],state="readonly",textvariable=self.vars["artifact"]).grid(row=r,column=0,sticky="ew",pady=(0,7));r+=1
        ttk.Separator(form,orient="horizontal").grid(row=r,column=0,sticky="ew",pady=6);r+=1
        ttk.Label(form,text="Modo de escolha da resolução",font=("Segoe UI",10,"bold")).grid(row=r,column=0,sticky="w");r+=1
        self.mode_combo=ttk.Combobox(form,values=list(MODE_LABELS),state="readonly",textvariable=self.vars["mode"])
        self.mode_combo.grid(row=r,column=0,sticky="ew",pady=(0,6));r+=1
        fields=[("h", "Lado fixo h (m) — modo fixo"),
                ("min_h","Menor h investigado (m)"),("max_h","Maior h investigado (m)"),
                ("precision","Precisão da busca em h (m)"),
                ("coverage","Cobertura bilinear mínima (0–1)"),
                ("component_coverage","Cobertura mínima por componente (0–1)"),
                ("cells","Máximo de células no retângulo"),
                ("rmse","Tolerância RMSE (m)"),("p99","Tolerância P99 (m)"),
                ("max_error","Tolerância erro máximo (m)"),
                ("samples","Pontos de avaliação"),("seed","Semente reprodutível")]
        for key,title in fields:
            label=ttk.Label(form,text=title)
            label.grid(row=r,column=0,sticky="w",pady=(3,0));r+=1
            field=tk.Entry(form,textvariable=self.vars[key],relief="solid",bd=1)
            field.grid(row=r,column=0,sticky="ew");r+=1
            self.field_inputs[key]=field
            self.field_labels[key]=label
        ttk.Label(form,text="No orçamento, h depende apenas das células;\ncobertura e erros são verificados depois.",
                  foreground="#555555",justify="left").grid(row=r,column=0,sticky="w",pady=8);r+=1
        self.run_btn=ttk.Button(form,text="Processar / Reprocessar terreno",command=self.run)
        self.run_btn.grid(row=r,column=0,sticky="ew",pady=(10,4));r+=1
        self.status=tk.StringVar(value="Selecione um manifesto TIN e processe.")
        ttk.Label(center,textvariable=self.status,anchor="w").pack(fill="x",pady=(0,5))
        ttk.Progressbar(center,mode="determinate",maximum=100,
                        variable=self.progress_pct).pack(fill="x",pady=(0,2))
        ttk.Label(center,textvariable=self.progress_text,anchor="w").pack(
            fill="x",pady=(0,7))
        self.notebook=ttk.Notebook(center)
        self.notebook.pack(fill="both",expand=True)
        self.picture_tabs={}
        for title in ("Comparação TIN × grade","Cobertura e erro"):
            tab=ttk.Frame(self.notebook)
            self.notebook.add(tab,text=title)
            fig=Figure(figsize=(8.5,5.5),dpi=95)
            ax=fig.add_subplot(111)
            ax.axis("off")
            ax.text(.5,.5,"Execute o processamento para visualizar o resultado.",
                    ha="center",va="center",transform=ax.transAxes)
            canvas=FigureCanvasTkAgg(fig,master=tab)
            canvas.draw()
            toolbar=NavigationToolbar2Tk(canvas,tab,pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side="bottom",fill="x")
            canvas.get_tk_widget().pack(side="top",fill="both",expand=True)
            self.picture_tabs[title]=(fig,ax,canvas)
        tab=ttk.Frame(self.notebook)
        self.notebook.add(tab,text="Tabela de resoluções")
        cols=("h","aprovado","cobertura","rmse","p99","max","total","validos","motivo")
        self.tree=ttk.Treeview(tab,columns=cols,show="headings")
        labels=("h (m)","Aprovado","Cobertura (%)","RMSE (m)","P99 (m)","Máximo (m)","Células","Bilineares","Motivo")
        widths=(75,72,105,100,100,100,80,85,250)
        for col,label,width in zip(cols,labels,widths):
            self.tree.heading(col,text=label)
            self.tree.column(col,width=width,stretch=(col=="motivo"),anchor="w" if col=="motivo" else "e")
        self.tree.tag_configure("selected",background="#d8ecdc")
        table_scroll=ttk.Scrollbar(tab,orient="vertical",command=self.tree.yview)
        table_x=ttk.Scrollbar(tab,orient="horizontal",command=self.tree.xview)
        self.tree.configure(yscrollcommand=table_scroll.set,xscrollcommand=table_x.set)
        self.tree.pack(side="left",fill="both",expand=True)
        table_scroll.pack(side="right",fill="y")
        table_x.pack(side="bottom",fill="x")
        self.summary = tk.StringVar(value="Sem processamento")
        ttk.Label(center,textvariable=self.summary,anchor="w",wraplength=990).pack(fill="x",pady=(7,1))

    def _row_with_browse(self,form,row,title,key,callback):
        wrap=ttk.Frame(form)
        wrap.grid(row=row,column=0,sticky="ew",pady=(0,7))
        wrap.columnconfigure(0,weight=1)
        ttk.Label(wrap,text=title).grid(row=0,column=0,columnspan=2,sticky="w")
        entry=ttk.Entry(wrap,textvariable=self.vars[key])
        entry.grid(row=1,column=0,sticky="ew")
        if key=="manifest":
            entry.bind("<Return>",lambda _: self._manifest_selected())
            entry.bind("<FocusOut>",lambda _: self._manifest_selected())
        if key=="out":
            entry.bind("<Return>",lambda _: self._load_newest())
        ttk.Button(wrap,text="...",width=4,command=callback).grid(row=1,column=1,padx=(4,0))

    def _choose_manifest(self):
        path=filedialog.askopenfilename(parent=self.root,title="Selecionar manifesto da TIN",
                                        filetypes=[("Manifestos TIN","*.manifest.json"),("JSON","*.json")])
        if path:
            self.vars["manifest"].set(path)
            self._manifest_selected()

    def _choose_out(self):
        target=filedialog.askdirectory(parent=self.root,title="Selecionar pasta de resultados")
        if target:
            self.vars["out"].set(target)
            self.manual_out=True
            self._load_newest()

    def _clear_results(self, message="Nenhum resultado aprovado disponível."):
        """Nunca deixar figura de outro terreno/modo visível como se fosse atual."""
        self.summary.set(message)
        for row in self.tree.get_children():
            self.tree.delete(row)
        for fig,ax,canvas in self.picture_tabs.values():
            ax.clear()
            ax.axis("off")
            ax.text(.5,.5,message,transform=ax.transAxes,ha="center",va="center",
                    wrap=True)
            canvas.draw_idle()

    def _manifest_selected(self):
        path=Path(self.vars["manifest"].get())
        if not path.is_file():
            return
        if not self.manual_out:
            folder=Path("data/output/iic")/path.name.replace(".manifest.json","")/"e01a"
            self.vars["out"].set(str(folder))
        self._load_newest()

    def _update_fields(self):
        mode=MODE_LABELS.get(self.vars["mode"].get(),"budget")
        common={"coverage","component_coverage","rmse","p99","max_error","samples","seed"}
        enabled=common | ({"h","cells"} if mode=="fixed" else
                          {"cells"} if mode=="budget" else
                          {"min_h","max_h","precision","cells"})
        primary={"h"} if mode=="fixed" else {"cells"} if mode=="budget" else {"min_h","max_h"}
        for key, widget in self.field_inputs.items():
            active=key in enabled
            widget.configure(state="normal" if active else "disabled",
                             bg="#fff1c9" if active and key in primary else
                                "#ffffff" if active else "#eaedef",
                             disabledbackground="#eaedef")
            self.field_labels[key].configure(foreground="#1d405d" if active else "#858b92")

    def _apply_report_params(self, report):
        cfg=report.get("config",{})
        names={"min_h":"min_h_m","max_h":"max_h_m","precision":"h_precision_m",
               "rmse":"max_rmse_m","p99":"max_p99_m","max_error":"max_abs_error_m",
               "coverage":"min_coverage","component_coverage":"min_component_coverage",
               "cells":"max_cells","samples":"sample_count","seed":"seed"}
        self._restoring=True
        try:
            for widget, source in names.items():
                if source in cfg:
                    self.vars[widget].set(str(cfg[source]))
            if report.get("mode")=="fixed" and report.get("selected"):
                self.vars["h"].set(str(report["selected"]["h_m"]))
            if report.get("artifact") in ("original","filtrado","recortado","filtrado.recortado","reconstruido"):
                self.vars["artifact"].set(report["artifact"])
            name=next((label for label,mode in MODE_LABELS.items()
                       if mode==report.get("mode")),None)
            if name:
                self.vars["mode"].set(name)
        finally:
            self._restoring=False
            self._update_fields()

    def _load_newest(self):
        path=Path(self.vars["manifest"].get())
        out=Path(self.vars["out"].get()) if self.vars["out"].get() else None
        if not path.is_file() or out is None:
            return
        latest=newest_last_valid(out,path)
        if latest:
            _,result=latest
            self._apply_report_params(result.report)
            self._populate(result)
            self.status.set(f"Último resultado aprovado recuperado: {result.report_path}")
            return
        self._clear_results("Nenhum resultado aprovado compatível com este manifesto.")
        # Compatibilidade com resultados anteriores à implementação dos snapshots.
        legacy=out/"e01a_report.json"
        if legacy.is_file():
            try:
                import json, hashlib
                report=json.loads(legacy.read_text(encoding="utf-8"))
                if report.get("manifest_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                    return
                if not (report.get("selected") and report["selected"].get("feasible")):
                    return
                report.setdefault("mode","auto")
                report.setdefault("selected_h_is_feasible",True)
                result=RunOutput(report,legacy,out/"e01a_candidates.csv",
                                 out/"e01a_regular_surface.npz",
                                 out/"e01a_comparison.png",
                                 out/"e01a_diagnostics.png",0)
                self._apply_report_params(report)
                self._populate(result)
                self.status.set("Resultado anterior carregado; nova execução criará histórico por modo.")
            except (OSError, ValueError, KeyError):
                return

    def _on_mode_change(self):
        self._update_fields()
        if self._restoring or self.running:
            return
        manifest=Path(self.vars["manifest"].get())
        out=Path(self.vars["out"].get()) if self.vars["out"].get() else None
        mode=MODE_LABELS.get(self.vars["mode"].get())
        if out is None or not manifest.is_file() or mode is None:
            return
        result=load_last_valid(out,manifest,mode)
        if result is not None:
            self._apply_report_params(result.report)
            self._populate(result)
            self.status.set(f"Resultado salvo do modo {mode} recuperado sem recalcular.")
        else:
            self._clear_results(f"Nenhuma execução válida arquivada para {mode}.")
            self.status.set(f"Não há execução válida arquivada para {mode}; configure e processe.")

    def apply_preset(self, preset: dict):
        """Valores CLI incompletos passam à GUI sem iniciar processamento."""
        self._restoring=True
        try:
            for key,value in preset.items():
                if key in self.vars and value is not None and key!="mode":
                    self.vars[key].set(str(value))
            if "mode" in preset:
                name=next((label for label,code in MODE_LABELS.items()
                           if code==preset["mode"]),None)
                if name:
                    self.vars["mode"].set(name)
        finally:
            self._restoring=False
        if self.vars["manifest"].get():
            self._manifest_selected()
        self._update_fields()

    def _request(self):
        v=self.vars
        try:
            mode=MODE_LABELS[v["mode"].get()]
            cfg=ResolutionConfig(
                min_h_m=float(v["min_h"].get()) if mode=="auto" else .5,
                max_h_m=float(v["max_h"].get()) if mode=="auto" else 5.,
                h_precision_m=float(v["precision"].get()) if mode=="auto" else .05,
                max_rmse_m=float(v["rmse"].get()), max_p99_m=float(v["p99"].get()),
                max_abs_error_m=float(v["max_error"].get()),
                min_coverage=float(v["coverage"].get()),
                min_component_coverage=float(v["component_coverage"].get()),
                sample_count=int(v["samples"].get()), seed=int(v["seed"].get()),
                max_cells=int(v["cells"].get()))
            h=float(v["h"].get()) if mode=="fixed" else None
            manifest=Path(v["manifest"].get())
            if not manifest.is_file():
                raise ValueError("Escolha um manifesto .manifest.json existente")
            out=Path(v["out"].get())
            if not v["out"].get().strip():
                raise ValueError("Informe uma pasta de resultados")
            artifact=None if v["artifact"].get()=="Ativo no manifesto" else v["artifact"].get()
            return RunRequest(manifest,out,cfg,mode,h,artifact)
        except (ValueError,KeyError) as exc:
            raise ValueError(f"Confira os parâmetros: {exc}") from exc

    def _set_progress(self,pct,message):
        pct=max(0,min(100,int(pct)))
        self.progress_pct.set(max(self.progress_pct.get(),pct))
        self.progress_text.set(f"{int(self.progress_pct.get())}% — {message}")

    def run(self):
        if self.running:
            return
        try:
            request=self._request()
        except ValueError as exc:
            messagebox.showerror("Configuração inválida",str(exc),parent=self.root)
            return
        self.running=True
        self.progress_pct.set(0)
        self.progress_text.set("0% — Iniciando E01A")
        self.run_btn.configure(state="disabled")
        self.status.set("Iniciando... os resultados anteriores permanecerão disponíveis até o término.")
        # Coletar PhotoImage/objetos Tk na thread principal, nunca no worker.
        gc.collect()
        def worker():
            try:
                output=run_e01a(
                    request,progress=lambda text: self.messages.put(("progress",text)),
                    render_plots=False,
                    progress_update=lambda pct,msg:self.messages.put(("progress_pct",(pct,msg))))
                self.messages.put(("done",(output,request)))
            except Exception as exc:
                self.messages.put(("error",f"{type(exc).__name__}: {exc}"))
        threading.Thread(target=worker,name="IIC-E01A",daemon=True).start()

    def _poll(self):
        try:
            while True:
                what,data=self.messages.get_nowait()
                if what=="progress":
                    self.status.set(data)
                elif what=="progress_pct":
                    self._set_progress(*data)
                elif what=="done":
                    output, request = data
                    self.status.set("Renderizando as figuras na thread da interface...")
                    self._set_progress(93,"Gerando visualizações na interface")
                    self.root.update_idletasks()
                    try:
                        render_output_figures(request, output,
                                              progress_update=self._set_progress)
                        self._populate(output)
                    except Exception as exc:
                        self._populate(output)
                        messagebox.showerror("Gráfico da E01A",
                          f"Resultados numéricos salvos, mas a figura falhou: {exc}",
                          parent=self.root)
                    finally:
                        self._set_progress(100,"Execução finalizada" if output.exit_code==0
                                           else "Execução concluída sem critérios atendidos")
                        self.running=False
                        self.run_btn.configure(state="normal")
                elif what=="error":
                    self.running=False
                    self.run_btn.configure(state="normal")
                    self.progress_text.set(
                        f"{int(self.progress_pct.get())}% — Interrompido por erro")
                    self.status.set("Falha ao processar — parâmetros preservados para correção.")
                    messagebox.showerror("Falha da E01A",data,parent=self.root)
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(120,self._poll)

    def _populate(self, output):
        report=output.report
        sel=report.get("selected")
        tag="atendida" if report.get("selected_h_is_feasible") else "NÃO atendida"
        spatial=report.get("domain_coverage")
        spatial_label=(f" | domínio geométrico {100*spatial['domain_coverage']:.3f}%"
                       f" | parciais {spatial['partial_cells']}" if spatial else "")
        selected_label=(f"h={sel['h_m']:.5f} m | cobertura bilinear {100*sel['coverage']:.3f}%"
                        if sel else "nenhum h encontrado")
        self.summary.set(f"{report['mode']} · {report['search_status']} · {selected_label} · meta {tag}"
                         f"{spatial_label} | {len(report['candidates'])} avaliações")
        execution=report.get("execution",{})
        elapsed=execution.get("elapsed_s")
        duration=f" | tempo de processamento: {elapsed:.2f} s" if elapsed is not None else ""
        self.status.set(f"Relatório salvo: {output.report_path} "
                        f"(código: {output.exit_code}){duration}")
        for row in self.tree.get_children():
            self.tree.delete(row)
        for c in sorted(report["candidates"],key=lambda c:c["h_m"],reverse=True):
            show=lambda v: "—" if v is None else f"{v:.5f}"
            chosen=sel and abs(c["h_m"]-sel["h_m"])<=1e-11
            self.tree.insert("","end",values=(f"{c['h_m']:.5f}","Sim" if c["feasible"] else "Não",
                f"{100*c['coverage']:.3f}",show(c["rmse_m"]),show(c["p99_abs_error_m"]),
                show(c["max_abs_error_m"]),c["total_cells"],c["valid_cells"],c["reason"]),
                tags=("selected",) if chosen else ())
        for name,path in [("Comparação TIN × grade",output.figure_path),
                          ("Cobertura e erro",output.diagnostic_path)]:
            fig,ax,canvas=self.picture_tabs[name]
            ax.clear()
            ax.axis("off")
            if path is not None and Path(path).is_file():
                im=mpimg.imread(path)
                ax.imshow(im,interpolation="nearest")
                ax.set_aspect("equal",adjustable="box")
            else:
                ax.text(.5,.5,"Sem imagem: não foi possível construir a grade neste processamento.",
                        transform=ax.transAxes,ha="center",va="center")
            fig.tight_layout(pad=.1)
            canvas.draw_idle()
        self.notebook.select(0)


def main(preset: dict | None = None):
    root=tk.Tk()
    window=IICWindow(root)
    if preset:
        window.apply_preset(preset)
    root.mainloop()
    return 0