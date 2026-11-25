"""Interface E01B; processamento em worker e widgets somente na thread Tk."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.image import imread

from .features import FeatureConfig
from .features_workflow import FeatureRequest, run_e01b
from .features_sources import discover_e01a, default_e01b_dir


class FeaturesWindow:
    def __init__(self,root:tk.Tk):
        self.root=root
        self.root.title("IIC — E01B | Atributos espaciais multiescala")
        self.root.geometry("1160x790")
        self.root.minsize(960,620)
        self.events=queue.Queue()
        self.running=False
        self.progress_pct=tk.DoubleVar(value=0)
        self.progress_text=tk.StringVar(value="Sem processamento")
        self.e01a_process=None
        self._probe_sequence=0
        self.fields={}
        self.manual_out=False
        self._probe_key=None
        self.source_text=tk.StringVar(value="A E01A será localizada automaticamente após selecionar o manifesto.")
        self.vars={
            "manifest":tk.StringVar(), "out":tk.StringVar(),
            "artifact":tk.StringVar(value="Ativo no manifesto"),
            "length":tk.StringVar(), "width":tk.StringVar(),
            "orientation":tk.StringVar(value="90 — comprimento Leste–Oeste"),
            "medium_mode":tk.StringVar(value="Células"),
            "medium":tk.StringVar(value="5"),
            "factor_l":tk.StringVar(value="3"),
            "factor_w":tk.StringVar(value="3"),
        }
        self._build()
        root.after(100,self._poll)

    def _path_field(self,parent,row,label,key,choose):
        outer=ttk.Frame(parent)
        outer.grid(row=row,column=0,sticky="ew",pady=(0,7))
        outer.columnconfigure(0,weight=1)
        ttk.Label(outer,text=label).grid(row=0,column=0,columnspan=2,sticky="w")
        entry=ttk.Entry(outer,textvariable=self.vars[key])
        entry.grid(row=1,column=0,sticky="ew")
        if key=="manifest":
            entry.bind("<Return>",lambda _:self._manifest_selected())
            entry.bind("<FocusOut>",lambda _:self._manifest_selected())
        ttk.Button(outer,text="...",width=4,command=choose).grid(row=1,column=1,padx=(4,0))
        return row+1

    def _choose_file(self,key,filetypes):
        chosen=filedialog.askopenfilename(filetypes=filetypes)
        if chosen:
            self.vars[key].set(chosen)
            if key=="manifest":
                self._manifest_selected()

    def _build(self):
        panel=ttk.Panedwindow(self.root,orient="horizontal")
        panel.pack(fill="both",expand=True,padx=8,pady=8)
        left=ttk.Frame(panel,width=350,padding=5)
        panel.add(left,weight=0)
        left.columnconfigure(0,weight=1)
        canvas=tk.Canvas(left,highlightthickness=0,width=325)
        sc=ttk.Scrollbar(left,orient="vertical",command=canvas.yview)
        canvas.configure(yscrollcommand=sc.set)
        canvas.grid(row=0,column=0,sticky="nsew")
        sc.grid(row=0,column=1,sticky="ns")
        left.rowconfigure(0,weight=1)
        form=ttk.Frame(canvas,padding=4)
        canvas.create_window((0,0),window=form,anchor="nw",tags="form")
        form.columnconfigure(0,weight=1)
        form.bind("<Configure>",lambda e:canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",lambda e:canvas.itemconfigure("form",width=e.width))
        r=0
        ttk.Label(form,text="Seleção da topografia",font=("Segoe UI",10,"bold")).grid(row=r,column=0,sticky="w",pady=(0,9));r+=1
        r=self._path_field(form,r,"Manifesto TIN (*.manifest.json)","manifest",
                           lambda:self._choose_file("manifest",[("Manifesto","*.manifest.json"),("JSON","*.json")]))
        ttk.Label(form,text="E01A vinculada ao manifesto (seleção automática):",
                  wraplength=300).grid(row=r,column=0,sticky="w");r+=1
        ttk.Label(form,textvariable=self.source_text,wraplength=300,
                  foreground="#375c73").grid(row=r,column=0,sticky="w",pady=(0,9));r+=1
        r=self._path_field(form,r,"Diretório de resultados E01B (destino)","out",
                           lambda:self._choose_dir())
        ttk.Label(form,text="Artefato TIN").grid(row=r,column=0,sticky="w");r+=1
        artifact_combo=ttk.Combobox(
            form,textvariable=self.vars["artifact"],state="readonly",
            values=("Ativo no manifesto","original","filtrado","recortado",
                    "filtrado.recortado","reconstruido"))
        artifact_combo.grid(row=r,column=0,sticky="ew",pady=(0,9));r+=1
        artifact_combo.bind("<<ComboboxSelected>>",lambda _:self._manifest_selected())
        self.e01a_button=ttk.Button(
            form,text="Gerar / atualizar grade E01A",
            command=self._launch_e01a)
        self.e01a_button.grid(row=r,column=0,sticky="ew",pady=(0,5));r+=1
        self.probe_button=ttk.Button(
            form,text="Verificar novamente a grade E01A",
            command=self._manifest_selected)
        self.probe_button.grid(row=r,column=0,sticky="ew",pady=(0,7));r+=1
        ttk.Separator(form).grid(row=r,column=0,sticky="ew",pady=5);r+=1
        ttk.Label(form,text="Dimensões da mesa virtual",font=("Segoe UI",10,"bold")).grid(row=r,column=0,sticky="w",pady=(4,8));r+=1
        for key,label in (("length","Comprimento (m)"),("width","Largura (m)")):
            ttk.Label(form,text=label).grid(row=r,column=0,sticky="w");r+=1
            ttk.Entry(form,textvariable=self.vars[key]).grid(row=r,column=0,sticky="ew",pady=(0,5));r+=1
        ttk.Label(form,text="Orientação do comprimento").grid(row=r,column=0,sticky="w");r+=1
        ttk.Combobox(form,state="readonly",textvariable=self.vars["orientation"],
                     values=("90 — comprimento Leste–Oeste",
                             "0 — comprimento Norte–Sul")).grid(row=r,column=0,sticky="ew",pady=(0,6));r+=1
        ttk.Label(form,text="Janela média S3: unidade").grid(row=r,column=0,sticky="w");r+=1
        ttk.Combobox(form,state="readonly",textvariable=self.vars["medium_mode"],
                     values=("Células","Metros")).grid(row=r,column=0,sticky="ew");r+=1
        ttk.Label(form,text="Lado da janela média").grid(row=r,column=0,sticky="w");r+=1
        ttk.Entry(form,textvariable=self.vars["medium"]).grid(row=r,column=0,sticky="ew",pady=(0,6));r+=1
        for key,label in (("factor_l","Fator distante longitudinal kL"),
                          ("factor_w","Fator distante transversal kW")):
            ttk.Label(form,text=label).grid(row=r,column=0,sticky="w");r+=1
            ttk.Entry(form,textvariable=self.vars[key]).grid(row=r,column=0,sticky="ew",pady=(0,5));r+=1
        self.run_button=ttk.Button(form,text="Extrair atributos E01B",command=self._start)
        self.run_button.grid(row=r,column=0,sticky="ew",pady=(12,8))
        right=ttk.Frame(panel,padding=5)
        panel.add(right,weight=1)
        self.status=tk.StringVar(value="Selecione somente o manifesto TIN e informe as dimensões da mesa.")
        ttk.Label(right,textvariable=self.status,wraplength=700).pack(fill="x",pady=(0,5))
        ttk.Progressbar(right,mode="determinate",maximum=100,
                        variable=self.progress_pct).pack(fill="x",pady=(0,2))
        ttk.Label(right,textvariable=self.progress_text,wraplength=700).pack(
            fill="x",pady=(0,8))
        tabs=ttk.Notebook(right)
        tabs.pack(fill="both",expand=True)
        tab_image=ttk.Frame(tabs);tabs.add(tab_image,text="Mapas geométricos")
        self.fig=Figure(figsize=(8,5.5),dpi=100)
        self.ax=self.fig.add_subplot(111)
        self.ax.axis("off")
        self.ax.text(.5,.5,"Os mapas serão exibidos após o processamento.",
                     transform=self.ax.transAxes,ha="center",va="center")
        self.figure_canvas=FigureCanvasTkAgg(self.fig,master=tab_image)
        self.figure_canvas.draw()
        self.figure_canvas.get_tk_widget().pack(fill="both",expand=True)
        tab_text=ttk.Frame(tabs);tabs.add(tab_text,text="Diagnóstico da execução")
        self.info=tk.Text(tab_text,wrap="word",font=("Consolas",10))
        self.info.pack(fill="both",expand=True)

    def _choose_dir(self):
        chosen=filedialog.askdirectory()
        if chosen:
            self.vars["out"].set(chosen)
            self.manual_out=True

    def _manifest_selected(self):
        raw=self.vars["manifest"].get().strip()
        if not raw:
            self.source_text.set("Selecione um arquivo *.manifest.json.")
            return
        path=Path(raw)
        if not path.is_file():
            self.source_text.set("Manifesto não encontrado: "+raw)
            return
        try:
            if not self.manual_out:
                self.vars["out"].set(str(default_e01b_dir(path)))
        except (ValueError,OSError,KeyError) as exc:
            self.source_text.set("Manifesto inválido: "+str(exc))
            return
        artifact=self.vars["artifact"].get()
        chosen=None if artifact=="Ativo no manifesto" else artifact
        self._probe_sequence+=1
        key=(str(path.resolve()),chosen,self._probe_sequence)
        self._probe_key=key
        self.source_text.set("Verificando se existe uma grade E01A aprovada e compatível...")
        def worker():
            try:
                source=discover_e01a(path,artifact=chosen)
                self.events.put(("source",(key,source,None)))
            except (ValueError,FileNotFoundError,OSError) as exc:
                self.events.put(("source",(key,None,str(exc))))
        threading.Thread(target=worker,daemon=True).start()

    def _launch_e01a(self):
        """Abre o módulo E01A existente sem predefinir parâmetros científicos."""
        raw=self.vars["manifest"].get().strip()
        if not raw or not Path(raw).is_file():
            messagebox.showerror(
                "Manifesto não encontrado",
                "Selecione primeiro um manifesto TIN válido (*.manifest.json).")
            return
        if self.e01a_process is not None and self.e01a_process.poll() is None:
            messagebox.showinfo(
                "E01A em execução",
                "A interface E01A já foi aberta. Conclua o processamento nela.")
            return
        cmd=[sys.executable,"-m","solar_iic.cli",str(Path(raw).resolve()),"--gui"]
        selected=self.vars["artifact"].get()
        if selected!="Ativo no manifesto":
            cmd.extend(["--artifact",selected])
        try:
            process=subprocess.Popen(cmd,cwd=str(Path.cwd()))
        except OSError as exc:
            messagebox.showerror("Não foi possível abrir a E01A",str(exc))
            return
        self.e01a_process=process
        self.e01a_button.configure(state="disabled")
        self.status.set(
            "E01A aberta. Processe e aprove a grade na outra janela; "
            "ao fechá-la, a E01B verificará os resultados automaticamente.")
        def monitor():
            try:
                code=process.wait()
            except OSError:
                code=-1
            self.events.put(("e01a_closed",code))
        threading.Thread(target=monitor,daemon=True).start()

    def _request(self):
        v=self.vars
        mm=v["medium_mode"].get()=="Metros"
        cfg=FeatureConfig(
            table_length_m=float(v["length"].get().replace(",",".")),
            table_width_m=float(v["width"].get().replace(",",".")),
            table_azimuth_deg=int(v["orientation"].get().split(" ")[0]),
            medium_window_cells=None if mm else int(v["medium"].get()),
            medium_window_m=float(v["medium"].get().replace(",",".")) if mm else None,
            far_length_factor=float(v["factor_l"].get().replace(",",".")),
            far_width_factor=float(v["factor_w"].get().replace(",",".")))
        artifact=v["artifact"].get()
        manifest=Path(v["manifest"].get())
        if not manifest.is_file():
            raise ValueError("Selecione um manifesto TIN (*.manifest.json) existente.")
        if not v["out"].get().strip():
            raise ValueError("Informe o diretório de destino.")
        return (manifest,Path(v["out"].get()),cfg,
                None if artifact=="Ativo no manifesto" else artifact)

    def _set_progress(self,pct,message):
        value=max(0,min(100,int(pct)))
        self.progress_pct.set(max(value,self.progress_pct.get()))
        self.progress_text.set(f"{int(self.progress_pct.get())}% — {message}")

    def _start(self):
        if self.running:
            return
        try:
            req=self._request()
        except (ValueError,TypeError) as exc:
            messagebox.showerror("Parâmetros inválidos",str(exc))
            return
        self.running=True
        self.progress_pct.set(0)
        self.progress_text.set("0% — Iniciando E01B")
        self.run_button.configure(state="disabled")
        self.status.set("Iniciando extração E01B...")
        def worker():
            try:
                manifest,out,cfg,artifact=req
                self.events.put(("progress","Localizando E01A aprovada para o manifesto selecionado..."))
                source=discover_e01a(manifest,artifact=artifact)
                self.events.put(("resolved",source))
                result=run_e01b(FeatureRequest(
                    manifest,source.report,source.grid,out,cfg,artifact),
                    progress=lambda msg:self.events.put(("progress",msg)),
                    progress_update=lambda pct,msg:self.events.put(
                        ("progress_pct",(pct,msg))))
                self.events.put(("result",result))
            except Exception as exc:
                self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind,payload=self.events.get_nowait()
                if kind=="source":
                    key,source,err=payload
                    if key==self._probe_key:
                        if err:
                            self.source_text.set(
                                "Grade E01A não encontrada ou desatualizada. "
                                "Clique em 'Gerar / atualizar grade E01A'.")
                            self.info.insert(
                                "end","Diagnóstico da E01A:\n"+err+"\n\n")
                            self.info.see("end")
                        else:
                            self.source_text.set(
                                f"Encontrada ({source.mode}, {source.origin}): {source.report}")
                elif kind=="e01a_closed":
                    self.e01a_process=None
                    self.e01a_button.configure(state="normal")
                    self.status.set(
                        "Janela E01A fechada. Verificando se há grade aprovada...")
                    self._manifest_selected()
                elif kind=="resolved":
                    self.source_text.set(
                        f"Em uso ({payload.mode}, {payload.origin}): {payload.report}")
                    self._set_progress(2,"Grade E01A localizada")
                elif kind=="progress_pct":
                    self._set_progress(*payload)
                elif kind=="progress":
                    self.status.set(payload)
                elif kind=="result":
                    self.running=False
                    self.run_button.configure(state="normal")
                    self._set_progress(100,"Extração E01B concluída")
                    self.status.set(f"Base concluída: {payload.csv_path}")
                    self._display(payload)
                else:
                    self.running=False
                    self.run_button.configure(state="normal")
                    self.status.set("Falha durante a extração.")
                    self.progress_text.set(
                        f"{int(self.progress_pct.get())}% — Interrompido por erro")
                    messagebox.showerror("Erro E01B",payload)
        except queue.Empty:
            pass
        self.root.after(100,self._poll)

    def _display(self,result):
        report=json.loads(result.report_path.read_text(encoding="utf-8"))
        elapsed=report.get("execution",{}).get("elapsed_s")
        if elapsed is not None:
            self.status.set(f"E01B concluída em {elapsed:.2f} s | Base: {result.csv_path}")
        self.info.delete("1.0","end")
        self.info.insert("end",json.dumps(report,ensure_ascii=False,indent=2))
        if result.figure_path is not None and result.figure_path.is_file():
            rgb=imread(result.figure_path)
            self.fig.clear()
            self.ax=self.fig.add_subplot(111)
            self.ax.imshow(rgb)
            self.ax.axis("off")
            self.figure_canvas.draw_idle()


def main() -> int:
    root=tk.Tk()
    FeaturesWindow(root)
    root.mainloop()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
