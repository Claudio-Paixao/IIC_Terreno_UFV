"""Janela E03.5: selecao de snapshot, algoritmos e acompanhamento assíncrono.

Toda comunicacao com Tk permanece na thread principal. O nucleo do treinamento
nao importa tkinter e pode ser utilizado pela linha de comando.
"""
from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .e03_ui import ScrollableFrame, fit_window, show_help
from .e03_training import MODEL_NAMES, FEATURE_SETS, TrainingConfig, train_snapshot

MODEL_LABELS = {
    "logistic": "Regressão logística", "lda": "LDA", "qda": "QDA",
    "tree": "Árvore de decisão", "bagging": "Bagging",
    "random_forest": "Random Forest", "svm_rbf": "SVM (kernel RBF)",
}


class TrainingDialog:
    def __init__(self, parent: tk.Misc, workspace: Path | str = "."):
        self.parent = parent
        self.workspace = Path(workspace).resolve()
        self.window = tk.Toplevel(parent)
        self.window.title("IIC E03.5 — Treinamento e avaliação")
        fit_window(self.window, 860, 780)
        self.running = False
        self.events: queue.Queue = queue.Queue()
        self.started = 0.
        self.source = tk.StringVar()
        self.seed = tk.StringVar(value="2026")
        self.verify = tk.BooleanVar(value=False)
        self.models = {name: tk.BooleanVar(value=True) for name in MODEL_NAMES}
        self.sets = {name: tk.BooleanVar(value=True) for name in FEATURE_SETS}
        self.status = tk.StringVar(value="Selecione uma execução E03.4 já preparada e íntegra.")
        self._build()
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self) -> None:
        foot = ttk.Frame(self.window, padding=(12, 5, 12, 9))
        foot.pack(side="bottom", fill="x")
        controls = ttk.Frame(foot)
        controls.pack(fill="x", pady=(2, 5))
        self.start_button = ttk.Button(controls, text="Iniciar treinamento / comparação",
                                       command=self.start)
        self.start_button.pack(side="left", padx=(0, 7))
        ttk.Button(controls, text="Fechar", command=self.close).pack(side="left")
        ttk.Label(foot, textvariable=self.status, wraplength=810).pack(anchor="w", pady=4)
        self.output = scrolledtext.ScrolledText(foot, height=10, wrap="word", state="disabled")
        self.output.pack(fill="x")

        scroller = ScrollableFrame(self.window, padding=14)
        scroller.pack(side="top", expand=True, fill="both")
        main = scroller.body
        ttk.Label(main, text="E03.5 | Treinamento e avaliação comparativa",
                  font=("TkDefaultFont", 13, "bold")).pack(anchor="w", pady=(0, 10))
        row = ttk.Frame(main)
        row.pack(fill="x", pady=(2, 5))
        ttk.Label(row, text="Execução E03.4 preparada").pack(side="left")
        ttk.Button(row, text="?", width=2, command=lambda: show_help(
            self.window, "Snapshot E03.4", "Escolha a pasta de uma execução gerada por 'Gerar base / partições'. "
            "O programa valida hashes, esquema, índices de treino/teste e integridade antes de treinar. "
            "As partições externas são reutilizadas sem modificação.")).pack(side="left", padx=8)
        path_row = ttk.Frame(main)
        path_row.pack(fill="x")
        ttk.Entry(path_row, textvariable=self.source, width=78).pack(side="left", fill="x", expand=True)
        ttk.Button(path_row, text="Selecionar pasta…", command=self.browse).pack(side="left", padx=(7, 0))
        ttk.Checkbutton(main, text="Verificar novamente todos os arquivos E01A/E01B/E02 de origem",
                        variable=self.verify).pack(anchor="w", pady=(6, 12))
        models_frame = ttk.LabelFrame(main, text="Classificadores")
        models_frame.pack(fill="x", pady=(0, 10))
        for i, name in enumerate(MODEL_NAMES):
            ttk.Checkbutton(models_frame, text=MODEL_LABELS[name],
                            variable=self.models[name]).grid(row=i//2, column=i%2,
                                                              sticky="w", padx=12, pady=5)
        sets_frame = ttk.LabelFrame(main, text="Conjuntos de preditores")
        sets_frame.pack(fill="x", pady=6)
        for i, name in enumerate(FEATURE_SETS):
            ttk.Checkbutton(sets_frame, text=f"{name} ({dict(P1=9,P2=14,P3=22)[name]} atributos)",
                            variable=self.sets[name]).grid(row=0, column=i, sticky="w", padx=12, pady=8)
        seed_row = ttk.Frame(main)
        seed_row.pack(anchor="w", pady=(9, 5))
        ttk.Label(seed_row, text="Semente aleatória:").pack(side="left")
        ttk.Entry(seed_row, textvariable=self.seed, width=13).pack(side="left", padx=(8, 8))
        ttk.Button(seed_row, text="?", width=2, command=lambda: show_help(
            self.window, "Validação interna", "Cada teste externo permanece separado de todos "
            "os ajustes. Os hiperparâmetros são selecionados por acurácia balanceada, usando "
            "partições internas compatíveis. As métricas agregadas atribuem o mesmo peso a "
            "cada terreno, não a cada célula. Nenhum limite automático de tempo ou de "
            "quantidade de amostras é aplicado.")).pack(side="left")
        ttk.Label(main, text="As saídas serão gravadas em data/output/iic/e03/training, "
                  "sem modificar o snapshot E03.4. O monitor informa etapas e tempo decorrente.",
                  wraplength=790).pack(anchor="w", pady=(7, 4))

    def browse(self) -> None:
        folder = self.workspace / "data" / "output" / "iic" / "e03" / "runs"
        selected = filedialog.askdirectory(parent=self.window,
                                            title="Selecionar pasta de uma execução E03.4",
                                            initialdir=str(folder if folder.is_dir() else self.workspace))
        if selected:
            self.source.set(selected)

    def _log(self, message: str) -> None:
        self.output.configure(state="normal")
        self.output.insert("end", message + "\n")
        self.output.see("end")
        self.output.configure(state="disabled")

    def start(self) -> None:
        if self.running:
            return
        try:
            run = Path(self.source.get().strip()).resolve()
            if not (run / "checksums.json").is_file():
                raise ValueError("Selecione a pasta de um snapshot E03.4 válido")
            selection = TrainingConfig(
                models=tuple(name for name in MODEL_NAMES if self.models[name].get()),
                feature_sets=tuple(name for name in FEATURE_SETS if self.sets[name].get()),
                seed=int(self.seed.get()))
        except (ValueError, TypeError, OSError) as exc:
            messagebox.showerror("Configuração E03.5", str(exc), parent=self.window)
            return
        self.running = True
        self.started = time.perf_counter()
        verify_inputs = self.verify.get()  # Ler Tk apenas na thread principal.
        self.start_button.configure(state="disabled")
        self._log(f"Treinamento iniciado: {run}")
        self.status.set("Verificando snapshot e iniciando modelos…")

        def worker():
            try:
                report = train_snapshot(
                    run, selection, workspace=self.workspace, verify_inputs=verify_inputs,
                    progress=lambda msg: self.events.put(("log", msg)))
                self.events.put(("done", report))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, name="E03-training", daemon=True).start()
        self.window.after(180, self._poll)

    def _poll(self) -> None:
        finished = False
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(payload)
            elif kind == "done":
                self._log("Concluído. Arquivos publicados em: " + payload["run"])
                self._log("Resumo: " + json.dumps(payload["summary"], ensure_ascii=False))
                self.status.set("Treinamento concluído e resultados persistidos.")
                finished = True
            else:
                self._log("Falha: " + payload)
                self.status.set("Falha de treinamento; consulte o log e a mensagem.")
                messagebox.showerror("E03.5 — Treinamento", payload, parent=self.window)
                finished = True
        if finished:
            self.running = False
            self.start_button.configure(state="normal")
        elif self.running:
            self.status.set(f"Treinamento ativo | {time.perf_counter()-self.started:.1f} s decorridos")
            self.window.after(180, self._poll)

    def close(self) -> None:
        if self.running:
            messagebox.showinfo("Treinamento em execução",
                                "Aguarde a conclusão para fechar esta janela.", parent=self.window)
            return
        self.window.destroy()