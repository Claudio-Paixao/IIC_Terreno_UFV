"""Componentes reutilizaveis e ajuda contextual das interfaces E03 (Tkinter).

Nenhuma janela e criada no momento da importacao.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, ttk


def fit_window(window: tk.Misc, width: int, height: int) -> None:
    """Ajusta geometria e minimo ao monitor, reservando bordas para o SO."""
    screen_w = max(320, int(window.winfo_screenwidth()))
    screen_h = max(240, int(window.winfo_screenheight()))
    margin_w = min(80, max(16, screen_w // 20))
    margin_h = min(100, max(24, screen_h // 9))
    available_w = max(240, screen_w - 2 * margin_w)
    available_h = max(180, screen_h - margin_h)
    w, h = min(width, available_w), min(height, available_h)
    window.geometry(f"{w}x{h}+{max(0, (screen_w-w)//2)}+{max(0, (screen_h-h)//2)}")
    window.minsize(min(max(420, width // 2), available_w),
                   min(max(320, height // 2), available_h))


class ScrollableFrame(ttk.Frame):
    """Area de formulario com barras independentes nos dois eixos."""

    def __init__(self, parent: tk.Misc, *, padding: int = 0):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        vertical = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.body = ttk.Frame(self.canvas, padding=padding)
        self._item = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._refresh)
        self.canvas.bind("<Configure>", self._resize)

    def _refresh(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _resize(self, event) -> None:
        self.canvas.itemconfigure(self._item,
                                  width=max(event.width, self.body.winfo_reqwidth()))
        self._refresh()


def show_help(parent: tk.Misc, title: str, description: str) -> None:
    """Ajuda somente leitura; area de texto com rolagem propria."""
    dialog = tk.Toplevel(parent)
    dialog.title(f"Ajuda — {title}")
    dialog.transient(parent.winfo_toplevel())
    fit_window(dialog, 590, 360)
    outer = ttk.Frame(dialog, padding=12)
    outer.pack(fill="both", expand=True)
    ttk.Label(outer, text=title, font=("TkDefaultFont", 12, "bold"),
              wraplength=500).pack(anchor="w", pady=(0, 8))
    ttk.Button(outer, text="Fechar", command=dialog.destroy).pack(
        side="bottom", anchor="e", pady=(10, 0))
    text = scrolledtext.ScrolledText(outer, wrap="word", height=9,
                                    font=("TkDefaultFont", 10))
    text.pack(fill="both", expand=True)
    text.insert("1.0", description)
    text.configure(state="disabled")


STRATEGY_HELP = {
    "between": ("A — LOTO", "Reserva um levantamento topografico inteiro para teste e treina com os demais. "
                "Cada fonte independente fica fora do treino uma vez. Nao depende dos parametros de blocos."),
    "spatial": ("B1 — blocos/faixas", "Em cada terreno, separa regioes espaciais contiguas para teste, "
                "com exclusao de vizinhos cujos suportes geometricos se sobreponham. "
                "A orientacao x/y produz K grupos de faixas; grid gera um teste por retangulo ocupado."),
    "grown": ("B2 — regioes crescidas", "Gera regioes de teste conectadas por vizinhanca de quatro direcoes, "
               "partindo de sementes pseudoaleatorias. As repeticoes podem se sobrepor: nao e validacao K-fold."),
    "random": ("C — estratificada aleatoria", "Divide todas as celulas avaliaveis aleatoriamente, "
                "mantendo a proporcao de classes. Referencia metodologica: a proximidade entre treino "
                "e teste pode superestimar a capacidade de generalizacao espacial."),
}
VALIDATION_HELP = {
    "block": ("Bloco (m)", "Dimensao fisica padrao dos blocos elementares B1, em metros. "
              "Opcional: vazio calcula dimensoes com base na extensao do terreno e em K. "
              "Bloco X e Bloco Y, se preenchidos, tem prioridade sobre este valor."),
    "buffer": ("Buffer (m)", "Margem EXTRA de separacao espacial entre treino e teste nas estrategias B1/B2. "
               "Vazio equivale a zero adicional; a exclusao automatica das janelas de atributos S2-S5 "
               "permanece ativa. Um buffer maior pode reduzir o conjunto de treinamento."),
    "folds": ("Particoes", "Inteiro >= 2. Para B1 com orientacao x ou y, indica K grupos de faixas por terreno. "
              "Para C, indica K folds aleatorios sobre a base total. Em B1 grid o numero de testes "
              "e dado pelos retangulos ocupados, nao por K. Campo obrigatorio; padrao 5."),
    "seed": ("Semente", "Inteiro >= 0 que torna reprodutiveis as escolhas aleatorias das estrategias "
             "B2 e C. Nao representa quantidade de amostras. Obrigatorio; padrao 2026."),
    "orientation": ("Orientação B1", "Valores aceitos: x, y ou grid (minusculas). "
                    "x separa faixas segundo a coordenada X; y segundo Y; grid separa "
                    "retangulos. X/Y sao eixos topograficos, nao direcoes cardeais obrigatorias. "
                    "Nao aceita vazio; padrao x."),
    "block_width": ("Bloco X (m)", "Largura fisica elementar B1 no eixo X, em metros. "
                    "Se vazio, utiliza Bloco (m); se ambos vazios, calcula a partir da extensao "
                    "X das celulas avaliaveis. Deve ser positivo quando informado."),
    "block_height": ("Bloco Y (m)", "Altura fisica elementar B1 no eixo Y, em metros. "
                     "Se vazio, utiliza Bloco (m); se ambos vazios, calcula a partir da extensao "
                     "Y das celulas avaliaveis. Deve ser positivo quando informado."),
    "region_fraction": ("Fracao B2", "Proporcao-alvo das celulas avaliaveis de cada terreno destinada "
                        "a uma regiao B2. Valor estritamente entre 0 e 1: 0.20 = 20%. "
                        "Obrigatorio, mesmo se a Area B2 for especificada."),
    "repeats": ("Repeticoes B2", "Numero inteiro >= 1 de regioes de teste geradas em cada terreno "
                "com sementes diferentes. As regioes podem se sobrepor; nao equivalem a folds "
                "mutuamente exclusivos. Padrao 5."),
    "region_area": ("Area B2 (m²)", "Area nominal desejada para cada regiao B2, em metros quadrados. "
                    "Opcional; se preenchida, substitui a fracao B2 no calculo do alvo de celulas "
                    "(aproximadamente area/h²). O crescimento pode parar antes se a regiao for desconectada."),
}

PROFILE_HELP = {
    "e01a": {
        "mode": "Modo de selecao do passo h da grade E01A: fixed (passo fornecido), auto (busca automatica) ou budget (busca sujeita ao limite de celulas). Obrigatorio.",
        "fixed_h_m": "Passo da grade h em metros. Obrigatorio somente no modo fixed; deve ficar vazio nos modos auto e budget.",
        "min_h_m": "Menor passo de malha permitido na busca E01A, em metros. Mais refinado significa mais celulas e maior custo. Obrigatorio.",
        "max_h_m": "Maior passo de malha permitido na busca E01A, em metros. Mais grosso reduz o numero de celulas. Obrigatorio.",
        "max_rmse_m": "Tolerancia maxima do erro quadratico medio (RMSE) entre a superficie original e a grade reconstruida, em metros. Obrigatorio.",
        "max_p99_m": "Limite do percentil 99 dos erros de reconstrução, em metros. Obrigatorio.",
        "max_abs_error_m": "Limite do maior erro absoluto de reconstrucao, em metros. Obrigatorio.",
        "h_precision_m": "Resolucao da procura automatica do passo h, em metros. Padrao 0,05; obrigatorio.",
        "min_coverage": "Fracao minima de pontos com suporte bilinear para avaliacao da grade. Valor entre 0 e 1; padrao 0,99.",
        "min_component_coverage": "Fracao minima de cobertura exigida por componente conectado. Entre 0 e 1; padrao 0,95.",
        "sample_count": "Quantidade de amostras de validacao usadas pela E01A para estimar erros de reconstrução. Inteiro; padrao 8192.",
        "min_component_samples": "Numero minimo de amostras exigidas por componente na validacao da E01A. Inteiro; padrao 16.",
        "seed": "Semente pseudoaleatoria da amostragem E01A. Independente da semente de validacao E03. Inteiro; padrao 2026.",
        "max_cells": "Limite de quantidade de celulas na grade E01A, utilizado para restringir o consumo computacional. Padrao 1.000.000.",
        "initial_probes": "Numero inicial de sondagens da procura de resolucao E01A. Padrao 12.",
        "max_evaluations": "Limite de avaliacoes de candidatos de resolucao E01A. Padrao 120.",
        "batch_size": "Quantidade de elementos processados em cada lote E01A; controla o consumo de memoria. Padrao 100.000.",
    },
    "e01b": {
        "table_length_m": "Comprimento fisico da mesa fotovoltaica, em metros. Para orientacao 90 graus, fica no eixo X. Obrigatorio.",
        "table_width_m": "Largura fisica da mesa fotovoltaica, em metros. Para orientacao 90 graus, fica no eixo Y. Obrigatorio.",
        "table_azimuth_deg": "Orientacao de mesa permitida: 0 ou 90 graus. A 90 graus, comprimento no eixo X e largura no eixo Y; a 0 graus, ocorre a inversao.",
        "medium_window_cells": "Lado da janela quadrada S3 em numero de celulas de grade. Deixar vazio se S3 for informada em metros. Exatamente um dos dois campos S3 deve estar preenchido.",
        "medium_window_m": "Lado da janela quadrada S3 em metros. Deixar vazio se S3 for informada em celulas. Exatamente um dos dois campos S3 deve estar preenchido.",
        "far_length_factor": "Fator multiplicativo (>1) para expandir o comprimento da mesa na janela S5. Padrao 3.",
        "far_width_factor": "Fator multiplicativo (>1) para expandir a largura da mesa na janela S5. Padrao 3.",
        "max_window_samples": "Numero maximo de pontos permitidos no calculo de uma janela S3/S4/S5. S3 utiliza um ponto por celula interceptada e S4/S5 quatro pontos. Nao limita as amostras de treinamento. Padrao 250.000; minimo 4.",
    },
    "e02": {
        "max_longitudinal_pct": "Limite de declividade longitudinal da superficie sob a mesa, em porcentagem. Obrigatorio.",
        "max_transverse_pct": "Limite transversal absoluto do modo legado, em %. Deixe vazio quando usar a regra direcional norte/sul; as modalidades nao devem ser misturadas.",
        "max_rmse_m": "Limite opcional de RMSE dos residuos em relacao ao plano ajustado sob a mesa, em metros. Vazio desativa esta restricao.",
        "max_abs_residual_m": "Limite opcional do maior residuo absoluto do plano ajustado sob a mesa, em metros. Vazio desativa a restricao.",
        "coverage_epsilon": "Tolerancia numerica adimensional utilizada na comparacao da cobertura da mesa com o suporte topografico. Padrao 1e-9.",
        "max_transverse_north_pct": "Limite direcional de declividade transversal para o lado norte, em %. Opcional, conforme a modalidade de regra E02.",
        "max_transverse_south_pct": "Limite direcional de declividade transversal para o lado sul, em %. Opcional, conforme a modalidade de regra E02.",
        "table_tilt_deg": "Inclinacao fisica dos modulos da mesa em graus, utilizada nas verificacoes direcionais/folga. Padrao zero.",
        "north_is_positive_y": "Confirmacao explicita de que o eixo topografico +Y corresponde ao norte. Exigido para interpretar regras direcionais norte/sul.",
        "axis_height_m": "Altura do eixo de rotacao da mesa em relacao ao referencial do modelo, em metros. Opcional conforme o modo de clearance.",
        "min_panel_clearance_m": "Distancia minima permitida entre painel e solo, em metros. Considerada na modalidade de avaliacao de folga fisica. Padrao zero.",
    },
}
