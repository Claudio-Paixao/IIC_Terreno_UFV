# Validação do conjunto IIC 2026/2

A preparação e a validação abaixo foram realizadas com os arquivos anonimizados **no ambiente de pesquisa**. O registro dessas verificações **não** significa que os arquivos binários já estejam publicados.

## Exportação e integridade

- Cinco malhas triangulares T1–T5, em coordenadas XY locais.
- Cotas Z e geometria relativa preservadas.
- Inventário fechado de 23 arquivos; auditoria automática sem bloqueios de identificadores.
- Comparação das malhas com os originais: contagens de vértices/faces, conectividade, geometria relativa e hashes verificados.
- Auditoria automática não garante impossibilidade de identificação geográfica.

## Snapshot E03.4

- ID: `20261118T163355797315Z_1db6f1c2d1`.
- **161.935 observações**, **22 atributos** e conjuntos P1 (9), P2 (14), P3 (22).
- **60 partições**: LOTO (5), B1 espacial (25), B2 por regiões conexas (25), C aleatório (5).
- Arrays X, y, dataset, row, col, cell_id, columns e índices de partição comparados com as fontes originais sem divergências.
- Resolução de controle: **h = 2,5 m**; buffer espacial **5 m**, orientação **Y**.

## Reprodução Random Forest / P2

Execução local E03.5: `20261201T032817413351Z_3e3128d234`, semente 2026. Integridade da execução verificada (código 0).

| Protocolo | Concluídas | Acurácia balanceada média | F1 macro médio |
|---|---:|---:|---:|
| LOTO / between | 5/5 | 0,9437825292 | 0,9103818344 |
| B1 / spatial | 25/25 | 0,8459517513 | 0,8197831460 |
| B2 / grown | 20/25 | Não definida globalmente | Não definido globalmente |
| C / random | 5/5 | 0,9696344131 | 0,9696058695 |

A repetição totalizou aproximadamente 796 segundos no ambiente usado e reproduziu os resultados apresentados no artigo após arredondamento.

## Limitações

Os demais classificadores não foram integralmente reexecutados sobre o pacote exportado. A equivalência numérica de um reprocessamento completo das etapas E01A, E01B e E02 sobre as malhas com XY transladado permanece não demonstrada. A licença MIT aplica-se ao software; a licença do conjunto de dados deverá ser identificada separadamente após o envio dos arquivos.
