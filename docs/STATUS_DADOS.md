# Situação dos dados do artigo IIC

O código-fonte está publicado neste repositório. **Os cinco terrenos anonimizados T1–T5 e o snapshot E03.4 foram publicados como anexo binário da [Release iic-2026-dados-v1](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/tag/iic-2026-dados-v1) em 1º de dezembro de 2026.** Os arquivos binários não integram a árvore Git; para obtê-los é necessário baixar o ZIP da Release e extraí-lo na raiz de uma cópia do repositório.

O GitHub identificou o anexo `iic-2026-dados-v1.zip` (24.976.856 bytes), com SHA-256 `a1a9e049bedd38ddab7e4a07b3e085e3457312d950d2d5b6e6f62350bc412671`. **A Release está marcada como pré-lançamento**, mas o download público está disponível.

## Verificações concluídas no ambiente de pesquisa

- Exportação de cinco TINs em coordenadas XY locais, com cotas Z e geometria relativa preservadas.
- Auditoria automática: 23 arquivos esperados, 23 encontrados, nenhum bloqueio.
- Snapshot E03.4 com **161.935 observações**, **22 atributos** e **60 partições**; comparação sem divergências com a execução original.
- Reprodução independente de Random Forest/P2: acurácia balanceada média de **0,9437825292** (LOTO), **0,8459517513** (espacial B1) e **0,9696344131** (aleatório C). B2 não dispõe de média global definida.
- Verificação de integridade da execução E03.5 concluída com código de retorno 0.

## Limites e licenciamento

Esses testes não demonstram anonimato geográfico absoluto nem reprocessamento integral equivalente de E01A/E01B/E02. A licença MIT do código é distinta da [CC BY 4.0 atribuída ao conjunto de dados](../LICENSE-DADOS.md). Consulte [PACOTE_DADOS_V1.md](PACOTE_DADOS_V1.md) para os hashes e a extração.
