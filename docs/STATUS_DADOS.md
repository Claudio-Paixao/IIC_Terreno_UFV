# Situação dos dados do artigo IIC

O código-fonte encontra-se publicado neste repositório. **Os cinco terrenos T1–T5 e o snapshot E03.4 ainda não foram disponibilizados nesta branch.** Este documento será atualizado depois de confirmar o envio dos binários.

## Verificações concluídas no ambiente de pesquisa

- Exportação de cinco TINs em coordenadas XY locais, com cotas Z e geometria relativa preservadas.
- Auditoria automática: 23 arquivos esperados, 23 encontrados, nenhum bloqueio.
- Snapshot E03.4 com **161.935 observações**, **22 atributos** e **60 partições**; comparação sem divergências com a execução original.
- Reprodução independente de Random Forest/P2: acurácia balanceada média de **0,9437825292** (LOTO), **0,8459517513** (espacial B1) e **0,9696344131** (aleatório C). B2 não dispõe de média global definida.
- Verificação de integridade da execução E03.5 concluída com código de retorno 0.

## Limites e próxima etapa

Esses testes não demonstram anonimato geográfico absoluto nem reprocessamento integral equivalente de E01A/E01B/E02. A publicação dos NPZ depende de transferir os arquivos já exportados, conferir os hashes após a transferência e registrar uma referência Git imutável. A licença MIT do código não deve ser confundida com a licença dos dados.

**Não utilizar este documento como evidência de que os dados já estão disponíveis.**
