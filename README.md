# IIC_Terreno_UFV

Classificacao de favorabilidade de terrenos para implantacao de usinas fotovoltaicas utilizando processamento topografico e aprendizado de maquina.

Projeto academico desenvolvido na disciplina Introducao a Inteligencia Computacional, PPGEE/UFMG, segundo semestre de 2026.

## Etapas computacionais

- TIN: importacao e tratamento da topografia.
- E01A: reconstrucao em grade regular.
- E01B: extracao de atributos geometricos.
- E02: geracao de rotulos de favorabilidade.
- E03.4: base de aprendizado e protocolos de validacao.
- E03.5: treinamento e avaliacao dos classificadores.

## Instalacao no Windows

Criar um ambiente virtual Python e instalar o pacote com os componentes opcionais de teste e aprendizado de maquina.

Comando de instalacao:

    py -m venv .venv
    .venv\Scripts\python.exe -m pip install -e ".[test,learning]"

## Execucao

Modulo TIN:

    .venv\Scripts\python.exe -m solar_terrain

Modulo E01A:

    .venv\Scripts\python.exe -m solar_iic.cli --gui

Modulo E01B:

    .venv\Scripts\python.exe -m solar_iic.features_cli --gui

Modulo E02:

    .venv\Scripts\python.exe -m solar_iic.labels_cli --gui

Modulo E03:

    .venv\Scripts\python.exe -m solar_iic.e03_cli --gui

## Testes

    .venv\Scripts\python.exe -m pytest -q tests

Validacao no Windows com Python 3.15.2:
247 testes aprovados, 30 omitidos e nenhuma falha.

## Dados e reproducao

O codigo esta publicado. Os cinco terrenos anonimizados T1--T5 e o snapshot experimental E03.4 podem ser obtidos no [ZIP da Release iic-2026-dados-v1](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/tag/iic-2026-dados-v1) (marcada no GitHub como pre-lancamento). Os NPZ sao disponibilizados no anexo binario, e nao na arvore de arquivos Git. A validacao dos dados e a repeticao da Random Forest/P2 foram concluidas.

- [Situacao atual da disponibilizacao dos dados](docs/STATUS_DADOS.md)
- [Instrucoes de reproducao](docs/REPRODUCAO.md)
- [Evidencias de validacao](docs/VALIDACAO.md)
- [Pacote binario, hash e instrucao de extracao](docs/PACOTE_DADOS_V1.md)

A licenca MIT do software nao determina a licenca dos dados topograficos.

## Licenca e citacao

Software distribuido sob a licenca MIT. Consulte LICENSE e CITATION.cff.