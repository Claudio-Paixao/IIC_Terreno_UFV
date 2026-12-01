# Reprodução do experimento de classificação IIC

**Situação:** código publicado; dados T1–T5 e snapshot E03.4 ainda pendentes de envio. Consulte [STATUS_DADOS.md](STATUS_DADOS.md) antes de executar os comandos abaixo.

## Ambiente

No Windows PowerShell, na raiz de um clone deste repositório:

```powershell
py -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -e ".[test,learning]"
```

As versões de dependências podem afetar resultados numéricos, mesmo com as mesmas sementes e partições.

## Estrutura prevista dos dados

Após a publicação dos binários, o conjunto deverá incluir:

- `dados/terrenos/T1/` até `T5/`: malhas TIN em NPZ, respectivos metadados e manifestos.
- `dados/reproducao/e034/20261118T163355797315Z_1db6f1c2d1/`: `learning_base.npz`, `splits.npz`, `result.json`, `checksums.json`.
- `config/experimento_publico.json`: configuração do experimento.
- Inventário SHA-256 dos arquivos e informações sobre a licença dos dados.

A publicação definitiva deverá indicar se o transporte dos NPZ é feito por **Git LFS** ou por outro meio de distribuição. Não pressupor que um arquivo ponteiro do Git LFS contém os dados reais.

## Verificação e treinamento (após a publicação dos arquivos)

```powershell
& ".\.venv\Scripts\python.exe" -m solar_iic.e03_cli --history "dados\reproducao\e034\20261118T163355797315Z_1db6f1c2d1"
& ".\.venv\Scripts\python.exe" -m solar_iic.e03_cli --train "dados\reproducao\e034\20261118T163355797315Z_1db6f1c2d1" --models random_forest --feature-sets P2 --out "data\output\replicacoes"
```

O treinamento utiliza a matriz de atributos, os rótulos e as partições congeladas no snapshot. Ele não refaz o processamento topográfico E01A/E01B/E02.

Consulte [VALIDACAO.md](VALIDACAO.md) para os resultados independentes já verificados.
