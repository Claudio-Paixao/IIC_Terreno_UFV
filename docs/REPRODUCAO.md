# Reprodução do experimento de classificação IIC

**Situação:** código publicado; cinco terrenos T1–T5 e snapshot E03.4 disponíveis no [anexo da Release iic-2026-dados-v1](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/tag/iic-2026-dados-v1) (marcada pelo GitHub como pré-lançamento). Consulte [STATUS_DADOS.md](STATUS_DADOS.md) para a verificação de integridade.

## Ambiente

No Windows PowerShell, na raiz de um clone deste repositório:

```powershell
py -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -e ".[test,learning]"
```

As versões de dependências podem afetar resultados numéricos, mesmo com as mesmas sementes e partições.

## Obtenção e estrutura dos dados

Baixe [iic-2026-dados-v1.zip](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/download/iic-2026-dados-v1/iic-2026-dados-v1.zip) e confira seu SHA-256: `a1a9e049bedd38ddab7e4a07b3e085e3457312d950d2d5b6e6f62350bc412671`. Extraia o ZIP na **raiz de uma cópia do repositório**, preservando os caminhos relativos. O anexo contém:

- `dados/terrenos/T1/` até `T5/`: malhas TIN em NPZ, respectivos metadados e manifestos.
- `dados/reproducao/e034/20261118T163355797315Z_1db6f1c2d1/`: `learning_base.npz`, `splits.npz`, `result.json`, `checksums.json`.
- `config/experimento_publico.json`: configuração do experimento.
- Inventário SHA-256 dos arquivos e informações sobre a licença dos dados.

Os sete arquivos NPZ reais são distribuídos no anexo ZIP da GitHub Release; **Git LFS não é necessário** para obtê-los. Consulte [PACOTE_DADOS_V1.md](PACOTE_DADOS_V1.md) para as somas de verificação.

## Verificação e treinamento (após baixar e extrair o ZIP)

```powershell
& ".\.venv\Scripts\python.exe" -m solar_iic.e03_cli --history "dados\reproducao\e034\20261118T163355797315Z_1db6f1c2d1"
& ".\.venv\Scripts\python.exe" -m solar_iic.e03_cli --train "dados\reproducao\e034\20261118T163355797315Z_1db6f1c2d1" --models random_forest --feature-sets P2 --out "data\output\replicacoes"
```

O treinamento utiliza a matriz de atributos, os rótulos e as partições congeladas no snapshot. Ele não refaz o processamento topográfico E01A/E01B/E02.

Consulte [VALIDACAO.md](VALIDACAO.md) para os resultados independentes já verificados.
