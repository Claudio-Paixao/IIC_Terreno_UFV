# Pacote de dados IIC — iic-2026-dados-v1

O pacote validado foi publicado como **anexo binário da [GitHub Release](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/tag/iic-2026-dados-v1) em 01/12/2026**, marcada como pré-lançamento. Ele não está incluído na árvore do código-fonte e não requer Git LFS.

## Identificação do arquivo

- **Nome do anexo**: `iic-2026-dados-v1.zip`
- **Tamanho**: `24976856` bytes
- **SHA-256**: `a1a9e049bedd38ddab7e4a07b3e085e3457312d950d2d5b6e6f62350bc412671`
- **Tag publicada**: `iic-2026-dados-v1` (commit `2f4b65a467e916ecdb01b27c494f5374e67cc3b5`)
- **Quantidade de arquivos dentro do ZIP**: 24, dos quais 7 são NPZ.
- **Origem**: exportação anonimizada dos cinco terrenos, snapshot E03.4 e metadados de reprodução.
- **Conteúdo experimental**: 161.935 observações, 22 atributos e 60 partições; Random Forest/P2 validada independentemente.

O ZIP contém `SHA256SUMS.txt` com as somas dos arquivos individuais, além de `README-DADOS.md` e `LICENCA-DADOS.md`. As entradas usam caminhos relativos `dados/...` e `config/...` e podem ser extraídas na raiz do repositório.

## Disponibilidade

**Transferência confirmada.** O GitHub informa o estado do anexo como `uploaded`, tamanho de 24.976.856 bytes e digest SHA-256 idêntico ao informado neste documento.

- [Página da Release](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/tag/iic-2026-dados-v1)
- [Download direto do ZIP](https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/download/iic-2026-dados-v1/iic-2026-dados-v1.zip)

## Conferência de integridade

Após baixar o arquivo, no PowerShell:

```powershell
Get-FileHash -LiteralPath ".\iic-2026-dados-v1.zip" -Algorithm SHA256
```

O resultado deve coincidir exatamente com o SHA-256 registrado acima. Depois, extraia na raiz de uma cópia do repositório:

```powershell
Expand-Archive -LiteralPath ".\iic-2026-dados-v1.zip" -DestinationPath "." -Force
& ".\.venv\Scripts\python.exe" -m solar_iic.e03_cli --history "dados/reproducao/e034/20261118T163355797315Z_1db6f1c2d1"
```

Para reproduzir o treinamento e consultar as limitações, veja [REPRODUCAO.md](REPRODUCAO.md) e [VALIDACAO.md](VALIDACAO.md). A licença do conjunto de dados está em [LICENSE-DADOS.md](../LICENSE-DADOS.md).
