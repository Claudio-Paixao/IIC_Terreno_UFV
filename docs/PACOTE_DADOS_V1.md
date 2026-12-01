# Pacote de dados IIC — versão proposta iic-2026-dados-v1

O pacote validado será disponibilizado como **anexo binário de uma GitHub Release**; não está incluído nos arquivos do código-fonte e não requer Git LFS.

## Identificação do arquivo

- **Nome do anexo**: `iic-2026-dados-v1.zip`
- **Tamanho**: `24976856` bytes
- **SHA-256**: `a1a9e049bedd38ddab7e4a07b3e085e3457312d950d2d5b6e6f62350bc412671`
- **Tag planejada**: `iic-2026-dados-v1`
- **Quantidade de arquivos dentro do ZIP**: 24, dos quais 7 são NPZ.
- **Origem**: exportação anonimizada dos cinco terrenos, snapshot E03.4 e metadados de reprodução.
- **Conteúdo experimental**: 161.935 observações, 22 atributos e 60 partições; Random Forest/P2 validada independentemente.

O ZIP contém `SHA256SUMS.txt` com as somas dos arquivos individuais, além de `README-DADOS.md` e `LICENCA-DADOS.md`. As entradas usam caminhos relativos `dados/...` e `config/...` e podem ser extraídas na raiz do repositório.

## Disponibilidade

**A transferência do ZIP ainda precisa ser concluída e confirmada.** Após criar a Release e anexar o arquivo, o download será acessível em:

`https://github.com/Claudio-Paixao/IIC_Terreno_UFV/releases/download/iic-2026-dados-v1/iic-2026-dados-v1.zip`

A URL acima só deverá ser divulgada como funcional quando a Release e seu anexo estiverem efetivamente publicados.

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
