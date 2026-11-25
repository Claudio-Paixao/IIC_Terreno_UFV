"""Leitura segura e somente leitura dos ultimos parametros E02 por terreno.

Nao utiliza cadastro global: o snapshot concluido apontado por latest.json
ja contem as configuracoes, hashes e identidade do levantamento.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def last_parameters(out_dir: str | Path) -> dict | None:
    """Retorna configuracao anterior se o historico estiver integro.

    Nunca modifica arquivos e nunca herda parametros de outro diretorio.
    """
    root = Path(out_dir).resolve()
    pointer_path = root / "latest.json"
    if not pointer_path.is_file():
        return None
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        if pointer.get("schema") != "e02_latest/1.0":
            return None
        relative = pointer.get("relative_run")
        if not isinstance(relative, str) or Path(relative).is_absolute():
            return None
        run_dir = (root / relative).resolve()
        if not run_dir.is_relative_to(root) or run_dir.parent != root / "runs":
            return None
        config_path = run_dir / "e02_configuration.json"
        payload = config_path.read_bytes()
        expected = pointer.get("checksums", {}).get("configuration")
        if not isinstance(expected, str) or hashlib.sha256(payload).hexdigest() != expected:
            return None
        record = json.loads(payload)
        if record.get("schema") != "e02_configuration/1.0":
            return None
        values = record.get("label_config")
        if not isinstance(values, dict):
            return None
        return {"label_config": values,
                "tin_validation_request": record.get("tin_validation_request", {})}
    except (OSError, ValueError, TypeError, KeyError):
        return None
