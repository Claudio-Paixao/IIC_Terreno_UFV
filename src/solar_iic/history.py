"""Última execução válida por modo, com snapshots imutáveis e hashes.

Falhas de processamento nunca alteram latest.json. Resultados antigos
continuam disponíveis e podem ser sincronizados via Git LFS.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4
from datetime import datetime, timezone

FILES = {
    "report": "e01a_report.json",
    "csv": "e01a_candidates.csv",
    "grid": "e01a_regular_surface.npz",
    "figure": "e01a_comparison.png",
    "diagnostic": "e01a_diagnostics.png",
}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pointer_path(out: Path, mode: str) -> Path:
    if mode not in ("auto", "fixed", "budget"):
        raise ValueError(f"Modo não reconhecido: {mode}")
    return out / "modes" / mode / "latest.json"


def save_last_valid(request, output) -> Path | None:
    """Promove apenas uma execução aprovada com grade e imagens prontas.

    A atualização do ponteiro é atômica; cada snapshot é independente.
    """
    if output.exit_code != 0 or not output.report.get("selected_h_is_feasible"):
        return None
    paths = {
        "report": output.report_path, "csv": output.csv_path,
        "grid": output.grid_path, "figure": output.figure_path,
        "diagnostic": output.diagnostic_path,
    }
    if any(p is None or not Path(p).is_file() for p in paths.values()):
        return None
    out = Path(request.out).resolve()
    mode = request.mode
    pointer = _pointer_path(out, mode)
    snapshot_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    snapshot = pointer.parent / "snapshots" / snapshot_id
    snapshot.mkdir(parents=True, exist_ok=False)
    checksums = {}
    try:
        for key, source in paths.items():
            target = snapshot / FILES[key]
            shutil.copy2(source, target)
            checksums[key] = _hash(target)
        metadata = {
            "schema": 1, "mode": mode,
            "manifest_sha256": output.report["manifest_sha256"],
            "artifact": output.report["artifact"],
            "run_utc": output.report["run_utc"],
            "relative_snapshot": str(snapshot.relative_to(out).as_posix()),
            "checksums": checksums,
            "parameters": {
                "mode": mode,
                "fixed_h_m": request.fixed_h_m,
                "artifact": request.artifact,
                "config": output.report["config"],
            },
        }
        pointer.parent.mkdir(parents=True, exist_ok=True)
        temporary = pointer.with_name("latest-" + uuid4().hex + ".tmp")
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        temporary.replace(pointer)
    except Exception:
        # Nunca substituir ponteiro válido com arquivos incompletos.
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
    return pointer


def load_last_valid(out, manifest, mode):
    """Reabre sem recalcular, verificando fonte e hashes dos artefatos.

    Retorna None se não houver snapshot íntegro/compatível.
    """
    from .workflow import RunOutput
    out = Path(out).resolve()
    manifest = Path(manifest)
    pointer = _pointer_path(out, mode)
    if not pointer.is_file() or not manifest.is_file():
        return None
    try:
        meta = json.loads(pointer.read_text(encoding="utf-8"))
        if (meta.get("schema") != 1 or meta.get("mode") != mode or
                meta["manifest_sha256"] != _hash(manifest)):
            return None
        snapshot = (out / meta["relative_snapshot"]).resolve()
        if not snapshot.is_relative_to(pointer.parent.resolve()):
            return None
        sources = {}
        for key, name in FILES.items():
            file = snapshot / name
            if not file.is_file() or _hash(file) != meta["checksums"][key]:
                return None
            sources[key] = file
        report = json.loads(sources["report"].read_text(encoding="utf-8"))
        if (report.get("mode") != mode or not report.get("selected_h_is_feasible") or
                report.get("manifest_sha256") != meta["manifest_sha256"] or
                report.get("artifact") != meta["artifact"]):
            return None
        return RunOutput(report, sources["report"], sources["csv"],
                         sources["grid"], sources["figure"], sources["diagnostic"], 0)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def newest_last_valid(out, manifest):
    """Retorna (modo, RunOutput) mais recente, ou None."""
    found = []
    for mode in ("auto", "fixed", "budget"):
        output = load_last_valid(out, manifest, mode)
        if output is not None:
            found.append((output.report.get("run_utc", ""), mode, output))
    if not found:
        return None
    _, mode, output = max(found, key=lambda row: row[0])
    return mode, output
