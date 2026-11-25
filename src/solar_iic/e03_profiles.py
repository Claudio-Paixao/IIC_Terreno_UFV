"""E03: perfis tipados e conversao de parametros de execucoes E01A/B/E02.

A ausencia de um limite de engenharia nao e substituida por um palpite.
Perfis legados parciais podem ser salvos, mas nao podem iniciar processamento.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, MISSING
from pathlib import Path
from typing import Any
import json

from .resolution import ResolutionConfig
from .features import FeatureConfig
from .labels import LabelConfig
from .features_sources import default_e01a_dir, default_e01b_dir


@dataclass(frozen=True)
class ProfileParameter:
    key: str
    label: str
    kind: str = "float"  # float, int, bool, string
    optional: bool = False
    default: object = None


A_FIELDS = (
    ProfileParameter("mode", "Modo E01A (auto/fixed/budget)", "string", default="fixed"),
    ProfileParameter("fixed_h_m", "Passo fixo h (m); obrigatorio somente no modo fixed", "float", True),
    ProfileParameter("min_h_m", "Passo minimo (m)"),
    ProfileParameter("max_h_m", "Passo maximo (m)"),
    ProfileParameter("max_rmse_m", "RMSE maximo (m)"),
    ProfileParameter("max_p99_m", "Erro P99 maximo (m)"),
    ProfileParameter("max_abs_error_m", "Erro absoluto maximo (m)"),
    ProfileParameter("h_precision_m", "Precisao da busca h (m)", default=0.05),
    ProfileParameter("min_coverage", "Cobertura bilinear minima", default=0.99),
    ProfileParameter("min_component_coverage", "Cobertura minima por componente", default=0.95),
    ProfileParameter("sample_count", "Amostras de validacao", "int", default=8192),
    ProfileParameter("min_component_samples", "Amostras minimas por componente", "int", default=16),
    ProfileParameter("seed", "Semente E01A", "int", default=2026),
    ProfileParameter("max_cells", "Maximo de celulas", "int", default=1000000),
    ProfileParameter("initial_probes", "Sondas iniciais", "int", default=12),
    ProfileParameter("max_evaluations", "Maximo de avaliacoes", "int", default=120),
    ProfileParameter("batch_size", "Lote de processamento", "int", default=100000),
)
B_FIELDS = (
    ProfileParameter("table_length_m", "Comprimento da mesa (m)"),
    ProfileParameter("table_width_m", "Largura da mesa (m)"),
    ProfileParameter("table_azimuth_deg", "Orientacao da mesa: 0 ou 90 graus", "int", default=90),
    ProfileParameter("medium_window_cells", "S3 em celulas (vazio se usar metros)", "int", True, 5),
    ProfileParameter("medium_window_m", "S3 em metros (vazio se usar celulas)", "float", True),
    ProfileParameter("far_length_factor", "Fator S5 comprimento", default=3.0),
    ProfileParameter("far_width_factor", "Fator S5 largura", default=3.0),
    ProfileParameter("max_window_samples", "Maximo de amostras por janela", "int", default=250000),
)
C_FIELDS = (
    ProfileParameter("max_longitudinal_pct", "Declividade longitudinal maxima (%)"),
    ProfileParameter("max_transverse_pct", "Limite transversal legado (%)", "float", True),
    ProfileParameter("max_rmse_m", "RMSE maximo sob mesa (m)", "float", True),
    ProfileParameter("max_abs_residual_m", "Residuo absoluto maximo (m)", "float", True),
    ProfileParameter("coverage_epsilon", "Tolerancia numerica de cobertura", default=1e-9),
    ProfileParameter("max_transverse_north_pct", "Limite transversal norte (%)", "float", True),
    ProfileParameter("max_transverse_south_pct", "Limite transversal sul (%)", "float", True),
    ProfileParameter("table_tilt_deg", "Inclinacao fisica dos modulos (graus)", default=0.0),
    ProfileParameter("north_is_positive_y", "Confirmo que +Y representa norte", "bool", default=False),
    ProfileParameter("axis_height_m", "Altura do eixo de rotacao (m)", "float", True),
    ProfileParameter("min_panel_clearance_m", "Folga minima modulo/solo (m)", default=0.0),
)
FIELD_SETS = {"e01a": A_FIELDS, "e01b": B_FIELDS, "e02": C_FIELDS}


def _parse_one(value: object, parameter: ProfileParameter) -> object:
    if value is None or (isinstance(value, str) and not value.strip()):
        if parameter.optional:
            return None
        raise ValueError(f"Preencha {parameter.label}")
    if parameter.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{parameter.label}: esperado verdadeiro/falso")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{parameter.label}: valor numerico invalido")
    try:
        if parameter.kind == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError()
            raw = str(value).strip()
            if "." in raw and raw.endswith(".0"):
                raw = raw[:-2]
            return int(raw)
        if parameter.kind == "float":
            return float(value)
        if parameter.kind == "string":
            return str(value).strip()
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{parameter.label}: valor invalido ({value!r})") from None
    raise ValueError("Tipo de parametro desconhecido")


def build_profile(stage: str, values: dict[str, object]) -> dict:
    """Valida por meio das mesmas dataclasses utilizadas nas APIs existentes."""
    if stage not in FIELD_SETS:
        raise ValueError("Etapa desconhecida")
    parameters = FIELD_SETS[stage]
    expected = {p.key for p in parameters}
    if set(values) - expected:
        raise ValueError(f"Campos desconhecidos de {stage}: {sorted(set(values)-expected)}")
    content = {
        param.key: _parse_one(values.get(param.key, param.default), param)
        for param in parameters
    }
    if stage == "e01a":
        mode = content.pop("mode")
        fixed_h = content.pop("fixed_h_m")
        if mode not in ("auto", "fixed", "budget"):
            raise ValueError("Modo E01A deve ser auto, fixed ou budget")
        if mode == "fixed" and fixed_h is None:
            raise ValueError("Modo E01A fixed exige passo h")
        if mode != "fixed" and fixed_h is not None:
            raise ValueError("Passo fixo deve ficar vazio nos modos auto e budget")
        config = ResolutionConfig(**content)
        return {"mode": mode, "fixed_h_m": fixed_h, "config": asdict(config)}
    if stage == "e01b":
        cfg = FeatureConfig(**content)
        return {"feature_config": cfg.as_dict()}
    cfg = LabelConfig(**content)
    return {"label_config": cfg.as_dict()}


def normalize_profiles(profiles: dict) -> dict:
    """Proibe executar perfis parciais ou inconsistentes."""
    if set(profiles) != set(FIELD_SETS):
        raise ValueError("Defina os tres perfis E01A, E01B e E02 para processar")
    normalized = {}
    for stage, schema in FIELD_SETS.items():
        payload = profiles[stage]
        if not isinstance(payload, dict):
            raise ValueError(f"Perfil {stage} invalido")
        if stage == "e01a":
            values = {"mode": payload.get("mode"),
                      "fixed_h_m": payload.get("fixed_h_m"),
                      **payload.get("config", {})}
        else:
            key = "feature_config" if stage == "e01b" else "label_config"
            values = payload.get(key, {})
        normalized[stage] = build_profile(stage, values)
    if normalized != profiles:
        # Perfis parciais sao reconstruidos com defaults permitidos.
        # A execucao exige canonicalizacao explicita para consistencia no cache.
        raise ValueError("Perfis nao canonicos; abra e aplique novamente o formulario E01A/B/E02")
    return normalized


def profile_values(profiles: dict, stage: str) -> dict[str, object]:
    """Dados editaveis; nenhum limite nao informado recebe valor arbitrario."""
    params = FIELD_SETS[stage]
    raw = profiles.get(stage, {})
    if stage == "e01a":
        values = {"mode": raw.get("mode"), "fixed_h_m": raw.get("fixed_h_m")}
        values.update(raw.get("config", {}))
    else:
        values = raw.get("feature_config" if stage == "e01b" else "label_config", {})
    return {p.key: values.get(p.key, p.default) for p in params}


def profiles_from_history(manifest: Path) -> dict:
    """Carrega parametros registrados em execucoes existentes, sem adivinhar."""
    from .history import newest_last_valid
    from .labels_sources import json_file
    manifest = Path(manifest).resolve()
    a_dir = default_e01a_dir(manifest)
    b_dir = default_e01b_dir(manifest)
    c_dir = b_dir.parent / "e02"
    result: dict = {}
    selected = newest_last_valid(a_dir, manifest)
    direct_a = a_dir / "e01a_report.json"
    if selected:
        ra = selected[1].report
    elif direct_a.is_file():
        ra = json_file(direct_a)
    else:
        ra = None
    if ra and isinstance(ra.get("config"), dict):
        result["e01a"] = {"mode": ra.get("mode"), "fixed_h_m": ra.get("fixed_h_m"),
                           "config": ra["config"]}
    for stage, root, key in (("e01b", b_dir, "feature_config"),
                             ("e02", c_dir, "label_config")):
        pointer = root / "latest.json"
        if not pointer.is_file():
            continue
        meta = json_file(pointer)
        rel = meta.get("relative_run")
        if not isinstance(rel, str) or Path(rel).is_absolute():
            continue
        run = (root / rel).resolve()
        if not run.is_relative_to(root.resolve()):
            continue
        path = (run / "e01b_report.json" if stage == "e01b"
                else run / "e02_configuration.json")
        if not path.is_file():
            continue
        report = json_file(path)
        config = report.get(key)
        if isinstance(config, dict):
            result[stage] = {key: config}
    return result
