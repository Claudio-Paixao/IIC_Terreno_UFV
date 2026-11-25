"""E03.5: metricas binarias auditaveis, classe 1 = favoravel.

As metricas condicionadas a ambas as classes permanecem indefinidas quando
uma delas nao ocorre no teste; nunca sao preenchidas artificialmente com zero.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _ratio(num: int, den: int) -> float | None:
    return float(num / den) if den else None


def binary_metrics(y_true, y_pred, score=None) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Rotulos de teste vazios ou com formas invalidas")
    if not np.all(np.isin(y, (0, 1))) or not np.all(np.isin(p, (0, 1))):
        raise ValueError("Avaliacao requer classes binarias 0/1")
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tp = int(np.sum((y == 1) & (p == 1)))
    r0, r1 = _ratio(tn, tn+fp), _ratio(tp, tp+fn)
    precision1 = _ratio(tp, tp+fp)
    precision0 = _ratio(tn, tn+fn)
    f1_0 = _ratio(2*tn, 2*tn+fp+fn)
    f1_1 = _ratio(2*tp, 2*tp+fp+fn)
    both = (tn + fp) > 0 and (tp + fn) > 0
    values = {
        "n": int(len(y)), "support_0": tn+fp, "support_1": fn+tp,
        "confusion_matrix_0_1": [[tn, fp], [fn, tp]],
        "accuracy": float((tn+tp)/len(y)),
        "balanced_accuracy": float((r0+r1)/2) if both else None,
        "recall_unfavorable_0": r0,
        "recall_favorable_1": r1,
        "precision_unfavorable_0": precision0,
        "precision_favorable_1": precision1,
        "false_favorable_rate": _ratio(fp, fp+tn),
        "f1_macro": float((f1_0+f1_1)/2) if both and f1_0 is not None and f1_1 is not None else None,
        "f1_favorable_1": f1_1,
        "roc_auc": None, "average_precision_favorable_1": None,
        "undefined_reasons": {},
    }
    if not both:
        for key in ("balanced_accuracy", "f1_macro", "roc_auc", "average_precision_favorable_1"):
            values["undefined_reasons"][key] = "single_class_test"
    if precision1 is None:
        values["undefined_reasons"]["precision_favorable_1"] = "no_predicted_favorable"
    if precision0 is None:
        values["undefined_reasons"]["precision_unfavorable_0"] = "no_predicted_unfavorable"
    if r0 is None:
        values["undefined_reasons"]["recall_unfavorable_0"] = "no_true_unfavorable"
        values["undefined_reasons"]["false_favorable_rate"] = "no_true_unfavorable"
    if r1 is None:
        values["undefined_reasons"]["recall_favorable_1"] = "no_true_favorable"
    if score is not None:
        s = np.asarray(score, dtype=np.float64)
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError("Escores de decisao invalidos")
        if both:
            values["roc_auc"] = float(roc_auc_score(y, s))
            values["average_precision_favorable_1"] = float(average_precision_score(y, s))
    else:
        for key in ("roc_auc", "average_precision_favorable_1"):
            if both:
                values["undefined_reasons"][key] = "score_unavailable"
    return values


def macro_by_terrain(records: list[dict], key: str) -> dict:
    """Media primeiro por terreno, depois entre terrenos, sem peso por n.

    Se qualquer terreno nao tem a metrica definida, a media completa e null.
    Retorna tambem cobertura para distinguir ausencia de desempenho baixo.
    """
    groups: dict[str, list[float | None]] = {}
    for rec in records:
        groups.setdefault(rec["terrain"], []).append(rec["metrics"].get(key))
    by_terrain = {}
    for terrain, scores in groups.items():
        if scores and all(v is not None and np.isfinite(v) for v in scores):
            by_terrain[terrain] = float(np.mean(scores))
        else:
            by_terrain[terrain] = None
    valid = [v for v in by_terrain.values() if v is not None]
    return {
        "value": float(np.mean(valid)) if len(valid) == len(by_terrain) and valid else None,
        "by_terrain": by_terrain,
        "terrains_defined": len(valid), "terrains_total": len(by_terrain),
        "status": "defined" if len(valid) == len(by_terrain) and valid else "undefined_in_some_terrains",
    }