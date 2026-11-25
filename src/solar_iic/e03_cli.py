"""E03 CLI: interface, triagem, plano sem escrita e processamento confirmado."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .e03_experiment import Experiment, load_experiment
from .e03_preflight import inspect
from .e03_pipeline import plan_processing, execute_processing
from .e03_validation import load_samples, diagnose_partitions
from .e03_learning import load_learning_base
from .e03_protocols import create_protocols
from .e03_runs import prepare_run, inspect_run


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IIC E03 — gerenciar e preparar experimentos")
    parser.add_argument("--gui", action="store_true", help="Abrir interface E03")
    parser.add_argument("--experiment", type=Path, help="Configuracao E03 JSON")
    parser.add_argument("--workspace", type=Path, default=Path("."),
                        help="Raiz dos manifestos relativos (padrao: diretorio atual)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit", action="store_true", help="Triagem preliminar somente leitura")
    group.add_argument("--plan", action="store_true", help="Plano verificado, sem alterar arquivos")
    group.add_argument("--splits", action="store_true",
                       help="Avaliar particoes de validacao sem treinar ou escrever arquivos")
    group.add_argument("--prepare", action="store_true",
                       help="Auditar P1/P2/P3, criar e persistir particoes sem treinar")
    group.add_argument("--train", type=Path, metavar="E034_RUN_DIR",
                       help="Treinar classificadores a partir de snapshot E03.4")
    group.add_argument("--training-history", type=Path, metavar="E035_RUN_DIR",
                       help="Validar integridade de uma execução E03.5")
    group.add_argument("--history", type=Path, metavar="RUN_DIR",
                       help="Verificar hashes e estrutura de uma execucao E03")
    group.add_argument("--execute", action="store_true",
                       help="Executar somente as etapas necessarias apos planejamento")
    parser.add_argument("--out", type=Path, default=None,
                        help="Diretorio dos snapshots E03 (opcional)")
    parser.add_argument("--models", type=str, help="Modelos E03.5 separados por vírgula")
    parser.add_argument("--feature-sets", type=str, help="Conjuntos P1/P2/P3 separados por vírgula")
    parser.add_argument("--train-seed", type=int, default=2026,
                        help="Semente E03.5; não modifica as partições E03.4")
    parser.add_argument("--verify-inputs", action="store_true",
                        help="Com --history, conferir novamente as fontes E01A/B/E02")
    parser.add_argument("--yes", action="store_true",
                        help="Confirmacao explicita obrigatoria com --execute")
    parser.add_argument("--no-figures", action="store_true",
                        help="Pular figuras E01B/E02; E01A requer figuras para historico")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.gui and any((args.audit, args.plan, args.execute, args.splits,
                         args.prepare, args.history, args.train, args.training_history)):
        parser.error("--gui nao pode ser combinado com --audit, --plan ou --execute")
    if (args.audit or args.plan or args.execute or args.splits or args.prepare) and args.experiment is None:
        parser.error("Informe --experiment para operacoes CLI")
    if args.execute and not args.yes:
        parser.error("--execute exige --yes (confirmacao explicita)")
    if args.yes and not args.execute:
        parser.error("--yes so pode ser usado com --execute")
    try:
        config = load_experiment(args.experiment) if args.experiment else Experiment()
        if args.audit:
            if not config.manifests:
                parser.error("Adicione ao menos um manifesto ao projeto")
            result = inspect(config, args.workspace)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2 if any(x["status"] == "error" for x in result["datasets"]) else 0
        if args.plan:
            print(json.dumps(plan_processing(config, args.workspace).as_dict(),
                             ensure_ascii=False, indent=2))
            return 0
        if args.history:
            report = inspect_run(args.history, verify_inputs=args.verify_inputs,
                                 workspace=args.workspace)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.training_history:
            from .e03_training import inspect_training
            report = inspect_training(args.training_history)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.train:
            from .e03_training import TrainingConfig, MODEL_NAMES, FEATURE_SETS, train_snapshot
            models = (tuple(x.strip() for x in args.models.split(","))
                      if args.models is not None else MODEL_NAMES)
            feature_sets = (tuple(x.strip() for x in args.feature_sets.split(","))
                            if args.feature_sets is not None else FEATURE_SETS)
            cfg = TrainingConfig(models=models, feature_sets=feature_sets,
                                 seed=args.train_seed)
            report = train_snapshot(args.train, cfg, destination=args.out,
                                    verify_inputs=args.verify_inputs,
                                    workspace=args.workspace,
                                    progress=lambda m: print(m, flush=True))
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.splits:
            plan = plan_processing(config, args.workspace)
            base = load_learning_base(plan, progress=lambda d, n, m: print(
                f"[AUDITORIA {d}/{n}] {m}", flush=True))
            protocols = create_protocols(config, plan, base)
            print(json.dumps({
                "schema": "solar_iic/e03_protocol_diagnostic/1.0",
                "audits": list(base.audit),
                "strategies": {
                    name: [fold.summary(base.samples.label) for fold in folds]
                    for name, folds in protocols.items()
                },
                "note": "Diagnostico sem persistencia; use --prepare para publicar indices."
            }, ensure_ascii=False, indent=2))
            return 0
        if args.prepare:
            report = prepare_run(config, args.workspace, args.out,
                                 progress=lambda m: print(m, flush=True))
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if args.execute:
            plan = plan_processing(config, args.workspace)
            print("Plano aprovado:", json.dumps(plan.as_dict()["summary"], ensure_ascii=False))
            result = execute_processing(config, plan, args.workspace, progress=print,
                                        render_plots=not args.no_figures)
            print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
            return 0
        from .e03_gui import main as gui_main
        return gui_main(experiment=config, workspace=args.workspace)
    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Erro E03: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
