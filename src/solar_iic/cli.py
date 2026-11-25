"""E01A: execução headless completa; argumentos ausentes abrem GUI pré-preenchida."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .resolution import ResolutionConfig
from .workflow import RunRequest, run_e01a


def make_parser():
    p=argparse.ArgumentParser(description="IIC E01A: seleção e avaliação da grade TIN")
    p.add_argument("manifest",type=Path,nargs="?",help="Manifesto .manifest.json")
    p.add_argument("--gui",action="store_true",help="Abrir GUI, mesmo com argumentos completos")
    p.add_argument("--no-gui",action="store_true",
                   help="Exigir CLI completa; falhar se faltar parâmetro")
    p.add_argument("--artifact",default=None)
    p.add_argument("--out",type=Path,help="Diretório de saída")
    p.add_argument("--mode",choices=("auto","fixed","budget"),default=None)
    p.add_argument("--h","--fixed-h",dest="fixed_h",type=float,
                   help="Lado h (m), somente modo fixed")
    p.add_argument("--min-h",type=float,help="Mínimo h (m), somente auto")
    p.add_argument("--max-h",type=float,help="Máximo h (m), somente auto")
    p.add_argument("--precision",type=float,default=None,help="Passo da busca, somente auto")
    p.add_argument("--rmse",type=float,help="Limite RMSE (m)")
    p.add_argument("--p99",type=float,help="Limite P99 absoluto (m)")
    p.add_argument("--max-error",type=float,help="Limite máximo absoluto observado (m)")
    p.add_argument("--coverage",type=float,default=None,
                   help="Cobertura bilinear mínima (0..1)")
    p.add_argument("--component-coverage",type=float,default=None)
    p.add_argument("--max-cells",type=int,default=None,
                   help="Orçamento fixado no budget; proteção em auto/fixed")
    p.add_argument("--samples",type=int,default=None)
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--initial-probes",type=int,default=12)
    p.add_argument("--max-evaluations",type=int,default=120)
    return p


def _preset(args, mode):
    return {key:value for key,value in {
        "manifest":str(args.manifest) if args.manifest else None,
        "out":str(args.out) if args.out else None,
        "mode":mode,
        "artifact":args.artifact,
        "h":args.fixed_h,
        "min_h":args.min_h,
        "max_h":args.max_h,
        "precision":args.precision,
        "rmse":args.rmse,
        "p99":args.p99,
        "max_error":args.max_error,
        "coverage":args.coverage,
        "component_coverage":args.component_coverage,
        "cells":args.max_cells,
        "samples":args.samples,
        "seed":args.seed,
    }.items() if value is not None}


def _missing(args, mode):
    missing = []
    for name, value in [("manifest",args.manifest),("--out",args.out),
                        ("--rmse",args.rmse),("--p99",args.p99),
                        ("--max-error",args.max_error),
                        ("--coverage",args.coverage),
                        ("--component-coverage",args.component_coverage)]:
        if value is None: missing.append(name)
    if mode=="auto":
        if args.min_h is None: missing.append("--min-h")
        if args.max_h is None: missing.append("--max-h")
    elif mode=="fixed":
        if args.fixed_h is None: missing.append("--h")
    elif mode=="budget":
        if args.max_cells is None: missing.append("--max-cells")
    return missing


def main(argv: list[str] | None = None) -> int:
    argv=list(sys.argv[1:] if argv is None else argv)
    if not argv or argv==["--gui"]:
        from .gui import main as gui_main
        return gui_main()
    parser=make_parser()
    args=parser.parse_args(argv)
    mode=args.mode or ("fixed" if args.fixed_h is not None else "auto")
    if args.gui and args.no_gui:
        parser.error("--gui e --no-gui são incompatíveis")
    if mode!="fixed" and args.fixed_h is not None:
        parser.error("--h só se aplica ao modo fixed")
    if mode!="auto" and (args.min_h is not None or args.max_h is not None or
                          args.precision is not None):
        parser.error("--min-h, --max-h e --precision só se aplicam ao modo auto")
    if mode=="budget" and (args.initial_probes!=12 or args.max_evaluations!=120):
        parser.error("--initial-probes/--max-evaluations aplicam-se ao modo auto")
    missing=_missing(args,mode)
    if args.gui or missing:
        if missing and args.no_gui:
            parser.error("Parâmetros obrigatórios ausentes: "+", ".join(missing))
        from .gui import main as gui_main
        return gui_main(_preset(args,mode))
    # Os campos irrelevantes não precisam ser preenchidos, inclusive na CLI.
    cfg=ResolutionConfig(
        min_h_m=args.min_h if mode=="auto" else .5,
        max_h_m=args.max_h if mode=="auto" else 5.,
        h_precision_m=(args.precision if args.precision is not None else .05),
        max_rmse_m=args.rmse,max_p99_m=args.p99,
        max_abs_error_m=args.max_error,
        min_coverage=args.coverage if args.coverage is not None else .99,
        min_component_coverage=(args.component_coverage
                                if args.component_coverage is not None else .90),
        sample_count=args.samples if args.samples is not None else 8192,
        seed=args.seed if args.seed is not None else 2026,
        max_cells=args.max_cells if args.max_cells is not None else 1_000_000,
        initial_probes=args.initial_probes,
        max_evaluations=args.max_evaluations)
    try:
        output=run_e01a(RunRequest(args.manifest,args.out,cfg,mode,args.fixed_h,args.artifact))
    except (ValueError,FileNotFoundError,OSError) as exc:
        parser.error(str(exc))
    report=output.report
    chosen=report["selected"]
    print(f"Modo: {mode} | estado: {report['search_status']}")
    if chosen:
        print(f"h={chosen['h_m']:.8g} m | aprovado={chosen['feasible']} | "
              f"cobertura bilinear={100*chosen['coverage']:.3f}% | "
              f"células={chosen['total_cells']} / {cfg.max_cells} | motivo={chosen['reason']}")
        print(f"RMSE={chosen['rmse_m']} | P99={chosen['p99_abs_error_m']} | "
              f"erro máximo={chosen['max_abs_error_m']}")
    else:
        print("Sem grade construída dentro do orçamento")
    spatial=report.get("domain_coverage")
    if spatial:
        print(f"Cobertura do domínio XY={100*spatial['domain_coverage']:.3f}% | "
              f"células parciais={spatial['partial_cells']}")
    print(f"Relatório: {output.report_path}")
    print(f"Candidatos: {output.csv_path}")
    elapsed=output.report.get("execution",{}).get("elapsed_s")
    if elapsed is not None:
        print(f"Tempo de processamento E01A: {elapsed:.2f} s")
    return output.exit_code


if __name__=="__main__":
    raise SystemExit(main())
