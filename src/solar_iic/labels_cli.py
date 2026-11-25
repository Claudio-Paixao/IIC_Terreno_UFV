"""Entrada CLI/GUI para geracao de rotulos geometricos IIC E02."""
from __future__ import annotations

import argparse
from pathlib import Path

from .labels import LabelConfig
from .labels_workflow import LabelRequest, run_e02


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IIC E02 — favorabilidade geometrica por regras parametrizadas")
    parser.add_argument("--gui", action="store_true", help="Abrir interface Tkinter")
    parser.add_argument("--manifest", type=Path, help="Manifesto TIN aprovado")
    parser.add_argument("--e01b-run", type=Path,
                        help="Pasta de execucao E01B (padrao: ultimo snapshot)")
    parser.add_argument("--e01a-dir", type=Path, help="Pasta dos historicos E01A")
    parser.add_argument("--e01a-report", type=Path,
                        help="Relatorio E01A historico explicito")
    parser.add_argument("--e01a-grid", type=Path,
                        help="Grade E01A historica explicita")
    parser.add_argument("--out", type=Path, help="Destino E02 (padrao: automatico)")
    parser.add_argument("--max-longitudinal-pct", type=float)
    parser.add_argument("--max-transverse-pct", type=float,
                        help="Limite absoluto legado, sem inclinacao de mesa")
    parser.add_argument("--max-transverse-north-pct", type=float,
                        help="Limite relativo para diagnostico; nao rejeita quando altura do eixo informada")
    parser.add_argument("--max-transverse-south-pct", type=float,
                        help="Limite relativo para diagnostico; nao rejeita quando altura do eixo informada")
    parser.add_argument("--table-tilt-deg", type=float, default=0,
                        help="Inclinacao fisica da mesa, que sobe para o sul, 0..90 graus")
    parser.add_argument("--axis-height-m", type=float, default=None,
                        help="Altura vertical do eixo central acima da superficie E01A")
    parser.add_argument("--min-panel-clearance-m", type=float, default=0.,
                        help="Folga vertical minima exigida entre modulo e terreno")
    parser.add_argument("--confirm-y-north", action="store_true",
                        help="Confirmar +Y como norte para classificacao direcional")
    parser.add_argument("--max-rmse-m", type=float, default=None,
                        help="Limite de RMS detrendido [m]; opcional")
    parser.add_argument("--max-abs-residual-m", type=float, default=None,
                        help="Limite de desvio maximo do plano [m]; opcional")
    parser.add_argument("--tin-validate-count", type=int, default=0,
                        help="Numero de mesas para auditoria direta na TIN")
    parser.add_argument("--tin-validate-grid", type=int, default=9)
    parser.add_argument("--tin-validate-seed", type=int, default=2026)
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.gui or (args.manifest is None and args.max_longitudinal_pct is None
                    and args.max_transverse_pct is None):
        from .labels_gui import main as gui_main
        return gui_main()
    for name in ("manifest", "max_longitudinal_pct"):
        if getattr(args, name) is None:
            parser.error(f"Informe --{name.replace('_','-')}")
    if (args.e01a_report is None) != (args.e01a_grid is None):
        parser.error("Informe --e01a-report e --e01a-grid conjuntamente")
    if args.e01a_dir is not None and args.e01a_report is not None:
        parser.error("Use --e01a-dir ou relatorio e grade E01A explicitos")
    try:
        config = LabelConfig(
            max_longitudinal_pct=args.max_longitudinal_pct,
            max_transverse_pct=args.max_transverse_pct,
            max_rmse_m=args.max_rmse_m,
            max_abs_residual_m=args.max_abs_residual_m,
            max_transverse_north_pct=args.max_transverse_north_pct,
            max_transverse_south_pct=args.max_transverse_south_pct,
            table_tilt_deg=args.table_tilt_deg,
            north_is_positive_y=args.confirm_y_north,
            axis_height_m=args.axis_height_m,
            min_panel_clearance_m=args.min_panel_clearance_m)
        result = run_e02(LabelRequest(
            args.manifest, config, args.out, args.e01b_run,
            args.e01a_dir, args.e01a_report, args.e01a_grid,
            args.tin_validate_count, args.tin_validate_grid,
            args.tin_validate_seed),
            progress=lambda pct, message: print(f"{pct}% — {message}"),
            render_plots=not args.no_figures)
    except (ValueError, FileNotFoundError, OSError, KeyError) as exc:
        parser.exit(2, f"Erro E02: {exc}\n")
    print(f"Rotulos: {result.labels_path}")
    print(f"Base E03: {result.e03_path}")
    print(f"Relatorio: {result.report_path}")
    import json
    summary = json.loads(result.report_path.read_text(encoding="utf-8"))
    print(f"Tempo de execucao E02: {summary['execution']['elapsed_s']:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
