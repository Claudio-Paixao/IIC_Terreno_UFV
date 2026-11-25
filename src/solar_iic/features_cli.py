"""CLI independente da E01A para extrair atributos geométricos E01B."""
from __future__ import annotations

import argparse
from pathlib import Path

from .features import FeatureConfig
from .features_workflow import FeatureRequest, run_e01b
from .features_sources import discover_e01a, default_e01b_dir


def make_parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description="IIC E01B — atributos geométricos multiescala")
    p.add_argument("--gui",action="store_true",help="Abrir interface gráfica E01B")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--e01a-report",type=Path)
    p.add_argument("--e01a-grid",type=Path)
    p.add_argument("--e01a-dir",type=Path,help="Pasta E01A alternativa, se fora do padrão")
    p.add_argument("--out",type=Path,help="Diretório de resultados E01B (padrão: automático)")
    p.add_argument("--artifact",type=str,default=None)
    p.add_argument("--length",type=float,help="Comprimento da mesa (m)")
    p.add_argument("--width",type=float,help="Largura da mesa (m)")
    p.add_argument("--orientation",type=int,choices=(0,90),default=90,
                   help="Azimute do comprimento: 0 N–S, 90 L–O")
    medium=p.add_mutually_exclusive_group()
    medium.add_argument("--medium-cells",type=int,default=None)
    medium.add_argument("--medium-m",type=float,default=None)
    p.add_argument("--far-length-factor",type=float,default=3.)
    p.add_argument("--far-width-factor",type=float,default=3.)
    p.add_argument("--max-window-samples",type=int,default=250000)
    p.add_argument("--no-figures",action="store_true")
    return p


def main(argv:list[str]|None=None) -> int:
    p=make_parser()
    args=p.parse_args(argv)
    if args.gui or (args.manifest is None and args.e01a_grid is None
                    and args.e01a_report is None and args.out is None):
        from .features_gui import main as gui_main
        return gui_main()
    if (args.e01a_report is None) != (args.e01a_grid is None):
        p.error("Informe --e01a-report e --e01a-grid juntos, ou nenhum dos dois")
    if args.e01a_dir is not None and args.e01a_report is not None:
        p.error("--e01a-dir não pode ser combinado com caminhos E01A explícitos")
    for key in ("manifest","length","width"):
        if getattr(args,key) is None:
            p.error(f"Informe --{key.replace('_','-')}")
    try:
        cfg=FeatureConfig(
            table_length_m=args.length,table_width_m=args.width,
            table_azimuth_deg=args.orientation,
            medium_window_cells=(5 if args.medium_m is None and args.medium_cells is None
                                 else args.medium_cells),
            medium_window_m=args.medium_m,
            far_length_factor=args.far_length_factor,
            far_width_factor=args.far_width_factor,
            max_window_samples=args.max_window_samples)
        if args.e01a_report is None:
            detected=discover_e01a(args.manifest,artifact=args.artifact,
                                   e01a_dir=args.e01a_dir)
            report_path,grid_path=detected.report,detected.grid
            print(f"E01A selecionada automaticamente ({detected.mode}, "
                  f"{detected.origin}): {report_path}")
        else:
            report_path,grid_path=args.e01a_report,args.e01a_grid
        destination=args.out if args.out is not None else default_e01b_dir(args.manifest)
        output=run_e01b(FeatureRequest(
            args.manifest,report_path,grid_path,destination,cfg,args.artifact),
            progress=print,render_plots=not args.no_figures)
    except (ValueError,FileNotFoundError,OSError) as exc:
        p.exit(2,f"Erro E01B: {exc}\n")
    print(f"Base: {output.csv_path}")
    print(f"Relatório: {output.report_path}")
    import json
    recorded=json.loads(output.report_path.read_text(encoding="utf-8"))
    elapsed=recorded.get("execution",{}).get("elapsed_s")
    if elapsed is not None:
        print(f"Tempo de processamento E01B: {elapsed:.2f} s")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
