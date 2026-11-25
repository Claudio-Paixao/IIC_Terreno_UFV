"""Linha de comando para importação reproduzível e execução sem interface."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .dxf_importer import import_dxf, inspect_dxf
from .dae_importer import import_dae, inspect_dae
from .mesh_quality import long_edge_summary
from .overlap_quality import overlap_summary
from .clip import import_boundary_dxf, inspect_boundary_dxf
from .pipeline import process_mesh
from .dataset import export_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Importa DXF 3DFACE ou COLLADA DAE para TIN métrico")
    parser.add_argument("file", type=Path)
    parser.add_argument("--units", choices=["m", "mm", "cm", "ft", "in", "km", "auto"], default=None,
                        help="Padrão: metros para DXF, unidade declarada para DAE")
    parser.add_argument("--layer", default=None, help="Camada de 3DFACE (somente DXF)")
    parser.add_argument("--crs", default=None, help="CRS horizontal informado pelo usuário (ex.: EPSG:31983)")
    parser.add_argument("--out", type=Path, help="Pasta de saída do conjunto padronizado (raiz.etapa.npz/json e manifesto)")
    parser.add_argument("--png", type=Path, help="Exporta uma imagem PNG da superfície")
    parser.add_argument("--plan", action="store_true", help="Imagem PNG em planta 2D")
    parser.add_argument("--inspect", action="store_true", help="Apenas mostra entidades e camadas")
    parser.add_argument("--edge-report", action="store_true",
                        help="Diagnóstico estatístico das maiores arestas horizontais")
    parser.add_argument("--max-edge-xy", type=float, default=None,
                        help="Remove faces com alguma aresta horizontal acima do limite em metros")
    parser.add_argument("--repair", choices=("auto","always","off"), default="auto",
                        help="Diagnosticar e reconstruir TIN se necessário (padrão: auto)")
    parser.add_argument("--preserve-source-holes", action="store_true",
                        help="Não preencher vazios já presentes no contorno inferido; use apenas com exclusões reais")
    parser.add_argument("--overlap-report", action="store_true",
                        help="Examinar pares com sobreposição XY, sem aplicar filtro")
    parser.add_argument("--overlap-policy", choices=("safe","heuristic"), default=None,
                        help="Resolver conflitos XY: conservador ou heurístico experimental")
    parser.add_argument("--overlap-max-removed", type=float, default=.15,
                        help="Fração máxima de faces removidas (padrão 0.15)")
    parser.add_argument("--overlap-max-domain-loss", type=float, default=.03,
                        help="Fração máxima de área única XY perdida (padrão 0.03)")
    parser.add_argument("--clip-dxf", type=Path, default=None,
                        help="DXF com poligonais de perímetro e exclusão")
    parser.add_argument("--exterior-layer", action="append", default=[],
                        help="Camada(s) do perímetro; pode repetir")
    parser.add_argument("--exclude-layer", action="append", default=[],
                        help="Camada(s) das exclusões; pode repetir")
    parser.add_argument("--clip-units", choices=["m", "mm", "cm", "ft", "in", "km", "auto"],
                        default="m", help="Unidade do DXF de limites (padrão m)")
    parser.add_argument("--inspect-boundary", action="store_true",
                        help="Inspeciona camadas do --clip-dxf e encerra")
    args = parser.parse_args(argv)
    if args.inspect_boundary:
        if not args.clip_dxf:
            parser.error("--inspect-boundary exige --clip-dxf")
        print(json.dumps(inspect_boundary_dxf(args.clip_dxf), indent=2, ensure_ascii=False))
        return 0
    if args.overlap_policy and args.repair!="off":
        parser.error("--overlap-policy elimina faces sem preencher vazios e exige "
                     "--repair off. Prefira a reconstrução contínua.")
    if args.clip_dxf and not args.exterior_layer:
        parser.error("--clip-dxf exige pelo menos um --exterior-layer")
    if args.exterior_layer and not args.clip_dxf:
        parser.error("--exterior-layer exige --clip-dxf")
    is_dae = args.file.suffix.lower() == ".dae"
    if args.file.suffix.lower() not in (".dae", ".dxf"):
        parser.error("Formato não suportado: use .dxf ou .dae")
    if args.inspect:
        inspector = inspect_dae if is_dae else inspect_dxf
        print(json.dumps(inspector(args.file), ensure_ascii=False, indent=2))
        return 0
    importer = import_dae if is_dae else import_dxf
    units = args.units if args.units is not None else ("auto" if is_dae else "m")
    mesh = importer(args.file, units=units, layer=args.layer, crs=args.crs)
    original = mesh
    if args.edge_report:
        print(json.dumps(long_edge_summary(mesh, args.max_edge_xy), ensure_ascii=False, indent=2))
    if args.overlap_report:
        print(json.dumps(overlap_summary(mesh), ensure_ascii=False, indent=2))
    boundary = (import_boundary_dxf(args.clip_dxf, exterior_layers=args.exterior_layer,
                                    exclusion_layers=args.exclude_layer, units=args.clip_units,
                                    crs=args.crs) if args.clip_dxf else None)
    mesh = process_mesh(
        mesh, max_edge_xy=args.max_edge_xy, boundary=boundary,
        overlap_policy=args.overlap_policy,
        overlap_max_removed_fraction=args.overlap_max_removed,
        overlap_max_domain_loss_fraction=args.overlap_max_domain_loss,
        repair=args.repair,fill_holes=not args.preserve_source_holes)
    if args.repair=="off" and args.out:
        from .pipeline import diagnose_surface
        diagnosis=diagnose_surface(mesh,boundary=boundary)
        if diagnosis["needs_reconstruction"]:
            parser.error("Superfície possui conflitos XY ou vazios internos; "
                         "exportação não permitida sem reconstrução contínua. "
                         "Retire --repair off.")
    if args.out:
        manifest_path = export_dataset(args.out, original, mesh)
        print(f"Manifesto: {manifest_path}")
    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from .plotting import plot_terrain
        fig = Figure(figsize=(10, 7), dpi=125)
        plot_terrain(mesh, fig, three_d=not args.plan, boundary=boundary)
        args.png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.png, dpi=125)
    print(json.dumps({"vertices": mesh.n_vertices, "triangles": mesh.n_faces,
                      **mesh.metadata["validation"],
                      "reconstruction_validation": mesh.metadata.get("reconstruction_validation"),
                      "reconstruction": next((op for op in reversed(
                          mesh.metadata.get("processing_history",[]))
                          if op.get("operation")=="reconstruct_surface_xy"),None)},
                      indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
