"""Processamento reversível e validação da TIN 2,5D antes de exportar."""
from __future__ import annotations

from .mesh import TerrainMesh
from .mesh_quality import filter_long_edges
from .overlap_quality import resolve_overlaps_xy, find_overlap_conflicts
from .clip import ClipBoundary, clip_mesh
from .reconstruction import reconstruct_continuous_tin


def diagnose_surface(mesh: TerrainMesh, *, boundary: ClipBoundary | None = None) -> dict:
    """Avalia se a fonte já apresenta faces coincidentes ou vazios interiores."""
    import shapely
    from shapely.geometry import Polygon

    pts=mesh.vertices[mesh.faces][:,:,:2]
    origin=mesh.vertices[:,:2].min(axis=0)
    union=shapely.union_all(shapely.polygons(pts-origin))
    regions = [union] if union.geom_type == "Polygon" else list(union.geoms)
    holes=sum(len(p.interiors) for p in regions)
    conflicts=find_overlap_conflicts(mesh)
    outside_boundary=0.
    if boundary is not None:
        from shapely.affinity import translate
        target=translate(boundary.geometry,xoff=-float(origin[0]),
                         yoff=-float(origin[1]))
        outside_boundary=float(target.difference(union).area)
    return {
        "source_faces":mesh.n_faces,
        "xy_overlap_pairs":len(conflicts),
        "inferred_source_interior_holes":holes,
        "non_manifold_edges":mesh.metadata.get("validation",{}).get("non_manifold_edges",0),
        "explicit_boundary":boundary is not None,
        "uncovered_explicit_boundary_m2":outside_boundary,
        "needs_reconstruction":bool(conflicts or holes or
                                     outside_boundary>max(1e-7,1e-9*union.area)),
        "source_domain_area_m2":float(union.area),
    }


def process_mesh(original: TerrainMesh, *, max_edge_xy: float | None = None,
                 boundary: ClipBoundary | None = None,
                 overlap_policy: str | None = None,
                 overlap_max_removed_fraction: float = .15,
                 overlap_max_domain_loss_fraction: float = .03,
                 repair: str = "auto",
                 fill_holes: bool = True, progress_update=None,
                 refine_elongated_faces: bool = True) -> TerrainMesh:
    """Diagnostica e reconstrói a TIN, sem modificar a original.

    repair="auto" exige reconstrução em caso de vazios, sobreposição ou
    perímetro explícito. "always" refaz a conectividade sempre. "off" só
    serve para auditoria legada e NÃO homologa geometrias incorretas.
    """
    def update(pct, message):
        if progress_update is not None:
            progress_update(pct,message)
    update(0,"Verificando parâmetros de processamento")
    if repair not in ("auto","always","off"):
        raise ValueError("repair deve ser auto, always ou off")
    mesh=original
    if max_edge_xy is not None:
        mesh=filter_long_edges(mesh,max_edge_xy)
    update(20,"Filtro de arestas concluído")
    if overlap_policy is not None:
        if repair != "off":
            raise ValueError("Filtro de exclusão de faces é incompatível com reconstrução contínua. Use repair='off' só para diagnóstico legado.")
        mesh=resolve_overlaps_xy(mesh,policy=overlap_policy,
               max_removed_fraction=overlap_max_removed_fraction,
               max_domain_loss_fraction=overlap_max_domain_loss_fraction)
    update(40,"Tratamento de sobreposições concluído")
    if repair != "off":
        needs=(repair=="always" or diagnose_surface(mesh,boundary=boundary)["needs_reconstruction"])
        update(62,"Diagnóstico do domínio concluído")
        if needs:
            update(70,"Reconstruindo a TIN (tempo dependente da geometria)")
            result=reconstruct_continuous_tin(
                mesh,boundary=boundary,fill_holes=fill_holes,
                refine_elongated_faces=refine_elongated_faces)
            update(100,"Reconstrução geométrica concluída")
            return result
        if boundary is not None:
            # TIN fonte já válida e cobre todo o perímetro: preservar o
            # recorte exato legado em vez de retriangular desnecessariamente.
            update(70,"Recortando a TIN")
            result=clip_mesh(mesh,boundary)
            update(100,"Recorte concluído")
            return result
        update(100,"TIN validada sem necessidade de reconstrução")
        return mesh
    if boundary is not None:
        update(70,"Recortando a TIN")
        mesh=clip_mesh(mesh,boundary)
    update(100,"Processamento da TIN concluído")
    return mesh
