"""Reparo LOCAL de TIN 2,5D: preservar faces confiáveis e fechar apenas lacunas.

Não usar triangulação do perímetro de todo o empreendimento seguida de
inserção dos pontos: ela cria diagonais longas e vincos artificiais.
O domínio é dividido entre faces preservadas e regiões que precisam
de nova triangulação. As altitudes das novas amostras interiores são
estimadas harmonicamente a partir das cotas do contorno da lacuna.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from math import sqrt

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import Point, Polygon, LineString

from .mesh import TerrainMesh
from .overlap_quality import resolve_overlaps_xy, find_overlap_conflicts


def _polygons(geom):
    if geom.is_empty:
        return []
    if geom.geom_type=="Polygon":
        return [geom]
    if geom.geom_type=="MultiPolygon":
        return list(geom.geoms)
    if geom.geom_type=="GeometryCollection":
        return [p for g in geom.geoms for p in _polygons(g)]
    raise ValueError(f"Geometria de lacuna não poligonal: {geom.geom_type}")


def _slope_statistics(mesh):
    slopes=np.asarray(mesh.attributes["slope_percent"],float)
    finite=slopes[np.isfinite(slopes)]
    return dict(p50=float(np.percentile(finite,50)),
                p95=float(np.percentile(finite,95)),
                p99=float(np.percentile(finite,99)),
                max=float(np.max(finite))) if len(finite) else {}


def _smooth_interiors(xy, z, tri, free, *, iterations=1500):
    """Extensão harmônica discreta de z, com cotas do contorno fixas.

    O peso 1/distância horizontal é positivo: cada atualização é média
    ponderada dos vizinhos, sem criar novos extremos altimétricos.
    """
    if not free:
        return
    adjacency=defaultdict(dict)
    for a,b,c in tri:
        for u,v in ((a,b),(b,c),(c,a)):
            d=float(np.linalg.norm(xy[u]-xy[v]))
            if d<1e-9:
                raise ValueError("Aresta nula na triangulação reparada")
            weight=1/d
            adjacency[int(u)][int(v)]=weight
            adjacency[int(v)][int(u)]=weight
    ids=sorted(free)
    patch_nodes={int(i) for tri in tri for i in tri}
    fixed=sorted(patch_nodes-set(ids))
    if len(fixed)<3:
        raise ValueError("Fronteira insuficiente para interpolação do reparo")
    # Tendência afim estimada das cotas do contorno. O uso do RESÍDUO
    # harmônico reproduz exatamente um plano inclinado e preserva a
    # continuidade da declividade regional muito melhor do que a média
    # direta de z em uma triangulação irregular.
    center=np.mean(np.asarray([xy[i] for i in fixed]),axis=0)
    design=np.asarray([[xy[i][0]-center[0],xy[i][1]-center[1],1.]
                       for i in fixed],dtype=float)
    values=np.asarray([z[i] for i in fixed],float)
    coef,*_=np.linalg.lstsq(design,values,rcond=None)
    trend=np.asarray([(xy[i][0]-center[0])*coef[0]+
                      (xy[i][1]-center[1])*coef[1]+coef[2]
                      for i in range(len(xy))],float)
    residual=np.asarray(z,dtype=float)-trend
    for i in ids:
        if not np.isfinite(residual[i]):
            residual[i]=0.
    for _ in range(iterations):
        old=np.asarray([residual[i] for i in ids],float)
        for i in ids:
            neigh=adjacency[i]
            if not neigh:
                raise ValueError("Vértice interpolado sem vizinhos")
            denom=sum(neigh.values())
            residual[i]=sum(w*residual[j] for j,w in neigh.items())/denom
        if np.max(abs(np.asarray([residual[i] for i in ids])-old))<1e-7:
            break
    for i in ids:
        z[i]=float(trend[i]+residual[i])


def repair_tin_local(mesh, *, target, origin, source_domain,
                     mode, initial_holes, boundary=None,
                     max_interpolated_fraction=.50,
                     refine_elongated_faces=True):
    """Reconstrói lacunas preservando as faces não conflitantes da TIN.

    1. Seleção auxiliar de faces não sobrepostas, sem exportar sua malha;
    2. diferença entre domínio ALVO e faces retidas -> regiões a reparar;
    3. CDT **somente das lacunas**, sem diagonais que atravessem o terreno;
    4. inserção de pontos interiores apenas em lacunas muito grandes;
    5. altitudes dos novos pontos por interpolação harmônica de contorno;
    6. validação final via união XY + conformidade + E01A na camada superior.

    Falhas não resultam em um artefato parcialmente reparado.
    """
    from .reconstruction import (
        ReconstructionError, validate_continuous_tin, _conform_rebuilt_edges,
        _best_source_points,
    )
    if not (0<=max_interpolated_fraction<=1):
        raise ReconstructionError("max_interpolated_fraction inválido")
    source_conflicts=find_overlap_conflicts(mesh)
    if source_conflicts:
        try:
            retained=resolve_overlaps_xy(mesh,policy="heuristic",
                                         max_removed_fraction=.99,
                                         max_domain_loss_fraction=.99)
        except Exception as exc:
            raise ReconstructionError(
                f"Não foi possível selecionar faces confiáveis: {exc}") from exc
    else:
        retained=mesh
    if boundary is not None:
        # Perímetro real tem prioridade; não preservar triângulos fora
        # dele, inclusive faces parcialmente cortadas.
        from .clip import clip_mesh
        retained=clip_mesh(retained,boundary)
    # Coordenadas UTM são sempre trabalhadas em referencial local e precisão
    # métrica fixa de 1 micrômetro, coerente com o domínio validado.
    source_xy=np.round(np.asarray(retained.vertices[:,:2],float)-origin,6)
    source_faces=np.asarray(retained.faces,int)
    # A importação CAD pode conservar lâminas quase colineares cuja área
    # é submilimétrica, mas cujas arestas têm ~1 m. Essas faces podem
    # colocar uma TERCEIRA face sobre uma aresta de um patch. Removê-las
    # somente quando forem simultaneamente minúsculas E degeneradas
    # em razão de aspecto, e fechar a região pela CDT local.
    triangle_xy=source_xy[source_faces]
    ab=triangle_xy[:,1]-triangle_xy[:,0]
    ac=triangle_xy[:,2]-triangle_xy[:,0]
    bc=triangle_xy[:,2]-triangle_xy[:,1]
    projected_area=0.5*np.abs(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0])
    longest2=np.maximum.reduce((
        np.sum(ab*ab,axis=1),
        np.sum(ac*ac,axis=1),
        np.sum(bc*bc,axis=1)))
    wafer=(projected_area<1e-4)&(
        projected_area/np.maximum(longest2,1e-12)<1e-6)
    wafer_removed=int(wafer.sum())
    source_faces=source_faces[~wafer]
    if not len(source_faces):
        raise ReconstructionError("Todas as faces seriam descartadas")
    source_xyz=np.column_stack((source_xy+origin,retained.vertices[:,2]))
    # As faces escolhidas podem conter junções em T herdadas do COLLADA.
    # Soldar coordenadas sobre a grade métrica e subdividir os segmentos
    # que contenham outros vértices é reparo TOPOLÓGICO sem inventar z.
    conform=_conform_rebuilt_edges(source_xyz,source_faces,origin)
    source_faces=np.asarray(conform,dtype=int)
    original_conformity_faces=len(source_faces)
    # Algumas malhas importadas apresentam interseções sub-tolerância ou
    # arestas que se cruzam sem novo vértice. coverage_is_valid é mais
    # rigoroso que a auditoria de sobreposição por área. Retirar SOMENTE
    # as faces diretamente envolvidas (preferindo a menor área) e
    # recuperar seu domínio na triangulação do patch.
    conformity_removed=0
    conformity_cap=max(10,int(mesh.n_faces*.10))
    while True:
        src_polys=shapely.polygons(source_xy[source_faces])
        invalid=shapely.coverage_invalid_edges(src_polys)
        bad=np.flatnonzero(~shapely.is_empty(invalid))
        if not len(bad):
            break
        if conformity_removed>=conformity_cap:
            raise ReconstructionError(
                f"Conformidade exige descartar mais de {conformity_cap} "
                "faces; fonte exige inspeção da triangulação.")
        areas=np.asarray(shapely.area(src_polys[bad]),float)
        candidate=int(bad[int(np.argmin(areas))])
        source_faces=np.delete(source_faces,candidate,axis=0)
        conformity_removed+=1
        if not len(source_faces):
            raise ReconstructionError("Seleção de faces confiáveis ficou vazia")
    existing=shapely.union_all(src_polys)
    domain=shapely.set_precision(target,1e-6)
    patches=shapely.set_precision(domain.difference(existing),1e-6)
    # Não suprimir patchs pequenos: só ignorar diferenças de área nula.
    holes=[p for p in _polygons(patches) if p.area>1e-10]
    xy=[]
    z=[]
    index={}
    ambiguity=[]
    # A reconstrução não usa cotas de triângulos DESCARTADOS. Escolher cotas
    # consistentes dos vértices retidos, por suporte de faces incidentes.
    _,source_z_conflicts=_best_source_points(mesh,origin)
    source_heights,z_conflicts=_best_source_points(retained,origin)
    def add(x,y,alt=None, *, origin_kind="source"):
        digits=12 if origin_kind=="boundary_interpolated" else 6
        key=(round(float(x),digits),round(float(y),digits))
        if key not in index:
            if alt is None:
                alt=source_heights.get(key)
            i=len(xy)
            index[key]=i
            xy.append(np.array(key,dtype=float))
            z.append(float(alt) if alt is not None else np.nan)
        return index[key]
    faces=[]
    for a,b,c in source_faces:
        tri=[add(*source_xy[i],alt=retained.vertices[i,2]) for i in (a,b,c)]
        faces.append(tri)
    retained_count=len(faces)
    # Duplicatas XY com cota diversa: usar solução coerente da malha retida
    # para todos os triângulos que compartilham o mesmo XY.
    for key,i in index.items():
        if key in source_heights:
            z[i]=float(source_heights[key])

    # Arestas da malha preservada permitem atribuir z ao contorno da lacuna
    # sem recorrer ao plano de faces descartadas, que causariam vincos.
    edge_items={}
    for a,b,c in faces:
        for u,v in ((a,b),(b,c),(c,a)):
            edge_items[tuple(sorted((u,v)))]=None
    edgelines=[LineString([xy[u],xy[v]]) for u,v in edge_items]
    endpoints=list(edge_items)
    edge_tree=STRtree(edgelines)
    def interpolate_boundary(p):
        pt=Point(float(p[0]),float(p[1]))
        close=edge_tree.query(pt.buffer(2e-5))
        best=None
        for j in close:
            j=int(j)
            line=edgelines[j]
            distance=float(line.distance(pt))
            if best is None or distance<best[0]:
                best=(distance,j)
        if best is None or best[0]>2e-5:
            # Face espúria eliminada junto ao perímetro pode deixar pontos
            # da fronteira sem suporte direto. Usar estimativa de vizinhos
            # próximos, sem incorporar altitudes das faces descartadas.
            distances=np.linalg.norm(np.asarray(xy)-p,axis=1)
            close_ids=np.argsort(distances)[:min(8,len(xy))]
            values=np.asarray(z)[close_ids]
            good=np.isfinite(values)
            if not np.any(good):
                raise ReconstructionError(
                    f"Sem cotas confiáveis próximas à borda {p}")
            close_ids=close_ids[good]
            distances=distances[close_ids]
            weights=1/np.maximum(distances,1e-5)**2
            ambiguity.append({
                "xy_local_m":[float(p[0]),float(p[1])],
                "distance_to_reference_m":float(np.min(distances)),
                "rule":"edge_without_neighbor_inverse_distance",
            })
            altitude=float(np.dot(np.asarray(z)[close_ids],weights)/weights.sum())
            return np.asarray(p,dtype=float),altitude
        u,v=endpoints[best[1]]
        d=xy[v]-xy[u]
        t=max(0.,min(1.,float(np.dot(p-xy[u],d)/np.dot(d,d))))
        projected=xy[u]+t*d
        altitude=float((1-t)*z[u]+t*z[v])
        # O vértice de interseção da GEOS pode ter erro ~0,5 µm após
        # set_precision; projetá-lo de volta para a aresta preservada
        # elimina pequenos cruzamentos e junções em T artificiais.
        return projected,altitude

    # Mediana de arestas da topografia retida determina escala do
    # refinamento; não usar dimensões globais do perímetro.
    lengths=np.asarray([np.linalg.norm(xy[u]-xy[v]) for u,v in endpoints])
    positive=lengths[lengths>1e-8]
    h=float(np.median(positive)) if len(positive) else 1.
    h=max(h,0.01)
    max_patch_triangle_area=1.75*h*h
    interpolated=[]
    patch_stats=[]
    for patch_id,patch in enumerate(sorted(holes,key=lambda p:p.area,reverse=True)):
        # Todas as faces da lacuna usam a mesma triangulação restrita à
        # fronteira. Não gerar diagonais ligando o perímetro global.
        pieces=shapely.get_parts(shapely.constrained_delaunay_triangles(patch))
        if not len(pieces):
            raise ReconstructionError("Falha ao triangular a lacuna local")
        candidate=[]
        for part in pieces:
            pts=shapely.get_coordinates(part)[:3]
            # Pontos de contorno não são Steiner: obter z apenas da malha
            # preservada ou interpolar linearmente uma aresta vizinha.
            corner=[]
            for p in pts:
                k=(round(float(p[0]),6),round(float(p[1]),6))
                if k in index:
                    corner.append(index[k])
                else:
                    aligned,zz=interpolate_boundary(np.asarray(k,dtype=float))
                    corner.append(add(*aligned,alt=zz,
                                      origin_kind="boundary_interpolated"))
                    interpolated.append({"xy":[float(aligned[0]),float(aligned[1])],
                                         "type":"boundary_linear"})
            candidate.append(corner)
        # Refinamento progressivo dos triângulos muito grandes, SEM mexer
        # na aresta do contorno com o terreno preservado. Triângulos locais
        # são subdivididos em três pelo centroide, em vez de formar leques
        # atravessando toda a superfície.
        new_interior=[]
        for _ in range(3):
            next_tri=[]
            changed=False
            for a,b,c in candidate:
                p,q,r=xy[a],xy[b],xy[c]
                area=abs(float((q[0]-p[0])*(r[1]-p[1])-
                                (q[1]-p[1])*(r[0]-p[0])))*.5
                if area > max_patch_triangle_area and len(new_interior)<2000:
                    center=(p+q+r)/3
                    k=(round(float(center[0]),6),round(float(center[1]),6))
                    if k not in index:
                        zz=(z[a]+z[b]+z[c])/3
                        # Três amostras da fronteira da lacuna são usadas
                        # apenas como inicialização. A etapa harmônica
                        # abaixo determina a cota definitiva.
                        if not np.isfinite(zz):
                            zz=np.nanmean(np.array([z[a],z[b],z[c]]))
                        idx=add(*k,alt=zz,origin_kind="harmonic")
                        new_interior.append(idx)
                        interpolated.append({"xy":[float(k[0]),float(k[1])],
                                             "type":"harmonic_from_patch_boundary"})
                        next_tri.extend(((a,b,idx),(b,c,idx),(c,a,idx)))
                        changed=True
                        continue
                next_tri.append((a,b,c))
            candidate=next_tri
            if not changed:
                break
        # Extensão harmônica dentro da região reconstruída, mantendo
        # todas as cotas do contorno fixas (sem alterar pontos medidos).
        if new_interior:
            _smooth_interiors(xy,z,candidate,set(new_interior))
        patch_stats.append({"patch":patch_id,"area_xy_m2":float(patch.area),
                            "new_faces":len(candidate),
                            "new_interior_vertices":len(new_interior)})
        faces.extend(candidate)
    if not holes and not source_conflicts:
        raise ReconstructionError("Nenhum reparo geométrico necessário")
    if len(interpolated)/max(1,len(xy))>max_interpolated_fraction:
        raise ReconstructionError(
            f"Vértices novos: {len(interpolated)/len(xy):.2%} supera o limite "
            f"{max_interpolated_fraction:.2%}; forneça cotas de controle.")
    if not np.isfinite(z).all():
        raise ReconstructionError("Vértices sem cota após reparo local")
    faces=_conform_rebuilt_edges(np.column_stack((np.asarray(xy)+origin,np.asarray(z))),
                                faces,origin)
    # Uma interseção GEOS em contorno quase colinear pode produzir uma
    # face microscópica (no Palmeiras: 1,3e-10 m²) ao dividir arestas.
    # Não preservá-la como uma terceira face de uma aresta longa.
    # A diferença de cobertura permitida é muito inferior à tolerância
    # explícita de validação em metros quadrados.
    fxy=np.asarray(xy)[faces]
    det=(fxy[:,1,0]-fxy[:,0,0])*(fxy[:,2,1]-fxy[:,0,1])-(
         fxy[:,1,1]-fxy[:,0,1])*(fxy[:,2,0]-fxy[:,0,0])
    tiny=np.abs(det)*.5 < 1e-8
    microscopic_removed=int(tiny.sum())
    if microscopic_removed:
        faces=faces[~tiny]
    # Subdivisões são restritas a arestas de faces longas e estreitas dos
    # patches. O ponto novo interpola o próprio segmento XYZ, preservando
    # a superfície 2,5D (sem suavização de rochas, taludes ou cupinzeiros).
    from .triangulation_quality import refine_patch_slivers, audit_slivers
    current_xyz=np.column_stack((np.asarray(xy)+origin,np.asarray(z)))
    current_handles=(["PRESERVED"]*retained_count+
                     ["LOCAL_PATCH"]*(len(faces)-retained_count))
    if refine_elongated_faces:
        current_xyz,faces,current_handles,quality_report=refine_patch_slivers(
            current_xyz,faces,current_handles,reference_edge_m=h)
    else:
        flagged=audit_slivers(current_xyz,faces,current_handles,
                              reference_edge_m=h)
        quality_report={
            "method":"conforming_linear_edge_split/1.0",
            "enabled":False,"reference_edge_m":float(h),
            "flagged_before":len(flagged),"flagged_after":len(flagged),
            "max_flagged_edge_before_m":max((v[2] for v in flagged),default=0.),
            "max_flagged_edge_after_m":max((v[2] for v in flagged),default=0.),
            "edge_splits":0,"new_vertices":0,
            "source_surface_unchanged_by_splits":True,
            "interpolated_vertex_examples":[],
        }
    extra_vertices=int(quality_report["new_vertices"])
    metadata=deepcopy(mesh.metadata)
    metadata.pop("validation",None)
    process={
        "operation":"reconstruct_surface_xy",
        "algorithm":"preserved_source_faces_local_cdt_affine_harmonic_patch_v3",
        "domain_mode":mode,
        "fill_source_holes":bool(mode!="inferred_union_with_original_holes"),
        "source_domain_area_m2":float(source_domain.area),
        "target_domain_area_m2":float(target.area),
        "source_interior_holes":int(initial_holes),
        "source_faces":int(mesh.n_faces),
        "source_vertices":int(mesh.n_vertices),
        "retained_faces":int(retained_count),
        "replaced_source_faces":int(mesh.n_faces-retained_count),
        "repaired_patch_count":len(holes),
        "faces_dropped_for_conformity":int(conformity_removed),
        "tiny_degenerate_faces_removed":int(wafer_removed),
        "microscopic_patch_faces_removed":int(microscopic_removed),
        "faces_after_edge_conformity":int(original_conformity_faces),
        "patched_area_m2":float(sum(p.area for p in holes)),
        "patches":patch_stats[:100],
        "z_conflict_count":len(source_z_conflicts),
        "z_conflicts":source_z_conflicts,
        "retained_xy_z_conflict_count":len(z_conflicts),
        "boundary_weak_support_count":len(ambiguity),
        "boundary_weak_support_examples":ambiguity[:50],
        "interpolated_vertices":len(interpolated)+extra_vertices,
        "interpolated_vertex_examples":(
            interpolated+[
                {"xy":v["xy_m"],"type":"linear_on_existing_edge"}
                for v in quality_report["interpolated_vertex_examples"]
            ])[:50],
        "interpolation_rules":{
            "source_vertices":int(len(xy)-len(interpolated)),
            "boundary_linear":sum(v["type"]=="boundary_linear" for v in interpolated),
            "harmonic":sum(v["type"]=="harmonic_from_patch_boundary"
                           for v in interpolated),
            "edge_linear":extra_vertices,
        },
        "triangulation_quality":quality_report,
        "max_interpolated_fraction":max_interpolated_fraction,
        "boundary_metadata":deepcopy(boundary.metadata) if boundary else None,
        "median_retained_edge_m":h,
    }
    metadata.setdefault("processing_history",[]).append(process)
    output=TerrainMesh(current_xyz,np.asarray(faces,dtype=np.int32),
                       metadata=metadata,source_handles=current_handles)
    output.compute_attributes()
    validation=validate_continuous_tin(output,target=target,origin=origin)
    # Superfície sem sobreposição não basta: registrar qualidade altimétrica.
    s0=_slope_statistics(retained)
    s1=_slope_statistics(output)
    validation["slope_source_p99_percent"]=s0["p99"]
    validation["slope_result_p99_percent"]=s1["p99"]
    validation["patch_area_fraction"]=process["patched_area_m2"]/float(target.area)
    validation["retained_source_faces"]=retained_count
    validation["interpolated_vertices"]=len(interpolated)+extra_vertices
    validation["triangulation_quality"]=quality_report
    validation["algorithm"]=process["algorithm"]
    return output
