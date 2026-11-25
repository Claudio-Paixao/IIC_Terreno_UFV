"""Reconstrução geométrica certificada de uma superfície topográfica 2,5D.

Em vez de excluir faces sobrepostas, reconstrói uma triangulação conforme
sobre o DOMÍNIO definido (perímetro DXF ou contorno inferido da TIN), incluindo
vértices XYZ existentes. Não modifica a malha original.

A reconstrução de conectividade não certifica exatidão altimétrica: cotas
conflitantes ou criadas por interpolação ficam identificadas no relatório.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math

import numpy as np
import shapely
from shapely import STRtree, MultiPoint
from shapely.affinity import translate
from shapely.geometry import Polygon, MultiPolygon

from .mesh import TerrainMesh
from .overlap_quality import find_overlap_conflicts


class ReconstructionError(ValueError):
    """Inconsistência na entrada ou na superfície 2,5D reconstruída."""


def _polygons_of(geom):
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return list(geom.geoms)
    raise ReconstructionError(f"Domínio não poligonal: {geom.geom_type}")


def _polygon_area(mesh: TerrainMesh, origin: np.ndarray):
    faces = mesh.vertices[mesh.faces][:, :, :2] - origin
    if not np.all(np.isfinite(faces)):
        raise ReconstructionError("TIN com vértices não finitos")
    poly = shapely.polygons(faces)
    if not np.asarray(shapely.is_valid(poly)).all():
        raise ReconstructionError("Há triângulos inválidos no levantamento")
    return poly


def _domain(mesh, origin, boundary, fill_holes):
    source = _polygon_area(mesh, origin)
    source_union = shapely.union_all(source)
    if source_union.is_empty or source_union.area <= 0:
        raise ReconstructionError("A TIN não possui domínio horizontal")
    if boundary is not None:
        domain = translate(boundary.geometry, xoff=-float(origin[0]),
                           yoff=-float(origin[1]))
        mode = "explicit_boundary"
        # A saída passa a respeitar exatamente o perímetro, inclusive exclusões.
    elif fill_holes:
        domain = shapely.union_all([Polygon(p.exterior)
                                    for p in _polygons_of(source_union)])
        mode = "inferred_exterior_filled"
    else:
        domain = source_union
        mode = "inferred_union_with_original_holes"
    if domain.is_empty or not domain.is_valid or not _polygons_of(domain):
        raise ReconstructionError("Domínio XY inválido; informe perímetro DXF confiável")
    # Costuras CAD podem criar triângulos de espessura submicrométrica no
    # contorno da união. Normalizar domínio ao micrômetro preserva limites
    # topográficos de interesse e evita partições com 3 pontos colapsados.
    cleaned=shapely.set_precision(domain,1e-6)
    if cleaned.is_empty or not cleaned.is_valid:
        raise ReconstructionError("Precisão não permite domínio XY válido")
    delta=float(domain.symmetric_difference(cleaned).area)
    if delta > max(1e-5,1e-8*float(domain.area)):
        raise ReconstructionError(
            f"Normalização XY modificou {delta:.6g} m² do domínio; "
            "rever precisão do levantamento ou usar perímetro explícito")
    domain=cleaned
    n_source_holes = sum(len(p.interiors) for p in _polygons_of(source_union))
    return domain, source_union, mode, n_source_holes


def _best_source_points(mesh, origin):
    """Agrupa XY e resolve cotas concorrentes usando suporte topológico.

    Não faz média silenciosa de cotas incompatíveis. Escolhe o valor de
    origem presente em mais faces; empates são determinísticos e reportados.
    """
    points = mesh.vertices - np.array([origin[0], origin[1], 0.])
    usage = np.bincount(mesh.faces.reshape(-1), minlength=mesh.n_vertices)
    groups = defaultdict(list)
    for i, p in enumerate(points):
        groups[(round(float(p[0]), 6), round(float(p[1]), 6))].append(i)
    trusted, conflicts = {}, []
    for key, ids in groups.items():
        by_z = defaultdict(lambda: [0, 0, []])
        for i in ids:
            z = float(points[i, 2])
            # Evita subdivisões irrelevantes devidas a ruído numérico submicrométrico.
            zk = round(z, 6)
            by_z[zk][0] += int(usage[i])
            by_z[zk][1] += 1
            by_z[zk][2].append(z)
        ranked = sorted(by_z.items(), key=lambda t: (-t[1][0], -t[1][1], t[0]))
        chosen = float(np.mean(ranked[0][1][2]))
        trusted[key] = chosen
        values = [float(np.mean(data[2])) for _, data in ranked]
        delta = max(values) - min(values)
        if delta > 1e-4:
            conflicts.append({
                "xy_local_m": [float(key[0]), float(key[1])],
                "candidate_z_m": values,
                "selected_z_m": chosen,
                "difference_m": float(delta),
                "rule": "highest_incident_face_support",
            })
    return trusted, conflicts


def _point_elevation(xy: tuple, trusted: dict, point_xy: np.ndarray,
                     z_values: np.ndarray, source_tree, source_tri: np.ndarray,
                     source_faces: np.ndarray, source_support: np.ndarray):
    """Cota de ponto novo: primeiro no plano de uma face da fonte que o contém.

    Se várias faces discordam, usa a de maior suporte topológico;
    na ausência, IDW de pontos próximos, com provenance.
    """
    if xy in trusted:
        return trusted[xy], "source"
    coord = np.asarray(xy, dtype=float)
    candidates = source_tree.query(shapely.Point(*xy), predicate="intersects")
    if len(candidates):
        # Face com maior suporte (quantidade de faces vizinhas por aresta).
        idx = max((int(k) for k in candidates),
                  key=lambda k: (int(source_support[k]), -k))
        p, q, r = source_tri[idx]
        u, v = q[:2]-p[:2], r[:2]-p[:2]
        d = coord-p[:2]
        det = float(u[0]*v[1]-u[1]*v[0])
        if abs(det)>1e-12:
            a = (d[0]*v[1]-d[1]*v[0])/det
            b = (u[0]*d[1]-u[1]*d[0])/det
            z = float(p[2]+a*(q[2]-p[2])+b*(r[2]-p[2]))
            return z, "source_face_interpolation"
    distance2 = np.sum((point_xy-coord)**2, axis=1)
    count = min(6, len(distance2))
    closest = np.argpartition(distance2, count-1)[:count]
    if np.min(distance2[closest]) < 1e-16:
        return float(z_values[closest[np.argmin(distance2[closest])]]), "source_nearest"
    weights=1/np.maximum(distance2[closest], 1e-16)
    return float(np.dot(weights,z_values[closest])/weights.sum()), "local_inverse_distance"


def _conform_rebuilt_edges(vertices, faces, origin, *, max_passes=8):
    """Divide arestas não conformes que contêm vértices de faces vizinhas.

    A cota de cada vértice já está definida globalmente. A subdivisão
    preserva esse valor em ambos os lados, garantindo continuidade C0,
    mesmo quando a biblioteca Delaunay omite um ponto collinear na borda.
    """
    from collections import Counter
    xyz=np.asarray(vertices,dtype=np.float64)
    xy=xyz[:,:2]-origin
    tree=STRtree(shapely.points(xy))
    faces=[tuple(map(int,f)) for f in faces]
    tolerance=1e-8
    for _ in range(max_passes):
        counts=Counter(tuple(sorted((u,v))) for a,b,c in faces
                       for u,v in ((a,b),(b,c),(c,a)))
        updated=[]
        changed=0
        for a,b,c in faces:
            split=False
            for u,v,w in ((a,b,c),(b,c,a),(c,a,b)):
                # Arestas internas também podem ter vértices de um patch
                # exatamente sobre elas. Subdividir AS DUAS faces incidentes
                # para evitar junção em T em uma aresta compartilhada.
                p,q=xy[u],xy[v]
                diff=q-p
                length2=float(diff@diff)
                if length2<=tolerance*tolerance:
                    continue
                length=math.sqrt(length2)
                query=shapely.box(float(min(p[0],q[0])-tolerance),
                                  float(min(p[1],q[1])-tolerance),
                                  float(max(p[0],q[0])+tolerance),
                                  float(max(p[1],q[1])+tolerance))
                hits=[]
                for j in tree.query(query):
                    j=int(j)
                    if j in (u,v,w):
                        continue
                    delta=xy[j]-p
                    t=float(delta@diff)/length2
                    if not tolerance/length<t<1-tolerance/length:
                        continue
                    cross=abs(float(diff[0]*delta[1]-diff[1]*delta[0]))
                    if cross/length<=tolerance:
                        hits.append((t,j))
                if hits:
                    path=[u]+[j for _,j in sorted(hits)]+[v]
                    updated.extend((path[k],path[k+1],w)
                                   for k in range(len(path)-1))
                    changed+=1
                    split=True
                    break
            if not split:
                updated.append((a,b,c))
        faces=updated
        if not changed:
            return np.asarray(faces,dtype=np.int32)
    raise ReconstructionError("Junções em T persistentes após refinar arestas")


def _reconstruct_continuous_tin_global_legacy(
    mesh: TerrainMesh, *,
    boundary=None,
    fill_holes: bool = True,
    max_interpolated_fraction: float = .50,
) -> TerrainMesh:
    """Reconstrói triangulação do perímetro e amostras XYZ existentes.

    Primeiro triangula com restrição ao perímetro usando GEOS/CDT;
    depois cada triângulo convexo é subdividido com todos os pontos
    originais internos (inclusive os localizados sobre arestas).
    A escolha de z em vértices repetidos é auditável. Cada operação é
    executada em coordenadas locais para reduzir erros com UTM.

    Se falhar qualquer verificação geométrica, NÃO retorna uma superfície.
    """
    if not (0 <= max_interpolated_fraction <= 1):
        raise ReconstructionError("Limite de interpolação fora de [0,1]")
    if mesh.n_faces < 1:
        raise ReconstructionError("TIN sem faces")
    if mesh.metadata.get("units_internal", "m") != "m":
        raise ReconstructionError("TIN deve utilizar metros")
    if not mesh.attributes:
        mesh.compute_attributes()
    origin = mesh.vertices[:, :2].min(axis=0)
    target, source_domain, mode, initial_holes = _domain(mesh, origin, boundary,
                                                        fill_holes)
    trusted, conflicts = _best_source_points(mesh, origin)
    # GEOS trabalha em X/Y locais. Todas as amostras originais pertinentes
    # entram na triangulação; o limite fica exatamente conformado.
    point_xy=np.asarray(list(trusted), dtype=float)
    point_z=np.asarray(list(trusted.values()), dtype=float)
    if len(point_xy) < 3:
        raise ReconstructionError("Pontos insuficientes")
    sample_tree=STRtree(shapely.points(point_xy))
    source_tris=mesh.vertices[mesh.faces].copy()
    source_tris[:, :, :2]-=origin
    source_poly=_polygon_area(mesh, origin)
    source_tree=STRtree(source_poly)
    source_neighbors=mesh.attributes["neighbors"]
    source_support=np.sum(source_neighbors>=0,axis=1)

    # CDT do perímetro (não Delaunay do convex hull). Cada triângulo
    # resultante está integralmente contido em target. Triangular seus
    # pontos interiores não altera seu perímetro nem atravessa reentrâncias.
    base = shapely.get_parts(shapely.constrained_delaunay_triangles(target))
    if not len(base):
        raise ReconstructionError("A triangulação restrita do domínio está vazia")
    all_xy={}
    vertices=[]
    faces=[]
    synthetic=[]
    provenance={"source":0, "source_face_interpolation":0,
                "source_nearest":0, "local_inverse_distance":0}
    def vertex_at(pt):
        key=(round(float(pt[0]),6),round(float(pt[1]),6))
        if key not in all_xy:
            z,rule=_point_elevation(key,trusted,point_xy,point_z,source_tree,
                                    source_tris,mesh.faces,source_support)
            idx=len(vertices)
            all_xy[key]=idx
            vertices.append([key[0]+origin[0],key[1]+origin[1],z])
            provenance[rule] = provenance.get(rule,0)+1
            if rule != "source":
                synthetic.append({
                    "xy_m": [key[0]+float(origin[0]), key[1]+float(origin[1])],
                    "z_m": z, "provenance":rule,
                })
        return all_xy[key]
    for tri in base:
        candidates=sample_tree.query(tri,predicate="covers")
        coords=shapely.get_coordinates(tri)[:3]
        if len(candidates):
            coords=np.concatenate((coords,point_xy[candidates]),axis=0)
        # Remover coordenadas repetidas sem deslocar amostras; Shapely
        # executa Delaunay para o interior da face convexa de base.
        coords=np.unique(np.round(coords,6),axis=0)
        triangles=shapely.get_parts(shapely.delaunay_triangles(MultiPoint(coords)))
        if not len(triangles):
            raise ReconstructionError("Não foi possível triangular uma partição")
        parts_area=0.
        for part in triangles:
            area=float(part.area)
            if area <= 1e-12:
                continue
            if not tri.covers(part.representative_point()):
                raise ReconstructionError("Triangulação saiu de uma partição do domínio")
            xyz=shapely.get_coordinates(part)[:3]
            nodes=[vertex_at(p) for p in xyz]
            if len(set(nodes)) < 3:
                raise ReconstructionError("Três vértices de triângulo foram consolidados")
            u=np.asarray(vertices[nodes[1]])[:2]-vertices[nodes[0]][:2]
            v=np.asarray(vertices[nodes[2]])[:2]-vertices[nodes[0]][:2]
            cross=float(u[0]*v[1]-u[1]*v[0])
            if abs(cross)<1e-10:
                raise ReconstructionError("Reconstrução criou triângulo XY degenerado")
            if cross<0:
                nodes[1],nodes[2]=nodes[2],nodes[1]
            faces.append(nodes)
            parts_area+=area
        if abs(parts_area-tri.area)>max(1e-8,tri.area*1e-9):
            raise ReconstructionError("Uma partição foi triangulada com perda de área")
    if not faces:
        raise ReconstructionError("Nenhuma face foi reconstruída")
    if len(synthetic)/len(vertices) > max_interpolated_fraction:
        raise ReconstructionError(
            f"Fraçao de vertices com cota inferida "
            f"{len(synthetic)/len(vertices):.2%} supera teto "
            f"{max_interpolated_fraction:.2%}")
    faces = _conform_rebuilt_edges(vertices,faces,origin)
    metadata=deepcopy(mesh.metadata)
    metadata.pop("validation",None)
    process={
        "operation":"reconstruct_surface_xy",
        "algorithm":"constrained_delaunay_partition_and_all_xyz_samples",
        "domain_mode":mode,
        "fill_source_holes":bool(fill_holes),
        "source_domain_area_m2":float(source_domain.area),
        "target_domain_area_m2":float(target.area),
        "source_interior_holes":int(initial_holes),
        "source_faces":int(mesh.n_faces),
        "source_vertices":int(mesh.n_vertices),
        "z_conflict_count":len(conflicts),
        "z_conflicts":conflicts,
        "interpolated_vertices":len(synthetic),
        "interpolated_vertex_examples":synthetic[:50],
        "interpolation_rules":provenance,
        "max_interpolated_fraction":max_interpolated_fraction,
        "boundary_metadata":deepcopy(boundary.metadata) if boundary else None,
    }
    metadata.setdefault("processing_history",[]).append(process)
    output=TerrainMesh(np.asarray(vertices,dtype=float),
                       np.asarray(faces,dtype=np.int32),
                       metadata=metadata,
                       source_handles=["RECONSTRUCTED"]*len(faces))
    output.compute_attributes()
    validate_continuous_tin(output, target=target, origin=origin)
    return output


def validate_continuous_tin(mesh, *, target, origin):
    """Certifica a geometria inteira: sobreposição, cobertura e conformidade.

    Comparação com o target é obrigatória: ausência de sobreposição apenas
    não identifica lacunas dentro do perímetro.
    """
    if mesh.metadata["validation"]["non_manifold_edges"]:
        from collections import defaultdict
        incident=defaultdict(list)
        for i,(a,b,c) in enumerate(mesh.faces):
            for u,v in ((a,b),(b,c),(c,a)):
                incident[tuple(sorted((int(u),int(v))))].append(i)
        areas=np.asarray(mesh.attributes["area_xy_m2"],float)
        repeated=[{"edge":tuple(map(int,edge)),
                   "coordinates":mesh.vertices[list(edge),:2].round(8).tolist(),
                   "faces":[{"index":int(j),"area":float(areas[j]),
                             "handle":mesh.source_handles[j]
                             if len(mesh.source_handles)==mesh.n_faces else ""}
                            for j in hits]}
                  for edge,hits in incident.items() if len(hits)>2][:6]
        raise ReconstructionError(
            f"{mesh.metadata['validation']['non_manifold_edges']} arestas "
            f"não-manifold, exemplos: {repeated}")
    polys=_polygon_area(mesh, origin)
    if not bool(shapely.coverage_is_valid(polys)):
        invalid=shapely.coverage_invalid_edges(polys)
        loc=np.flatnonzero(~np.asarray(shapely.is_empty(invalid)))
        sample=[{
            "edge":shapely.to_wkt(invalid[int(j)],rounding_precision=9),
            "face_area_m2":float(shapely.area(polys[int(j)])),
            "face":int(j),
        } for j in loc[:4]]
        raise ReconstructionError(
            f"Malha não conforme: {len(loc)} faces têm arestas incompatíveis "
            f"(T-junction/cruzamento). Exemplos: {sample}")
    total=sum(map(float,shapely.area(polys)))
    expected=float(target.area)
    area_error=abs(total-expected)
    tolerance=max(1e-6,1e-8*expected)
    if area_error > tolerance:
        raise ReconstructionError(
            f"Soma de áreas diverge do domínio por {area_error:.6g} m²")
    united=shapely.union_all(polys)
    gap=float(target.difference(united).area)
    outside=float(united.difference(target).area)
    if max(gap,outside) > tolerance:
        raise ReconstructionError(
            f"Domínio incompleto: {gap:.6g} m² sem cobertura e "
            f"{outside:.6g} m² fora do perímetro (limite {tolerance:.6g})")
    if len(find_overlap_conflicts(mesh)):
        raise ReconstructionError("Restam faces sobrepostas após a reconstrução")
    # Distinção física: um anel residual com menos de 2e-6 m²
    # corresponde a uma micro-lacuna de até 2 mm² em um modelo XY
    # quantizado ao micrômetro. Não equiparar isso a um vazio topográfico
    # visível. Reportar explicitamente cada quantidade abaixo da precisão,
    # sem ocultar vazios reais.
    numerical_limit_m2=2e-6
    unexpected=[]
    for poly in _polygons_of(united):
        for ring in poly.interiors:
            inside=Polygon(ring)
            if target.covers(inside.representative_point()):
                unexpected.append(float(inside.area))
    significant=[area for area in unexpected if area>numerical_limit_m2]
    numerical=[area for area in unexpected if area<=numerical_limit_m2]
    if significant:
        raise ReconstructionError(
            f"Persistem {len(significant)} lacunas interiores acima da "
            f"tolerância geométrica {numerical_limit_m2:g} m²: "
            f"{significant[:10]}")
    report=mesh.metadata.setdefault("reconstruction_validation",{})
    report.update({
        "status":"valid_geometry",
        "expected_area_xy_m2":expected,
        "actual_coverage_area_xy_m2":float(united.area),
        "area_uncovered_m2":gap,
        "area_outside_m2":outside,
        "coverage_ratio":1.0-gap/expected,
        "unintended_interior_holes":len(significant),
        "sub_resolution_hole_count":len(numerical),
        "sub_resolution_hole_area_m2":float(sum(numerical)),
        "sub_resolution_hole_tolerance_m2":numerical_limit_m2,
        "total_faces":mesh.n_faces,
        "non_manifold_edges":0,
        "overlap_pairs":0,
        "coverage_is_valid":True,
    })
    return report


def reconstruct_continuous_tin(
    mesh: TerrainMesh, *, boundary=None, fill_holes: bool = True,
    max_interpolated_fraction: float = .50,
    refine_elongated_faces: bool = True,
) -> TerrainMesh:
    """Reconstrução LOCAL por padrão: preserva a triangulação confiável.

    O método global anterior é mantido apenas para comparação técnica,
    não como fallback silencioso: as diagonais do perímetro causavam
    vincos e triângulos em leque na topografia reconstruída.
    """
    from .local_repair import repair_tin_local

    if mesh.n_faces<1:
        raise ReconstructionError("TIN sem faces")
    origin=mesh.vertices[:,:2].min(axis=0)
    target,source_domain,mode,initial_holes=_domain(mesh,origin,boundary,fill_holes)
    result=repair_tin_local(
        mesh,target=target,origin=origin,source_domain=source_domain,
        mode=mode,initial_holes=initial_holes,boundary=boundary,
        max_interpolated_fraction=max_interpolated_fraction,
        refine_elongated_faces=refine_elongated_faces,
    )
    operation=result.metadata["processing_history"][-1]
    if boundary is not None:
        operation["boundary_metadata"]=deepcopy(boundary.metadata)
    return result
