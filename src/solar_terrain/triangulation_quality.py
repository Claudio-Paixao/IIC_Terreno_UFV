"""Refinamento geométrico conservador da TIN, sem alterar o relevo interpolado.

Subdividir arestas compartilhadas é preferível a excluir vértices, suavizar
cotas ou retangular o domínio. Cada novo vértice fica no segmento XYZ
original; os planos das faces originais não são alterados.
"""
from __future__ import annotations

from collections import defaultdict
from math import sqrt

import numpy as np


def _shape(coords: np.ndarray, face: np.ndarray) -> tuple[float, float, float]:
    """Qualidade XY [0,1], maior aresta e menor área; usa coordenadas locais."""
    p = coords[np.asarray(face,dtype=int), :2]
    a, b, c = p
    ab=b-a
    bc=c-b
    ca=a-c
    squares=np.array([ab@ab,bc@bc,ca@ca],dtype=float)
    det=float(ab[0]*(c[1]-a[1])-ab[1]*(c[0]-a[0]))
    area=abs(det)*.5
    perimeter_squared=float(squares.sum())
    quality=(4*sqrt(3)*area/perimeter_squared
             if perimeter_squared>0 else 0.)
    return quality, float(np.sqrt(squares.max())), area


def audit_slivers(vertices, faces, handles, *,
                  reference_edge_m, factor=6., min_quality=.01):
    """Identifica faces LONGAS E estreitas; não penaliza relevo inclinado."""
    xyz=np.asarray(vertices,float)
    tri=np.asarray(faces,int)
    if len(tri)!=len(handles):
        raise ValueError("Atribuição de proveniência incompatível com faces")
    local=xyz.copy()
    local[:,:2]-=xyz[:,:2].min(axis=0)
    flagged=[]
    for i,face in enumerate(tri):
        q,edge,area=_shape(local,face)
        if (handles[i]=="LOCAL_PATCH" and q<min_quality and
                edge>factor*reference_edge_m):
            flagged.append((i,q,edge,area))
    return flagged


def refine_patch_slivers(vertices, faces, handles, *,
                         reference_edge_m,
                         factor=6., min_quality=.01,
                         max_splits=48):
    """Subdivide arestas de triângulos muito alongados dos patches locais.

    Cada subdivisão modifica simultaneamente todas as faces incidentes à
    aresta e preserva seus planos 3D (inclusive saliências naturais).
    Só aceita um corte que melhore a pior qualidade XY das faces envolvidas.
    Não muda limites, não introduz valores de Z estimados fora das arestas.
    """
    if not np.isfinite(reference_edge_m) or reference_edge_m<=0:
        raise ValueError("Escala de referência inválida")
    xyz=np.asarray(vertices,float).copy()
    triangles=[tuple(map(int,face)) for face in faces]
    labels=list(handles)
    if len(triangles)!=len(labels):
        raise ValueError("Proveniência das faces inconsistente")
    origin=xyz[:,:2].min(axis=0)
    local=xyz.copy()
    local[:,:2]-=origin
    before=audit_slivers(xyz,triangles,labels,
                         reference_edge_m=reference_edge_m,
                         factor=factor,min_quality=min_quality)
    midpoint_records=[]
    rejected=set()

    for _ in range(max_splits):
        edge_faces=defaultdict(list)
        for i,(a,b,c) in enumerate(triangles):
            for u,v in ((a,b),(b,c),(c,a)):
                edge_faces[tuple(sorted((u,v)))].append(i)

        suspects=audit_slivers(xyz,triangles,labels,
                              reference_edge_m=reference_edge_m,
                              factor=factor,min_quality=min_quality)
        if not suspects:
            break
        changed=False
        # Maiores arestas primeiro; os casos menos severos permanecem como auditoria.
        for idx,quality,length,area in sorted(suspects,key=lambda x:-x[2]):
            face=triangles[idx]
            lengths=[float(np.linalg.norm(local[u,:2]-local[v,:2]))
                     for u,v in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0]))]
            e=int(np.argmax(lengths))
            u,v=(face[e],face[(e+1)%3])
            edge=tuple(sorted((u,v)))
            if edge in rejected:
                continue
            incident=edge_faces[edge]
            if len(incident) not in (1,2):
                rejected.add(edge)
                continue
            # Testar pontos sobre a própria aresta, inclusive próximos à
            # projeção ortogonal da ponta da face estreita. O corte no centro
            # pode PIORAR a qualidade de um triângulo muito assimétrico.
            choices={.125,.25,.375,.5,.625,.75,.875}
            opp=face[(e+2)%3]
            direction=local[v,:2]-local[u,:2]
            extent=float(direction@direction)
            if extent>0:
                projection=float((local[opp,:2]-local[u,:2])@direction/extent)
                if .03<projection<.97:
                    choices.add(projection)
            best=None
            for t in sorted(choices):
                # Não arredondar o ponto: ele deve ficar exatamente
                # na linha dos dois extremos, para não abrir microlacunas.
                m_xy=local[u,:2]+t*direction
                if (np.linalg.norm(m_xy-local[u,:2])<1e-6 or
                        np.linalg.norm(m_xy-local[v,:2])<1e-6):
                    continue
                # Novo vértice está sobre a aresta XYZ existente: não altera
                # as cotas medidas nem o plano de NENHUMA face incidente.
                z=float((1-t)*xyz[u,2]+t*xyz[v,2])
                proposed=np.array([m_xy[0],m_xy[1],z],float)
                test_local=np.vstack((local,proposed))
                test_global=np.vstack((xyz,np.array([m_xy[0]+origin[0],
                                                    m_xy[1]+origin[1],z])))
                mid=len(xyz)
                replacements=[]
                old_quality=[]
                new_quality=[]
                admissible=True
                for parent in incident:
                    a,b,c=triangles[parent]
                    oriented=None
                    for x,y,w in ((a,b,c),(b,c,a),(c,a,b)):
                        if {x,y}=={u,v}:
                            oriented=(x,y,w)
                            break
                    if oriented is None:
                        admissible=False
                        break
                    x,y,w=oriented
                    children=((x,mid,w),(mid,y,w))
                    q0,_,a0=_shape(local,(a,b,c))
                    checks=[_shape(test_local,child) for child in children]
                    if (min(vv[2] for vv in checks)<=1e-8 or
                            abs(sum(vv[2] for vv in checks)-a0)>max(1e-7,1e-8*a0)):
                        admissible=False
                        break
                    old_quality.append(q0)
                    new_quality.extend(vv[0] for vv in checks)
                    replacements.append((parent,children))
                if not admissible:
                    continue
                # O número de faces longas e estreitas não pode AUMENTAR:
                # um corte pode melhorar o ângulo mínimo e ainda criar
                # dois elementos ruins no lugar de um.
                before_bad=sum(
                    labels[parent]=="LOCAL_PATCH"
                    and _shape(local,triangles[parent])[0]<min_quality
                    and _shape(local,triangles[parent])[1]>factor*reference_edge_m
                    for parent in incident)
                after_bad=sum(
                    labels[parent]=="LOCAL_PATCH"
                    and _shape(test_local,child)[0]<min_quality
                    and _shape(test_local,child)[1]>factor*reference_edge_m
                    for parent,children in replacements for child in children)
                if after_bad>before_bad:
                    continue
                gain=min(new_quality)-min(old_quality)*1.001
                if gain<=0:
                    continue
                if best is None or min(new_quality)>best[0]:
                    best=(min(new_quality),test_global,test_local,replacements,z,t)
            if best is None:
                rejected.add(edge)
                continue
            _,test_global,test_local,replacements,z,t=best
            xyz=test_global
            local=test_local
            for parent,children in sorted(replacements,reverse=True):
                label=labels[parent]
                triangles[parent:parent+1]=list(children)
                labels[parent:parent+1]=[label,label]
            midpoint_records.append({
                "xy_m":[float(xyz[-1,0]),float(xyz[-1,1])],
                "source_edge_vertex_ids":[int(u),int(v)],
                "z_m":float(z),
                "incident_faces":len(incident),
                "source_rule":"linear_on_existing_edge",
                "fraction_on_edge":float(t),
            })
            changed=True
            break
        if not changed:
            break

    after=audit_slivers(xyz,triangles,labels,
                        reference_edge_m=reference_edge_m,
                        factor=factor,min_quality=min_quality)
    report={
        "method":"conforming_linear_edge_split/1.1",
        "reference_edge_m":float(reference_edge_m),
        "max_allowed_edge_m":float(factor*reference_edge_m),
        "min_quality_trigger":float(min_quality),
        "flagged_before":len(before),
        "flagged_after":len(after),
        "max_flagged_edge_before_m":max((p[2] for p in before),default=0.),
        "max_flagged_edge_after_m":max((p[2] for p in after),default=0.),
        "edge_splits":len(midpoint_records),
        "new_vertices":len(midpoint_records),
        "source_surface_unchanged_by_splits":True,
        "interpolated_vertex_examples":midpoint_records[:30],
    }
    return np.asarray(xyz,float),np.asarray(triangles,np.int32),labels,report
