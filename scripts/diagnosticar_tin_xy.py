"""Auditoria somente leitura de sobreposições de área entre faces TIN em XY.

Exemplo:
  .venv\\Scripts\\python.exe scripts/diagnosticar_tin_xy.py data/input/Areal.dae

CSV exportado em data/output/diagnosticos, sem remover faces ou modificar fonte.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely import STRtree

from solar_terrain.dae_importer import import_dae
from solar_terrain.dataset import load_dataset


def _z_on_face(triangle, xy):
    p0, p1, p2 = triangle
    v1 = p1[:2]-p0[:2]
    v2 = p2[:2]-p0[:2]
    delta = np.asarray(xy, dtype=float)-p0[:2]
    det = v1[0]*v2[1]-v1[1]*v2[0]
    alpha=(delta[0]*v2[1]-delta[1]*v2[0])/det
    beta=(v1[0]*delta[1]-v1[1]*delta[0])/det
    return float(p0[2]+alpha*(p1[2]-p0[2])+beta*(p2[2]-p0[2]))


def audit_mesh_xy(mesh, *, batch_size=1000):
    """Lista interseções entre triângulos que tenham área XY positiva.

    Campos: ids/handles, área e diferença das cotas no ponto representativo
    de cada interseção. Somatórios por pares não correspondem necessariamente
    à área da união quando mais de duas faces coincidem.
    """
    points=np.asarray(mesh.vertices,dtype=float)
    faces=np.asarray(mesh.faces,dtype=int)
    origin=points[:,:2].min(axis=0)
    triangles=points[faces]
    polygons=shapely.polygons(triangles[:,:,:2]-origin)
    tree=STRtree(polygons)
    area=np.asarray(shapely.area(polygons),float)
    handles=mesh.source_handles if len(mesh.source_handles)==len(faces) else []
    overlaps=[]
    for begin in range(0,len(polygons),batch_size):
        ii,jj=tree.query(polygons[begin:begin+batch_size],predicate="intersects")
        ii=ii+begin
        keep=ii<jj
        ii,jj=ii[keep],jj[keep]
        if not len(ii):
            continue
        intersections=shapely.intersection(polygons[ii],polygons[jj])
        sizes=np.asarray(shapely.area(intersections))
        tolerance=np.maximum(1e-12,np.minimum(area[ii],area[jj])*1e-9)
        ids=np.flatnonzero(sizes>tolerance)
        for k in ids:
            i,j=int(ii[k]),int(jj[k])
            anchor=shapely.get_coordinates(shapely.point_on_surface(intersections[k]))[0]
            worldxy=anchor+origin
            z1=_z_on_face(triangles[i],worldxy)
            z2=_z_on_face(triangles[j],worldxy)
            overlaps.append({
                "face_a":i,"face_b":j,
                "handle_a":handles[i] if handles else "",
                "handle_b":handles[j] if handles else "",
                "intersection_area_m2":float(sizes[k]),
                "x_m":float(worldxy[0]),"y_m":float(worldxy[1]),
                "z_a_m":z1,"z_b_m":z2,"abs_z_difference_m":abs(z1-z2),
            })
    return sorted(overlaps,key=lambda row:row["intersection_area_m2"],reverse=True)


def main(argv=None):
    parser=argparse.ArgumentParser(
        description="Identifica faces de TIN que se sobrepõem no plano XY (sem alterar dados)")
    parser.add_argument("source",type=Path,help="DAE original ou manifesto *.manifest.json")
    parser.add_argument("--artifact",choices=("original","filtrado","recortado","filtrado.recortado"))
    parser.add_argument("--out",type=Path,help="Caminho do CSV de diagnóstico")
    args=parser.parse_args(argv)
    if not args.source.is_file():
        parser.error(f"Arquivo inexistente: {args.source}")
    if args.source.suffix.lower()==".dae":
        if args.artifact:
            parser.error("--artifact somente se aplica ao manifesto")
        mesh=import_dae(args.source)
    elif args.source.suffix.lower()==".json":
        mesh=load_dataset(args.source,artifact=args.artifact)
    else:
        parser.error("Entrada precisa ser DAE ou manifesto JSON")
    path=args.out or Path("data/output/diagnosticos")/(args.source.name.split(".")[0]+"_xy_overlaps.csv")
    overlap=audit_mesh_xy(mesh)
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=("face_a","face_b","handle_a","handle_b","intersection_area_m2",
            "x_m","y_m","z_a_m","z_b_m","abs_z_difference_m")
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(overlap)
    affected={i for row in overlap for i in (row["face_a"],row["face_b"])}
    print(f"Faces da TIN: {len(mesh.faces)}")
    print(f"Pares com sobreposicao de area XY: {len(overlap)}")
    print(f"Faces envolvidas: {len(affected)}")
    if overlap:
        print(f"Maior area entre duas faces: {overlap[0]['intersection_area_m2']:.6f} m2")
        print(f"Maior diferenca de cota na intersecao: "
              f"{max(r['abs_z_difference_m'] for r in overlap):.6f} m")
        for row in overlap[:5]:
            print(f"  faces {row['face_a']} e {row['face_b']} "
                  f"({row['handle_a']} / {row['handle_b']}): "
                  f"intersecao={row['intersection_area_m2']:.6f} m2, "
                  f"dif. de cotas={row['abs_z_difference_m']:.6f} m")
    print(f"Relatorio CSV: {path}")
    return 0


if __name__=="__main__":
    sys.exit(main())
