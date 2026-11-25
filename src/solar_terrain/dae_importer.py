"""Importa malhas COLLADA/DAE trianguladas para a TIN métrica do Módulo 01.

Sem inferência de CRS; utiliza unidades, eixo vertical e transformações da cena.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import hashlib
import math
import xml.etree.ElementTree as ET

import numpy as np

from .dxf_importer import UNIT_TO_METERS
from .mesh import TerrainMesh


class DAEImportError(ValueError):
    """Arquivo COLLADA ausente, malformado ou incompatível com o importador."""


def _read(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise DAEImportError(f"XML COLLADA inválido: {exc}") from exc
    if root.tag.rsplit('}', 1)[-1] != 'COLLADA' or '}' not in root.tag:
        raise DAEImportError("O arquivo não contém um documento COLLADA com namespace válido")
    ns = root.tag.partition('}')[0] + '}'
    return path, root, lambda name: ns + name


def _asset(root, tag):
    asset = root.find(tag('asset'))
    unit = asset.find(tag('unit')) if asset is not None else None
    try:
        factor = float(unit.get('meter', '1')) if unit is not None else 1.0
    except ValueError as exc:
        raise DAEImportError('Fator de unidade COLLADA inválido') from exc
    if not (math.isfinite(factor) and factor > 0):
        raise DAEImportError('Fator de unidade COLLADA deve ser positivo e finito')
    up = asset.findtext(tag('up_axis'), 'Y_UP') if asset is not None else 'Y_UP'
    up = up.strip()
    if up not in ('X_UP', 'Y_UP', 'Z_UP'):
        raise DAEImportError(f'Eixo vertical COLLADA desconhecido: {up}')
    return factor, unit.get('name', 'meter') if unit is not None else 'meter', up


def _axis_up_to_z(up: str) -> np.ndarray:
    return {
        'Z_UP': np.eye(3),
        'Y_UP': np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float),
        'X_UP': np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float),
    }[up]


def _local_transform(node, tag) -> np.ndarray:
    transform = np.eye(4)
    for item in node:
        kind = item.tag.rsplit('}', 1)[-1]
        if kind not in {'matrix', 'translate', 'scale', 'rotate', 'lookat', 'skew'}:
            continue
        if kind in {'lookat', 'skew'}:
            raise DAEImportError(f'Transformação COLLADA não suportada: {kind}')
        values = np.fromstring(item.text or '', sep=' ', dtype=float)
        mat = np.eye(4)
        if kind == 'matrix':
            if len(values) != 16:
                raise DAEImportError('Transformação matrix precisa de 16 valores')
            mat = values.reshape((4, 4), order='F')  # COLLADA: column-major
        elif kind in ('translate', 'scale'):
            if len(values) != 3:
                raise DAEImportError(f'Transformação {kind} precisa de 3 valores')
            if kind == 'translate':
                mat[:3, 3] = values
            else:
                mat[:3, :3] = np.diag(values)
        else:
            if len(values) != 4:
                raise DAEImportError('Transformação rotate precisa de eixo XYZ e ângulo')
            axis = values[:3]
            length = np.linalg.norm(axis)
            if length <= 0:
                raise DAEImportError('Rotação COLLADA com eixo nulo')
            x, y, z = axis / length
            angle = np.deg2rad(values[3])
            c, s = np.cos(angle), np.sin(angle)
            mat[:3, :3] = np.array([
                [c + x*x*(1-c), x*y*(1-c)-z*s, x*z*(1-c)+y*s],
                [y*x*(1-c)+z*s, c+y*y*(1-c), y*z*(1-c)-x*s],
                [z*x*(1-c)-y*s, z*y*(1-c)+x*s, c+z*z*(1-c)],
            ])
        if not np.all(np.isfinite(mat)):
            raise DAEImportError('Transformação COLLADA contém valores não finitos')
        transform = transform @ mat
    return transform


def _instances(root, tag, geometries):
    scenes = {s.get('id'): s for s in root.findall('.//' + tag('library_visual_scenes') + '/' + tag('visual_scene'))}
    scene_ref = root.find(tag('scene') + '/' + tag('instance_visual_scene'))
    if scene_ref is None:
        # DAE sem cena: importar definições geométricas diretamente, uma vez cada.
        return [(gid, np.eye(4)) for gid in geometries]
    scene_id = scene_ref.get('url', '').lstrip('#')
    scene = scenes.get(scene_id)
    if scene is None:
        raise DAEImportError(f'Visual scene não encontrada: {scene_id}')
    library_nodes = {n.get('id'): n for n in root.findall('.//' + tag('library_nodes') + '/' + tag('node'))}
    instances = []

    def visit(node, parent, active):
        node_id = node.get('id')
        if node_id and node_id in active:
            raise DAEImportError(f'Ciclo detectado em instâncias COLLADA: {node_id}')
        chain = active | ({node_id} if node_id else set())
        current = parent @ _local_transform(node, tag)
        for inst in node.findall(tag('instance_geometry')):
            gid = inst.get('url', '').lstrip('#')
            if gid not in geometries:
                raise DAEImportError(f'Geometria referenciada não encontrada: {gid}')
            instances.append((gid, current))
        for child in node.findall(tag('node')):
            visit(child, current, chain)
        for ref in node.findall(tag('instance_node')):
            nid = ref.get('url', '').lstrip('#')
            if nid not in library_nodes:
                raise DAEImportError(f'Nó referenciado não encontrado: {nid}')
            visit(library_nodes[nid], current, chain)

    for node in scene.findall(tag('node')):
        visit(node, np.eye(4), set())
    return instances


def _positions(mesh, tag):
    sources = {s.get('id'): s for s in mesh.findall(tag('source'))}
    vertices = {}
    for v in mesh.findall(tag('vertices')):
        pos = next((i for i in v.findall(tag('input')) if i.get('semantic') == 'POSITION'), None)
        if pos is not None:
            vertices[v.get('id')] = pos.get('source', '').lstrip('#')
    cache = {}

    def read(source_id):
        if source_id in cache:
            return cache[source_id]
        src = sources.get(source_id)
        if src is None:
            raise DAEImportError(f'Fonte de posições não encontrada: {source_id}')
        accessor = src.find(tag('technique_common') + '/' + tag('accessor'))
        if accessor is None:
            raise DAEImportError(f'Fonte {source_id} sem accessor')
        array_id = accessor.get('source', '').lstrip('#')
        floats = next((a for a in src.findall(tag('float_array')) if a.get('id') == array_id), None)
        if floats is None:
            raise DAEImportError(f'Array de posições não encontrado: {array_id}')
        data = np.fromstring(floats.text or '', dtype=float, sep=' ')
        if int(floats.get('count', '-1')) != len(data):
            raise DAEImportError(f'Tamanho incorreto do array de posições: {source_id}')
        stride = int(accessor.get('stride', '1'))
        offset = int(accessor.get('offset', '0'))
        count = int(accessor.get('count', '0'))
        params = accessor.findall(tag('param'))
        named = {p.get('name'): idx for idx, p in enumerate(params)}
        cols = [named['X'], named['Y'], named['Z']] if all(c in named for c in ('X', 'Y', 'Z')) else [0, 1, 2]
        if stride <= max(cols) or count < 0 or offset < 0 or (count and offset + (count-1)*stride + max(cols) >= len(data)):
            raise DAEImportError(f'Accessor de posições inválido: {source_id}')
        result = data[offset + np.arange(count)[:, None]*stride + np.array(cols)]
        if not np.all(np.isfinite(result)):
            raise DAEImportError('Coordenadas COLLADA não finitas')
        cache[source_id] = result
        return result

    # Não descartar silenciosamente faces que não podem ser importadas.
    unsupported = {'polylist', 'polygons', 'trifans', 'tristrips'}
    if any(child.tag.rsplit('}', 1)[-1] in unsupported for child in mesh):
        raise DAEImportError('DAE contém polígonos não triangulados; exporte como triangles')
    primitives = []
    for primitive in mesh:
        if primitive.tag != tag('triangles'):
            continue
        inputs = primitive.findall(tag('input'))
        channels = [(i.get('semantic'), i.get('source', '').lstrip('#'), int(i.get('offset', '0'))) for i in inputs]
        positions = next(((vertices[source], offset) for semantic, source, offset in channels if semantic == 'VERTEX' and source in vertices), None)
        if positions is None:
            positions = next(((source, offset) for semantic, source, offset in channels if semantic == 'POSITION'), None)
        if positions is None:
            raise DAEImportError('Triângulos sem entrada de vértices POSITION')
        width = max((offset for _, _, offset in channels), default=-1) + 1
        if width < 1:
            raise DAEImportError('Triângulos sem índices')
        pieces = primitive.findall(tag('p'))
        if len(pieces) != 1:
            raise DAEImportError('Triângulos precisam de um bloco de índices p')
        try:
            indices = np.fromstring(pieces[0].text or '', dtype=np.int64, sep=' ')
        except ValueError as exc:
            raise DAEImportError('Índices de triângulos inválidos') from exc
        count = int(primitive.get('count', '-1'))
        if count < 0 or len(indices) != count * 3 * width:
            raise DAEImportError('Contagem de índices incompatível com triangles.count')
        positions_array = read(positions[0])
        selected = indices.reshape(-1, 3, width)[:, :, positions[1]]
        if len(selected) and (np.min(selected) < 0 or np.max(selected) >= len(positions_array)):
            raise DAEImportError('Índices de vértices fora do intervalo declarado')
        primitives.append((positions_array, selected))
    return primitives


def inspect_dae(path: str | Path) -> dict:
    path, root, tag = _read(path)
    factor, name, up = _asset(root, tag)
    geos = root.findall('.//' + tag('library_geometries') + '/' + tag('geometry'))
    return {
        'file': str(path), 'file_size_bytes': path.stat().st_size,
        'format': 'COLLADA/DAE', 'declared_units': name,
        'unit_scale_to_m': factor, 'up_axis': up,
        'geometries': len(geos),
        'triangles_declared': sum(int(t.get('count', '0')) for g in geos for t in g.findall('.//' + tag('triangles'))),
    }


def import_dae(path: str | Path, *, units: str = 'auto', layer: str | None = None,
               vertex_tolerance_m: float = 1e-4, crs: str | None = None) -> TerrainMesh:
    """Importa triângulos COLLADA, aplicando cena, eixos e escala para metros.

    units='auto' respeita <asset><unit meter="...">; unidade explícita
    substitui a escala informada no documento, tal como no importador DXF.
    """
    if layer is not None:
        raise DAEImportError('Seleção de camada é exclusiva de arquivos DXF')
    if not math.isfinite(vertex_tolerance_m) or vertex_tolerance_m <= 0:
        raise DAEImportError('Tolerância de vértice deve ser positiva e finita')
    path, root, tag = _read(path)
    declared_factor, declared_name, up = _asset(root, tag)
    if units == 'auto':
        factor = declared_factor
        chosen_units = declared_name
    elif units in UNIT_TO_METERS:
        factor = UNIT_TO_METERS[units]
        chosen_units = units
    else:
        raise DAEImportError(f'Unidade desconhecida: {units}')
    if not math.isfinite(factor) or factor <= 0:
        raise DAEImportError('Fator de escala inválido')
    geometries = {g.get('id'): g.find(tag('mesh')) for g in root.findall('.//' + tag('library_geometries') + '/' + tag('geometry'))
                 if g.get('id') and g.find(tag('mesh')) is not None}
    instances = _instances(root, tag, geometries)
    axis = _axis_up_to_z(up)
    vertex_map = {}
    vertex_list = []
    faces = []
    handles = []
    seen_faces = set()
    stats = Counter()

    def index(point):
        if not np.all(np.isfinite(point)):
            raise DAEImportError('Coordenadas transformadas não finitas')
        grid = np.rint(point / vertex_tolerance_m)
        if np.any(np.abs(grid) > np.iinfo(np.int64).max / 2):
            raise DAEImportError('Coordenadas incompatíveis com tolerância de vértice')
        key = tuple(grid.astype(np.int64))
        if key not in vertex_map:
            vertex_map[key] = len(vertex_list)
            vertex_list.append(point.copy())
        return vertex_map[key]

    for gid, world in instances:
        mesh = geometries[gid]
        for coords, triangles in _positions(mesh, tag):
            # Matrizes COLLADA são locais; aplicar a composição da cena antes da unidade.
            transformed = ((coords @ world[:3, :3].T) + world[:3, 3]) * factor
            transformed = transformed @ axis.T
            ids = np.array([index(p) for p in transformed], dtype=np.int64)
            for triangle in triangles:
                stats['source_triangles'] += 1
                a, b, c = (int(ids[i]) for i in triangle)
                if len({a, b, c}) < 3:
                    stats['degenerate_triangles'] += 1
                    continue
                pa, pb, pc = (vertex_list[i] for i in (a, b, c))
                projected = (pb[0]-pa[0])*(pc[1]-pa[1])-(pb[1]-pa[1])*(pc[0]-pa[0])
                if abs(float(projected)) <= 1e-10:
                    stats['degenerate_triangles'] += 1
                    continue
                if projected < 0:
                    b, c = c, b
                    stats['flipped_triangles'] += 1
                key = tuple(sorted((a, b, c)))
                if key in seen_faces:
                    stats['duplicate_triangles'] += 1
                    continue
                seen_faces.add(key)
                faces.append((a, b, c))
                handles.append(f'{gid}:{stats["source_triangles"]}')
    if not faces:
        raise DAEImportError('Nenhum triângulo TIN válido encontrado no DAE; somente malhas triangles são suportadas')
    raw_faces = np.asarray(faces, dtype=np.int32)
    used, inverse = np.unique(raw_faces, return_inverse=True)
    vertices = np.asarray(vertex_list, dtype=np.float64)[used]
    final_faces = inverse.reshape(-1, 3).astype(np.int32)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    warning = []
    if units != 'auto' and not math.isclose(factor, declared_factor, rel_tol=1e-10):
        warning.append('Unidade selecionada difere da escala declarada no COLLADA')
    if stats['degenerate_triangles']:
        warning.append(f'{stats["degenerate_triangles"]} triângulos degenerados descartados')
    if stats['duplicate_triangles']:
        warning.append(f'{stats["duplicate_triangles"]} triângulos duplicados descartados')
    metadata = {
        'source_name': path.name, 'source_sha256': digest,
        'format': 'COLLADA/DAE', 'dxf_insunits': None,
        'dxf_declared_units': None,
        'dae_declared_units': declared_name,
        'dae_meter_per_unit': declared_factor,
        'dae_up_axis': up,
        'dae_geometry_instances': len(instances),
        'interpreted_source_units': chosen_units,
        'unit_scale_to_m': factor, 'units_internal': 'm',
        'horizontal_crs': crs or None,
        'vertical_datum': 'not_specified',
        'vertex_tolerance_m': vertex_tolerance_m,
        'import_stats': dict(stats),
        'warning': '; '.join(warning) or None,
    }
    result = TerrainMesh(vertices, final_faces, metadata=metadata, source_handles=handles)
    result.compute_attributes()
    return result
