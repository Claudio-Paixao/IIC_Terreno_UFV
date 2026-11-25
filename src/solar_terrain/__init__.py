"""Módulo 01 — Topografia e TIN do repositório Mestrado."""
from .dxf_importer import DXFImportError, import_dxf, inspect_dxf
from .dae_importer import DAEImportError, import_dae, inspect_dae
from .mesh import TerrainMesh
from .clip import ClipBoundary, BoundaryError, inspect_boundary_dxf, import_boundary_dxf, clip_mesh
from .pipeline import process_mesh
from .dataset import DatasetError, export_dataset, read_manifest, load_dataset
from .mesh_quality import long_edge_summary, flag_long_edges, filter_long_edges, max_edge_xy_m

__all__ = ["DatasetError", "export_dataset", "read_manifest", "load_dataset", "ClipBoundary", "BoundaryError", "inspect_boundary_dxf", "import_boundary_dxf", "clip_mesh", "process_mesh", "DXFImportError", "import_dxf", "inspect_dxf", "DAEImportError", "import_dae", "inspect_dae", "TerrainMesh", "long_edge_summary", "flag_long_edges", "filter_long_edges", "max_edge_xy_m"]
