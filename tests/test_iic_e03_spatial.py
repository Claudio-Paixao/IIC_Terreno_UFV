"""E03: testes sintéticos de identificacao de adjacencia e segregacao espacial."""
import numpy as np
import pytest

from solar_iic.e03_spatial import SpatialIndex


def sample():
    status = np.array([[-2, -1, -2, -2],
                       [ 1,  1,  0, -2],
                       [-2,  1,  1, -2]], dtype=np.int8)
    valid = np.array([[False, True, False, False],
                      [True, True, True, False],
                      [False, True, True, False]])
    comp = np.where(valid, 0, -1).astype(np.int32)
    comp[1, 2] = 1
    slope = np.arange(12., dtype=float).reshape(3, 4)
    return SpatialIndex("Serro", "cenario-a", status, comp, valid,
                        {"s1_slope_pct": slope})


def test_center_id_and_outside_grid():
    grid = sample()
    assert grid.cell_id(1, 1) == 5
    assert grid.row_col(5) == (1, 1)
    neighbors = grid.neighbors(0, connectivity=4)
    assert len(neighbors) == 4
    assert sum(not n.in_grid for n in neighbors) == 2
    assert any(n.in_grid and n.status_code == -1 for n in neighbors)
    assert grid.neighbors(0, connectivity=8)[0].cell_id is None


def test_four_neighbors_and_component_separation():
    grid = sample()
    records = grid.neighbors(5, connectivity=4,
                             attribute_names=("s1_slope_pct",))
    assert {(n.row, n.col) for n in records} == {(0, 1), (1, 2), (2, 1), (1, 0)}
    assert len(records) == 4
    non_evaluable = next(n for n in records if (n.row, n.col) == (0, 1))
    assert non_evaluable.status_code == -1
    assert non_evaluable.same_component and non_evaluable.supported_edge
    different = next(n for n in records if (n.row, n.col) == (1, 2))
    assert different.status_code == 0
    assert not different.same_component and not different.supported_edge
    assert different.attributes == {"s1_slope_pct": 6.0}


def test_diagonal_is_not_edge_contact():
    grid = sample()
    diags = [n for n in grid.neighbors(5, connectivity=8)
             if (n.row, n.col) == (2, 2)]
    assert len(diags) == 1
    assert diags[0].same_component
    assert not diags[0].shares_edge
    assert not diags[0].supported_edge


def test_outside_domain_distinct_from_missing_grid():
    grid = sample()
    records = grid.neighbors(10, connectivity=8)
    outside = next(n for n in records if (n.row, n.col) == (2, 3))
    assert outside.in_grid and not outside.in_domain and outside.status_code == -2
    missing = next(n for n in records if (n.row, n.col) == (3, 2))
    assert not missing.in_grid and missing.cell_id is None


def test_validation_rejects_missing_component_and_label_as_predictor():
    grid = sample()
    with pytest.raises(ValueError, match="componente"):
        SpatialIndex("D", "S", grid.status_code,
                     np.full(grid.shape, -1, dtype=np.int32), grid.feature_valid)
    with pytest.raises(ValueError, match="atributo nao permitido"):
        SpatialIndex("D", "S", grid.status_code, grid.component_id,
                     grid.feature_valid, {"label_binary": grid.status_code})
    with pytest.raises(ValueError, match="status_code invalido"):
        SpatialIndex("D", "S", np.full(grid.shape, 3, dtype=np.int32),
                     grid.component_id, grid.feature_valid)


def test_attribute_nan_and_invalid_requests():
    grid = sample()
    grid.attributes["s1_slope_pct"][1, 2] = float("nan")
    neighbor = next(n for n in grid.neighbors(5, attribute_names=("s1_slope_pct",))
                    if (n.row, n.col) == (1, 2))
    assert neighbor.attributes["s1_slope_pct"] is None
    with pytest.raises(KeyError):
        grid.neighbors(5, attribute_names=("s4_fictitious",))
    with pytest.raises(ValueError):
        grid.neighbors(5, connectivity=6)
    with pytest.raises(IndexError):
        grid.row_col(12)
    with pytest.raises(IndexError):
        grid.cell_id(3, 1)
