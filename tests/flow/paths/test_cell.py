import pytest
import torch

from agedi.flow.paths.cell import CellPolarPath


def test_init_cell() -> None:
    path = CellPolarPath()
    assert path is not None


def test_interpolate_no_time(batch):
    path = CellPolarPath()
    with pytest.raises(AssertionError):
        path.interpolate(batch)


def test_interpolate(batch):
    path = CellPolarPath()
    batch.time_graph = torch.rand(batch.num_graphs)
    assert batch.time.dim() == 2
    assert batch.time_graph.dim() == 2

    interpolated_batch = path.interpolate(batch)
    assert interpolated_batch.cell_polar.dim() == 2
    assert torch.allclose(
        interpolated_batch.cell_polar_t1 - interpolated_batch.cell_polar_t0,
        interpolated_batch.cell_polar_target,
    )
    assert torch.allclose(
        interpolated_batch.cell_polar_t0 + batch.time_graph * interpolated_batch.cell_polar_target,
        interpolated_batch.cell_polar,
    )

def test_loss(batch):
    path = CellPolarPath()
    batch.time_graph = torch.rand(batch.num_graphs)
    interpolated_batch = path.interpolate(batch)
    interpolated_batch.cell_polar_flow = torch.randn_like(interpolated_batch.cell_polar)
    loss = path.loss(interpolated_batch)
    assert loss > 0

def test_flow_no_flow_field(batch):
    path = CellPolarPath()
    with pytest.raises(KeyError):
        path.flow(batch, 0.01)

def test_flow(batch):
    cell_polar = batch.cell_polar.clone()
    batch.cell_polar_flow = torch.randn_like(batch.cell_polar)
    path = CellPolarPath()
    path.flow(batch, 0.01)
    assert not torch.allclose(cell_polar, batch.cell_polar)
