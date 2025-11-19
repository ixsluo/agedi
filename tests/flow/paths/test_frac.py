import pytest
import torch

from agedi.flow.paths.frac import FracPath


def test_init_frac() -> None:
    path = FracPath()
    assert path is not None


def test_interpolate_no_time(batch):
    path = FracPath()
    with pytest.raises(AssertionError):
        path.interpolate(batch)


def test_interpolate(batch):
    path = FracPath()
    batch.time_graph = torch.rand(batch.num_graphs)
    assert batch.time.dim() == 2
    assert batch.time_graph.dim() == 2

    assert "frac" not in batch._store
    interpolated_batch = path.interpolate(batch)
    assert "frac" in batch._store
    assert torch.allclose(
        (interpolated_batch.frac_t1 - interpolated_batch.frac_t0 - 0.5) % 1 - 0.5,
        interpolated_batch.frac_target,
    )
    assert torch.allclose(
        interpolated_batch.frac_t0 + batch.time * interpolated_batch.frac_target,
        interpolated_batch.frac,
    )

def test_loss(batch):
    path = FracPath()
    batch.time_graph = torch.rand(batch.num_graphs)
    interpolated_batch = path.interpolate(batch)
    interpolated_batch.frac_flow = torch.randn_like(interpolated_batch.frac)
    loss = path.loss(interpolated_batch)
    assert loss > 0

def test_flow_no_flow_field(batch):
    path = FracPath()
    with pytest.raises(KeyError):
        path.flow(batch, 0.01)

def test_flow(batch):
    frac = batch.frac.clone()
    batch.frac_flow = torch.randn_like(batch.frac)
    path = FracPath()
    path.flow(batch, 0.01)
    assert not torch.allclose(frac, batch.frac)
