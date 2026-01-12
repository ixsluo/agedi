import torch
import torch.nn as nn
import torch.nn.functional as F

from agedi.data import AtomsGraph
from agedi.flow.paths.base import Path
from agedi.flow.interpolators.base import LinearInterpolator
from agedi.diffusion.distributions import Normal
from agedi.models.egnn.type_module import TypeTableModule


class AtomTypeTablePath(Path):
    _key = "x"

    def __init__(
        self,
        prior=Normal(),
        interpolator=LinearInterpolator(),
        loss_scaling: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            prior=prior,
            interpolator=interpolator,
            loss_scaling=loss_scaling,
            **kwargs
        )
        self.model = TypeTableModule()

    def _interpolate(self, batch: AtomsGraph) -> AtomsGraph:
        assert batch.time_graph is not None
        t = batch.time_graph

        x_1 = getattr(batch, self.key)
        x_1 = self.model(x_1)
        x_0 = self.prior.get_callable(batch)(mu=mu, sigma=sigma)

        interpolation = self.interpolator.interpolate(x_0, x_1, t)
        batch[self.key] = interpolation["x_t"]  # cell_polar
        batch[self.key + "_target"] = interpolation["target"]  # cell_polar_target
        batch[self.key + "_t0"] = interpolation["x_0"]
        batch[self.key + "_t1"] = interpolation["x_1"]

        return batch