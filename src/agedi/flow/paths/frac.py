import torch
import torch.nn as nn
import torch.nn.functional as F

from agedi.data import AtomsGraph
from agedi.flow.paths.base import Path
from agedi.flow.interpolators.base import WrapLinearInterpolator
from agedi.diffusion.distributions import Uniform


class FracPath(Path):
    _key = "frac"

    def __init__(
        self,
        prior=Uniform(),
        interpolator=WrapLinearInterpolator(),
        loss_scaling: float = 1.0,
        **kwargs,
    ):
        super().__init__(
            prior=prior,
            interpolator=interpolator,
            loss_scaling=loss_scaling,
            **kwargs
        )

    def _interpolate(self, batch: AtomsGraph) -> AtomsGraph:
        assert batch.time is not None
        t = batch.time

        x_1 = getattr(batch, self.key)
        x_0 = self.prior.get_callable(batch)()

        interpolation = self.interpolator.interpolate(x_0, x_1, t)
        batch[self.key] = interpolation["x_t"]
        batch[self.key + "_target"] = interpolation["target"]
        batch[self.key + "_t0"] = interpolation["x_0"]
        batch[self.key + "_t1"] = interpolation["x_1"]

        return batch

    def _loss(self, batch: AtomsGraph):
        output_flow = batch[self.key + "_flow"]
        target_flow = batch[self.key + "_target"]
        loss = F.mse_loss(output_flow, target_flow)
        return loss

    def _flow(self, batch: AtomsGraph, delta_t, last=False) -> AtomsGraph:
        frac_flow = batch[self.key + "_flow"]
        new_frac = batch[self.key] + frac_flow * delta_t
        new_frac = new_frac % 1
        batch[self.key] = new_frac
        return batch
