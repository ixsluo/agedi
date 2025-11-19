from abc import ABC, abstractmethod
from typing import TypedDict

import torch
import torch.nn as nn

from agedi.data import AtomsGraph


class Interpolation(TypedDict):
    x_0: torch.Tensor
    x_1: torch.Tensor
    x_t: torch.Tensor
    target: torch.Tensor


class Interpolator(ABC, nn.Module):
    """Interpolator Base class

    Sample a random component and interpolate it.
    """
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    @abstractmethod
    def interpolate(self, x_0, x_1, t) -> Interpolation: ...


class LinearInterpolator(Interpolator):
    def interpolate(self, x_0, x_1, t) -> Interpolation:
        target = x_1 - x_0
        x_t = x_0 + t * target
        return {
            "x_0": x_0,
            "x_1": x_1,
            "x_t": x_t,
            "target": target,
        }


class WrapLinearInterpolator(Interpolator):
    def interpolate(self, x_0, x_1, t) -> Interpolation:
        target = (x_1 - x_0 - 0.5) % 1 - 0.5
        x_t = x_0 + t * target
        return {
            "x_0": x_0,
            "x_1": x_1,
            "x_t": x_t,
            "target": target,
        }
