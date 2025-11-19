from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from agedi.data import AtomsGraph
from agedi.diffusion.distributions import Distribution
from agedi.flow.interpolators.base import Interpolator


class Path(ABC, nn.Module):
    """Probability Path Base class

    Impments a probability path that can sample and interpolate a atomistic structure attribute.

    Parameters
    ----------
    prior: Distribution
        The prior to be used for the random sampling.
    key: str
        The key of the attribute to be noised and denoised.

    Returns
    -------
    Noiser

    """
    _key: str

    def __init__(
        self,
        prior: Distribution,
        interpolator: Interpolator,
        loss_scaling: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.prior = prior
        self.prior.key = self.key
        self.interpolator = interpolator
        self.loss_scaling = loss_scaling

    @property
    def key(self) -> str:
        """The key of the attribute to be noised and denoised."""
        return self._key

    @abstractmethod
    def _interpolate(self, batch: AtomsGraph) -> AtomsGraph: ...

    @abstractmethod
    def _loss(self, batch: AtomsGraph) -> torch.Tensor: ...

    @abstractmethod
    def _flow(self, batch: AtomsGraph, delta_t: float, last: bool) -> AtomsGraph: ...

    def interpolate(self, batch: AtomsGraph) -> AtomsGraph:
        """Sample start point and interpolate"""
        return self._interpolate(batch)

    def loss(self, batch: AtomsGraph) -> torch.Tensor:
        """Calculate flow matching loss"""
        return self._loss(batch)

    def flow(self, batch: AtomsGraph, delta_t: float, last: bool = False) -> AtomsGraph:
        """Update next time step"""
        return self._flow(batch, delta_t, last)

    def initialize_graph(self, batch: AtomsGraph) -> None:
        """Initializes the graph with the prior distribution.

        Can be overwritten by subclasses for specific initializations.

        Parameters
        ----------
        batch: AtomsGraph
            The atomistic structure (or batch hereof) to be noised and denoised.

        """
        setattr(
            batch,
            self.key,
            self.prior.get_callable(batch)(),
        )

