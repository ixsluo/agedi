from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from lightning import LightningModule

from agedi.models import ScoreModel
from agedi.data import AtomsGraph
from agedi.flow.paths.base import Path


class Flow(LightningModule):
    def __init__(
        self,
        vector_field_model: nn.Module,
        paths: list[Path],
        regressor_model = None,
        optim_config: dict = {"lr": 1e-4},
        scheduler_config: dict = {"factor": 0.5, "patience": 10},
        eps: float = 1e-5,
    ):
        super().__init__()

        self.vector_field_model = vector_field_model
        self.regressor_model = regressor_model
        self.paths = paths
        self.path_keys = [path.key for path in paths]
        self.flow_keys = [head.key for head in vector_field_model.heads]

        self.optim_config = optim_config
        self.scheduler_config = scheduler_config
        self.eps = eps

        self._regressor_training = False

    def forward(self, batch: AtomsGraph) -> AtomsGraph:
        return self.vector_field_model(batch)

    def forward_step(self, batch):
        for path in self.paths:
            batch = path.interpolate(batch)
        batch.update_graph()
        return batch

    def loss(self, batch: AtomsGraph, batch_idx: torch.Tensor) -> dict:
        """Computes the loss.

        Parameters
        ----------
        batch: AtomsGraph
            A batch of AtomsGraph data.
        batch_idx: torch.Tensor
            The index of the batch.

        Returns
        -------
        losses: dict
            A dictionary of losses.

        """
        if self.regressor_training:
            return self.regressor_loss(batch, batch_idx)
        else:
            return self.flow_loss(batch, batch_idx)

    def flow_loss(self, batch: AtomsGraph, batch_idx) -> dict:
        interpolated_batch = batch.clone()
        self.sample_time_graph(interpolated_batch)
        interpolated_batch = self.forward_step(interpolated_batch)
        interpolated_batch = self.vector_field_model(interpolated_batch)

        losses = {f"{path.key}_loss": 0.0 for path in self.paths}
        losses["loss"] = 0.0
        for path in self.paths:
            l = path.loss_scaling * path.loss(interpolated_batch)
            losses["loss"] += l  # type: ignore
            losses[f"{path.key}_loss"] = l  # type: ignore

        losses = {}
        return losses

    def regressor_loss(self, batch: AtomsGraph, batch_idx: torch.Tensor) -> dict:
        """Computes the loss.

        Parameters
        ----------
        batch: AtomsGraph
            A batch of AtomsGraph data.
        batch_idx: torch.Tensor
            The index of the batch.

        Returns
        -------
        losses: dict
            A dictionary of losses.

        """
        if self.regressor_model is None:
            raise ValueError("Regressor model is not defined.")

        loss = self.regressor_model.loss(batch)
        
        losses = {
            "regressor_loss": loss,
            "loss": loss
        }
        return losses

    @property
    def regressor_training(self) -> bool:
        """Whether the regressor model is in training mode."""
        if self.regressor_model is None:
            return False
        return self._regressor_training

    @regressor_training.setter
    def regressor_training(self, value: bool) -> None:
        """Sets the regressor model in training mode.

        Parameters
        ----------
        value: bool
            Whether to set the regressor model in training mode.

        Returns
        -------
        None

        """
        if self.regressor_model is None:
            self._regressor_training = False
            return

        self._regressor_training = value

    def sample_time_graph(self, batch: AtomsGraph):
        """Samples the time.

        Parameters
        ----------
        batch: AtomsGraph
            A batch of AtomsGraph data.

        Returns
        -------
        time: torch.Tensor
            time for the graph

        """
        batch_size = batch.batch_size
        time_graph = torch.rand(batch_size, device=self.device) * (1.0 - self.eps) + self.eps
        batch.time_graph = time_graph

    def training_step(self, batch: AtomsGraph, batch_idx: torch.Tensor) -> torch.Tensor:
        """Performs a training step.

        Parameters
        ----------
        batch: AtomsGraph
            A batch of AtomsGraph data.
        batch_idx: torch.Tensor
            The index of the batch.

        Returns
        -------
        loss: torch.Tensor
            The loss of the training step.

        """
        losses = self.loss(batch, batch_idx)
        self.log_dict({"train_" + k: v for k, v in losses.items()})
        return losses["loss"]

    def validation_step(
        self, batch: AtomsGraph, batch_idx: torch.Tensor
    ) -> torch.Tensor:
        """Performs a validation step.

        Parameters
        ----------
        batch: AtomsGraph
            A batch of AtomsGraph data.
        batch_idx: torch.Tensor
            The index of the batch.

        Returns
        -------
        loss: torch.Tensor
            The loss of the validation step.

        """
        # if self.potential_model is not None:
        #     torch.set_grad_enabled(True)

        losses = self.loss(batch, batch_idx)
        self.log_dict({"val_" + k: v for k, v in losses.items()})
        return losses["loss"]

    def configure_optimizers(self) -> dict:  # type: ignore
        """Configures the optimizers.

        Configures the optimizer and learning rate scheduler.

        Returns
        -------
        optimizers: Dict
            A dictionary of optimizers and learning rate schedulers.

        """
        Opt = optim.AdamW  # type: ignore
        if self.regressor_training:
            optimizer = Opt(self.regressor_model.parameters(), **self.optim_config)
        else:
            optimizer = Opt(self.score_model.parameters(), **self.optim_config)
            
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, **self.scheduler_config
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
            "monitor": "val_loss",
        }
