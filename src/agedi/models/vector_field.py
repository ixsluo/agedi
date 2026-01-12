import torch
from lightning import LightningModule

from typing import Literal

from torch_geometric.data import Batch
from agedi.models.conditionings import Conditioning, TimeConditioning
from agedi.models.translator import Translator
from agedi.data import Representation
from agedi.models.head import Head


class VectorField(LightningModule):
    r"""Vector field model

    Combination of a translator, a representation, a list of conditionings
    and a list of heads.

    The framework of this model is

        1. data -> Translator -> input
                     ================MODEL==============
                     |                                 |
                     |  /--------------\    /- head1   |   -> s1
        2. input ->  | | representation |----- head2   |   -> s2
                     |  \--------------/    \-  ...    |   -> ...
                     |                                 |
                     ===================================

    Parameters
    ----------
    translator: Translator
        The translator that will be used to translate the input batch.
    representation: Representation
        A model that will be used to represent the translated batch, to form a
        shared atomic representations.
    conditionings: list[Conditionings]
        The list of conditionings that will be applied to the representation.
    heads: list[Head]
        The list of heads that will be used to compute output flow vector field.
    w: float
        Classifier-free guidance weights.
    cond_timing: Literal["node", "ref"]
        Timing to couple the conditions. "node" for coupling on the node, "rep" for
        coupling on the shared representations.
    """
    def __init__(
        self,
        translator: Translator,
        representation: Representation,
        conditionings: list[Conditioning] = [
            TimeConditioning(),
        ],
        heads: list[Head] = [],
        w: float = -1.0,
        cond_timing: Literal["node", "rep"] = "node",
        **kwargs
    ):
        """Constructor for the VectorField class."""
        super().__init__(**kwargs)
        self.translator = translator
        self.representation = representation
        self.conditionings = torch.nn.ModuleList(conditionings)
        self.heads = torch.nn.ModuleList(heads)

        # self.register_buffer("w", torch.tensor(w))
        self.w = torch.tensor(w)
        self.guidance = True if w > -1.0 else False

        self.cond_timing = cond_timing

        self.training_mode()

    def forward(self, batch: Batch) -> Batch:
        translated_batch = self.translator(batch)
        rep = self.representation(translated_batch)
        batch = self.translator.add_representation(batch, rep)

        if self.sample:
            ...
        else:
            for conditioning in self.conditionings:
                batch = conditioning(batch, empty=False)
            translated_batch = self.translator(batch)

        batch = self.translator.add_flow(batch, )

        return batch

    def sample_mode(self):
        self.sample = True
        for conditioning in self.conditionings:
            conditioning.sample_mode()

    def training_mode(self):
        self.sample = False
        for conditioning in self.conditionings:
            conditioning.training_mode()