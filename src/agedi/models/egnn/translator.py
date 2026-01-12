import torch
import torch.nn as nn
import torch.nn.functional as F

from agedi.data import Representation, AtomsGraph
from agedi.models.translator import Translator


class EgnnTranslator(Translator):
    def _translate(self, batch: "AtomsGraph") -> dict[str, torch.Tensor]:
        out = {
            "n_atoms": batch.n_atoms[:, 0],
            "Z": batch.x,
            "R": batch.pos,
            "frac": batch.frac,
            "cell_polar": batch.cell_polar,
            "cell": batch.cell.reshape(-1, 3, 3),
            "pbc": batch.pbc,
            "offsets": batch.shift_vectors,
            "idx_m": batch.batch,
            "edge_index": batch.edge_index
            "idx_i": batch.edge_index[0],  # type: ignore
            "idx_j": batch.edge_index[1],  # type: ignore
        }

        if hasattr(batch, "energy"):
            out["energy"] = batch.energy.view(-1)
        if hasattr(batch, "forces"):
            out["forces"] = batch.forces
        if hasattr(batch, "pressure"):
            out["pressure"] = batch.pressure
        if hasattr(batch, "time_graph"):
            out["time_graph"] = batch.time_graph

        return out
