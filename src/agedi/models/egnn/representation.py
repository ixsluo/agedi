import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter


from agedi.models.activations import Act
from agedi.models.basis import SinusoidalTimeEmbeddings, SinusoidsEmbedding


class EGNNLayer(nn.Module):
    def __init__(
        self,
        edge_dim,
        node_dim=128,
        activation: str | nn.Module = 'silu',
        layer_norm: bool = True,
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.hidden_dim = node_dim
        self.activation = Act(activation) if isinstance(activation, str) else activation

    def forward(self, node_features, edge_features, edge_index, edge2graph):
        node_features_in = node_features
        node_features = self.layer_norm(node_features)
        message = self.message_model(node_features, edge_features, edge_index)
        message = scatter(message, edge_index[0], dim=0, reduce="mean", dim_size=node_features.shape[0])
        node_features_out = node_features_in + self.agg_model(node_features, message)
        return node_features_out

    def message_model(self, node_features, edge_features, edge_index):
        hi, hj = node_features[edge_index[0]], node_features[edge_index[1]]
        mij = self.message_mlp(torch.cat([hi, hj, edge_features], dim=1))
        return mij

    def aggregation_model(self, node_features, message):
        agg = torch.cat([node_features, message], dim=1)
        agg = self.aggregation_mlp(agg)
        return agg


class EGNN(nn.Module):
    def __init__(
        self,
        atom_embedding: nn.Module,
        # time_embedding: nn.Module,
        node_dim: int,
        edge_dim: int,
        time_dim: int,
        frac_emb_freq: int,
        num_layers: int,
        activation,
        final_layer_norm: bool,
    ):
        super().__init__()

        self.atom_embedding = atom_embedding
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.num_layers = num_layers
        # self.edge_style = edge_style
        self.activation = Act(activation) if isinstance(activation, str) else activation

        self.time_dim = time_dim
        if self.time_dim > 0:
            self.time_embedding = SinusoidalTimeEmbeddings(dim=time_dim)
            self.node_align = nn.Linear(type_dim + time_dim, node_dim)
        else:
            self.time_embedding = None
            self.node_align = None
        self.frac_embedding = SinusoidsEmbedding(frac_emb_freq)

        self.gnn_layers = nn.ModuleList(
            [
                EGNNLayer(edge_dim=self.edge_dim, node_dim=self.node_dim, activation=self.activation)
                for _ in range(self.num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(node_dim) if final_layer_norm else nn.Identity()

    # def gen_edges(self, num_atoms, frac_coords, node2graph):
    #     if self.edge_style == 'fc':
    #         lis = [torch.ones(n, n, device=num_atoms.device) for n in num_atoms]
    #         fc_graph = torch.block_diag(*lis)
    #         fc_edges, _ = dense_to_sparse(fc_graph)
    #         return fc_edges, (frac_coords[fc_edges[1]] - frac_coords[fc_edges[0]]) % 1.0
    #     else:
    #         raise NotImplementedError(f"edge_style: {self.edge_style} not supported")

    def build_edge_features(self, frac_coords, lattice, edge_index, edge2graph):
        ei, ej = edge_index[0], edge_index[1]
        frac_diff_emb = self.frac_embedding((frac_coords[ej] - frac_coords[ei]) % 1)
        edge_features = torch.cat([frac_diff_emb, lattice[edge2graph]], dim=1)
        return edge_features

    def build_node_features(self, t, atom_types, num_atoms):
        node_features = self.atom_embedding(atom_types)
        if self.time_dim > 0:
            time_emb = self.time_embedding(t).repeat_interleave(num_atoms, dim=0)
            node_features = torch.cat([node_features, time_emb], dim=1)
            node_features = self.node_align(node_features)
        else:
            pass
        return node_features

    # def forward(self, t, num_atoms, atom_types, frac_coords, lattice, node2graph):
    def forward(self, inputs: dict[str, torch.Tensor]):
        num_atoms = inputs["n_atoms"]
        frac_coords = inputs["frac"]
        atom_types = inputs["Z"]
        lattice = inputs["cell_polar"]
        node2graph = inputs["idx_m"]  # batch.batch
        t = inputs["time_graph"]

        # edge_index, frac_diff = self.gen_edges(num_atoms, frac_coords, node2graph)
        edge_index = inputs["edge_index"]

        edge2graph = node2graph[edge_index[0]]
        node_features = self.build_node_features(t, atom_types, num_atoms)
        edge_features = self.build_edge_features(frac_coords, lattice, edge_index, edge2graph)
        for layer in self.gnn_layers:
            node_features = layer(
                node_features=node_features,
                edge_features=edge_features,
                edge_index=edge_index,
                edge2graph=edge2graph,
            )
        node_features = self.final_layer_norm(node_features)
        return node_features

        graph_features = scatter(node_features, node2graph, dim=0, reduce='mean')

        type_pred = self.type_out(node_features)
        lattice_pred = self.lattice_out(graph_features)
        coord_pred = self.coord_out(node_features)

        return {
            "type_pred": type_pred,
            "lattice_pred": lattice_pred,
            "coord_pred": coord_pred,
        }
