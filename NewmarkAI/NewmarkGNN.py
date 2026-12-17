"""MeshGraphNet-style surrogate for one Newmark step, or for a window of several steps, of the `scatter` FEM code.

The formulation (inputs, scales, outputs, losses, time stride and rollout) lives in utils.py; this module holds
the graph network.

Time stride: a wave crosses about k * Courant elements per prediction. The GNN sees n_blocks edges away on the
hexahedral graph, which is sqrt(n_dim) times fewer elements along a diagonal, so it needs
n_blocks >= sqrt(n_dim) k Courant_max (`required_blocks`): the time stride of a GNN is bounded by its number of
message-passing blocks. `NewmarkFNO` has no such bound.
"""

import math
from typing import Dict, List, Tuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.data import Data
from torch_geometric.utils import scatter

from utils import NewmarkSurrogate, Normalizer


# --------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------
def build_mlp(in_dim: int, hidden: int, out_dim: int, n_layers: int = 2, layer_norm: bool = True) -> nn.Sequential:
    """Build an MLP with SiLU activations, optionally followed by a layer norm.

    Args:
        in_dim: number of input features.
        hidden: number of features of every hidden layer.
        out_dim: number of output features.
        n_layers: number of hidden layers.
        layer_norm: normalise the output with a `nn.LayerNorm`.

    Returns:
        The MLP.
    """
    layers: List[nn.Module] = []
    d = in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    if layer_norm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)


class GraphNetBlock(nn.Module):
    """One message-passing step: edge update -> aggregation -> node update (residual)."""

    def __init__(self, hidden: int, n_layers: int = 2) -> None:
        """Create the block.

        Args:
            hidden: number of latent features of the nodes and edges.
            n_layers: number of hidden layers of the edge and node MLPs.
        """
        super().__init__()
        self.edge_mlp = build_mlp(3 * hidden, hidden, hidden, n_layers)
        self.node_mlp = build_mlp(2 * hidden, hidden, hidden, n_layers)

    def forward(self, x: Tensor, edge_index: Tensor, e: Tensor) -> Tuple[Tensor, Tensor]:
        """Update the edges from their two nodes, then the nodes from the sum of their incoming edges.

        Args:
            x: node latents, (n_nodes, hidden).
            edge_index: source and destination node of every edge, (2, n_edges).
            e: edge latents, (n_edges, hidden).

        Returns:
            Updated node and edge latents, with the inputs added back.
        """
        src, dst = edge_index[0], edge_index[1]
        e_new = self.edge_mlp(torch.cat([e, x[src], x[dst]], dim=-1))
        agg = scatter(e_new, dst, dim=0, dim_size=x.shape[0], reduce="sum")
        x_new = self.node_mlp(torch.cat([x, agg], dim=-1))
        return x + x_new, e + e_new


class EncodeProcessDecode(nn.Module):
    """Encoder MLPs, a stack of `GraphNetBlock`s and a decoder MLP, from node and edge features to nodal outputs."""

    def __init__(self,
                 node_in: int,
                 edge_in: int,
                 out_dim: int,
                 hidden: int = 128,
                 n_blocks: int = 15,
                 n_layers: int = 2,
                 checkpoint_blocks: bool = False) -> None:
        """Create the network.

        Args:
            node_in: number of node input features.
            edge_in: number of edge input features.
            out_dim: number of outputs per node.
            hidden: number of latent features of the nodes and edges.
            n_blocks: number of message-passing blocks.
            n_layers: number of hidden layers of every MLP.
            checkpoint_blocks: recompute the activations of the blocks in the backward pass instead of
                keeping them, which trades compute for device memory.
        """
        super().__init__()
        self.checkpoint_blocks = checkpoint_blocks
        self.node_encoder = build_mlp(node_in, hidden, hidden, n_layers)
        self.edge_encoder = build_mlp(edge_in, hidden, hidden, n_layers)
        self.blocks = nn.ModuleList(GraphNetBlock(hidden, n_layers) for _ in range(n_blocks))
        self.decoder = build_mlp(hidden, hidden, out_dim, n_layers, layer_norm=False)
        # zero-init the last layer -> the model starts as its baseline (Jacobi step, or
        # constant acceleration without the physics features)
        for parameter in self.decoder[-1].parameters():
            nn.init.zeros_(parameter)

    def forward(self, x: Tensor, edge_index: Tensor, e: Tensor) -> Tensor:
        """Map the node and edge features to the outputs of every node.

        Args:
            x: normalised node features, (n_nodes, node_in).
            edge_index: source and destination node of every edge, (2, n_edges).
            e: normalised edge features, (n_edges, edge_in).

        Returns:
            Outputs of every node, (n_nodes, out_dim).
        """
        x = self.node_encoder(x)
        e = self.edge_encoder(e)
        for block in self.blocks:
            if self.checkpoint_blocks and torch.is_grad_enabled():
                # only the block inputs are kept and the rest is recomputed in the backward pass,
                # the activations of the largest meshes do not fit in the device memory otherwise
                x, e = checkpoint(block, x, edge_index, e, use_reentrant=False)
            else:
                x, e = block(x, edge_index, e)
        return self.decoder(x)


def required_blocks(window_courant: float, n_dim: int = 3) -> int:
    """Compute the message-passing blocks a GNN needs to see as far as a wave travels in one prediction.

    Args:
        window_courant: largest distance a wave travels in one prediction, in elements: the time stride
            times the largest Courant number of the run.
        n_dim: number of dimensions; along a diagonal the graph distance on a hexahedral mesh is
            sqrt(n_dim) times the distance in elements.

    Returns:
        Number of blocks.
    """
    return math.ceil(math.sqrt(n_dim) * window_courant)


# --------------------------------------------------------------------------------------
# main model
# --------------------------------------------------------------------------------------
class NewmarkGNN(NewmarkSurrogate):
    """Surrogate for a single Newmark step, or a window of steps, on an unstructured FEM mesh.

    Expected `torch_geometric.data.Data` fields, float32 unless stated::

        x_node          (N, F_n)  static node features: one-hot node type of every dof (free, fixed,
                                  absorbing), log10 E relative to the run mean, nu, log10 rho relative
                                  to the run mean, Courant number of the window, cs / cp
        edge_index      (2, E)    int64, both directions present
        edge_static     (E, F_e)  relative position and length over the mean edge length, log10 E, nu,
                                  log10 rho (relative to the run mean), Courant number of the window
        u               (N, D)    displacement at time n [m]
        v               (N, D)    velocity at time n [m/s]
        a               (N, D)    acceleration at time n [m/s^2]
        f, f_next       (N, D)    external force at time n and at the end of the step or window [N]
        f_mean          (N, D)    window-mean external force [N] (time stride only)
        r_pred          (N, D)    predictor residual at the end [N] (physics features only)
        jacobi          (N, D)    -R_pred / diag(K_eff), the Jacobi step [m/s^2] (physics features only)
        jacobi_residual (N, D)    -(K_eff jacobi + R_pred) / diag(K_eff), the next Jacobi correction
                                  [m/s^2] (physics features only)
        dof_mask        (N, D)    1.0 on free dofs, 0.0 on prescribed dofs
        dt              (B,)      time step, or the window T = k dt with a time stride [s]
        time_stride     (B,)      int64, solver steps of the window, k (optional, 1 if missing)
        target_da       (N, D)    a_end - a_n of the FEM reference [m/s^2] (training only)
        target_du       (N, D)    u_end - u_n of the FEM reference [m] (training with a time stride only)
        target_dv       (N, D)    v_end - v_n of the FEM reference [m/s] (training with a time stride only)
        batch           (N,)      int64, PyG batch vector
    """

    def __init__(self,
                 node_static_dim: int,
                 edge_static_dim: int,
                 n_dim: int = 3,
                 hidden: int = 128,
                 n_blocks: int = 10,
                 n_layers: int = 2,
                 beta: float = 0.25,
                 gamma: float = 0.5,
                 use_physics_features: bool = True,
                 checkpoint_blocks: bool = False,
                 multi_step: bool = False) -> None:
        """Create the model.

        Args:
            node_static_dim: number of static node features, F_n.
            edge_static_dim: number of static edge features, F_e.
            n_dim: number of dimensions.
            hidden: number of latent features of the nodes and edges.
            n_blocks: number of message-passing blocks, at least `required_blocks` of the largest window
                Courant number of the data.
            n_layers: number of hidden layers of every MLP.
            beta: Newmark beta.
            gamma: Newmark gamma.
            use_physics_features: Jacobi inputs from the assembled operators, otherwise loads only.
            checkpoint_blocks: recompute the activations of the blocks in the backward pass instead of
                keeping them, which trades compute for device memory.
            multi_step: predict over a time stride, u, v and a independently; otherwise a single
                Newmark step through da.
        """
        super().__init__(n_dim, beta, gamma, use_physics_features, multi_step)

        node_dyn_dim = self.formulation.node_dyn_dim
        edge_dyn_dim = n_dim + 1  # relative displacement and its norm

        self.node_norm = Normalizer(node_static_dim + node_dyn_dim)
        self.edge_norm = Normalizer(edge_static_dim + edge_dyn_dim)

        self.net = EncodeProcessDecode(node_static_dim + node_dyn_dim,
                                       edge_static_dim + edge_dyn_dim,
                                       self.formulation.out_dim,
                                       hidden=hidden,
                                       n_blocks=n_blocks,
                                       n_layers=n_layers,
                                       checkpoint_blocks=checkpoint_blocks)

    # ---------------------------------------------------------------- forward
    def forward(self, data: Data, accumulate: bool = True) -> Dict[str, Tensor]:
        """Predict the state at the end of the step or window.

        Args:
            data: graph or batch with the fields listed in the class docstring.
            accumulate: update the normalisation statistics (training only).

        Returns:
            Output of `NewmarkFormulation.decode`.

        Raises:
            ValueError: if a single-step model gets a sample with a time stride.
        """
        formulation = self.formulation
        formulation.check(data)
        a_ref, dt = formulation.scales(data)

        node_feat = torch.cat([data.x_node, formulation.node_features(data, a_ref, dt)], dim=-1)
        src, dst = data.edge_index[0], data.edge_index[1]
        rel_u = (data.u[dst] - data.u[src]) / (a_ref * dt**2)[dst]
        edge_feat = torch.cat([data.edge_static, rel_u, rel_u.norm(dim=-1, keepdim=True)], dim=-1)

        x = self.node_norm(node_feat, accumulate)
        e = self.edge_norm(edge_feat, accumulate)
        y_hat = self.net(x, data.edge_index, e)  # non-dimensional correction
        return formulation.decode(y_hat, self.out_norm, data, a_ref, dt)


__all__ = ["NewmarkGNN", "EncodeProcessDecode", "build_mlp", "required_blocks"]
