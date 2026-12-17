"""Fourier neural operator surrogate for one Newmark step, or a window of steps, on structured brick meshes.

It is the `NewmarkGNN` surrogate of the `scatter` FEM code with another network: the same formulation
(`NewmarkFormulation`), so the same inputs, scales, outputs, losses, time stride and rollout, and the same
datasets, training and evaluation scripts. See utils.py for the formulation.

Grid: the meshes of run_scatter_gnn.py are structured hexahedral bricks (create_geo_file.py), so the nodes lie
on a uniform (n_x, n_y, n_z) grid and the FFT runs on the nodal values directly, without interpolation.
The dataset (`with_grid=True`) gives every node its cell, `grid_cell`, and every graph its grid shape,
`grid_shape`, and spacing over the mean edge length, `grid_spacing`.

Network: lift -> n_layers x [spectral convolution + local convolution, GELU] -> projection, the FNO of Li et al.
(2021, Fourier neural operator for parametric partial differential equations) with two changes:

  * the pointwise linear path of every layer is a local convolution of local_kernel^n_dim cells. One
    Newmark step is local: dt is below the critical time step, so a wave moves less than one element,
    and truncated Fourier modes alone smooth the element-scale part of the correction. local_kernel=1
    is the plain FNO.
  * the grid is padded with `padding` cells of zeros at the far end of every axis, because the solution
    is not periodic. The local convolutions see the zeros, which is how the model finds the free
    surface, a boundary the node types do not mark.

The model sees the displacement as its differences along the grid axes, divided by the reference
displacement, which is what the GNN gets on its edges: u itself has no scale over a window.

The Fourier modes are counted per grid, so on grids of different size the same mode has a different
wavelength in elements. A model is not resolution-invariant across the data set in either sense: the
domains range from 5 to 20 m and the elements from 0.2 to 1 m.

The cost of a step grows with the number of nodes (FFT, N log N), not with the number of edges times an
MLP as in the GNN: on the 13k-node grid of run_418, one step takes about 4 ms against 89 ms for the GNN
(RTX A1000, width 32, 8 modes, 4 layers).
"""

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data

from utils import NewmarkSurrogate, Normalizer, batch_vector

_CONV = {2: nn.Conv2d, 3: nn.Conv3d}


# --------------------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------------------
class SpectralConv(nn.Module):
    """Convolution in Fourier space: the lowest `modes` modes per axis, mixed by learned weights."""

    def __init__(self, width: int, modes: int, n_dim: int) -> None:
        """Create the layer.

        Args:
            width: number of channels in and out.
            modes: Fourier modes kept per axis and sign.
            n_dim: number of space dimensions.
        """
        super().__init__()
        self.modes = modes
        self.n_dim = n_dim
        # rfft halves the last axis, the others keep the positive and the negative modes
        n_corners = 2**(n_dim - 1)
        scale = 1.0 / (width * width)
        self.weight = nn.Parameter(scale * torch.randn(n_corners, width, width, *([modes] * n_dim), dtype=torch.cfloat))

    def forward(self, x: Tensor) -> Tensor:
        """Convolve in Fourier space with the lowest modes that the grid has.

        Args:
            x: grids, (G, width, *shape).

        Returns:
            Convolved grids, (G, width, *shape).
        """
        shape = x.shape[2:]
        dims = tuple(range(-self.n_dim, 0))
        x_ft = torch.fft.rfftn(x, dim=dims)
        # a small grid has fewer modes than the weights; the (n + 1) // 2 non-negative and n // 2 negative
        # modes of an axis of n cells do not overlap
        positive = [min(self.modes, (n + 1) // 2) for n in shape[:-1]]
        negative = [min(self.modes, n // 2) for n in shape[:-1]]
        last = slice(0, min(self.modes, shape[-1] // 2 + 1))

        out = x_ft.new_zeros(x_ft.shape)
        whole = (slice(None), slice(None))
        for corner, signs in enumerate(itertools.product((False, True), repeat=self.n_dim - 1)):
            counts = [n if is_negative else p for is_negative, p, n in zip(signs, positive, negative)]
            if 0 in counts:
                # slice(-0, None) would take every mode
                continue
            # the same slice on the weights, so that a weight stays with its mode on any grid size
            index = tuple(slice(-m, None) if is_negative else slice(0, m)
                          for is_negative, m in zip(signs, counts)) + (last, )
            out[whole + index] = torch.einsum("bi...,io...->bo...", x_ft[whole + index],
                                              self.weight[corner][whole + index])
        return torch.fft.irfftn(out, s=shape, dim=dims)


class FNOTrunk(nn.Module):
    """Lift, Fourier layers with a local path, projection; on grids of shape (G, C, n_x, n_y, n_z)."""

    def __init__(self,
                 in_dim: int,
                 out_dim: int,
                 n_dim: int,
                 width: int = 32,
                 modes: int = 8,
                 n_layers: int = 4,
                 local_kernel: int = 3,
                 padding: int = 4) -> None:
        """Create the network.

        Args:
            in_dim: number of input channels.
            out_dim: number of output channels.
            n_dim: number of space dimensions, 2 or 3.
            width: number of channels of the Fourier layers.
            modes: Fourier modes kept per axis and sign.
            n_layers: number of Fourier layers.
            local_kernel: cells per axis of the local convolution, odd; 1 for the plain FNO.
            padding: cells of zeros added at the far end of every axis.

        Raises:
            ValueError: if n_dim is not 2 or 3.
            ValueError: if local_kernel is not a positive odd number.
            ValueError: if padding is negative.
        """
        super().__init__()
        if n_dim not in _CONV:
            raise ValueError(f"the FNO supports 2 and 3 dimensions, got {n_dim}")
        if local_kernel < 1 or local_kernel % 2 != 1:
            raise ValueError(f"local_kernel must be a positive odd number, got {local_kernel}")
        if padding < 0:
            raise ValueError(f"padding must not be negative, got {padding}")
        conv = _CONV[n_dim]
        self.n_dim = n_dim
        self.padding = padding
        self.lift = nn.Sequential(conv(in_dim, width, 1), nn.GELU(), conv(width, width, 1))
        self.spectral = nn.ModuleList(SpectralConv(width, modes, n_dim) for _ in range(n_layers))
        self.local = nn.ModuleList(conv(width, width, local_kernel, padding=local_kernel // 2) for _ in range(n_layers))
        self.project = nn.Sequential(conv(width, 2 * width, 1), nn.GELU(), conv(2 * width, out_dim, 1))
        # zero-init the last layer -> the model starts as its baseline, as the GNN
        for parameter in self.project[-1].parameters():
            nn.init.zeros_(parameter)

    def forward(self, x: Tensor) -> Tensor:
        """Map input grids to output grids.

        Args:
            x: input grids, (G, in_dim, *shape).

        Returns:
            Output grids, (G, out_dim, *shape).
        """
        shape = x.shape[2:]
        x = self.lift(x)
        if self.padding:
            x = F.pad(x, [0, self.padding] * self.n_dim)
        for i, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            x = spectral(x) + local(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)
        x = x[(slice(None), slice(None), *(slice(0, n) for n in shape))]
        return self.project(x)


# --------------------------------------------------------------------------------------
# nodes <-> grids
# --------------------------------------------------------------------------------------
class GridBatch:
    """Where the nodes of every graph of a batch sit in their grid; graphs of one grid shape are stacked.

    The graphs of a batch may have different grids, so they are run in one stack per grid shape.

    Attributes:
        n_nodes: number of nodes of the batch.
        groups: per grid shape, the shape, its number of graphs, their nodes in the batch and the position of
            those nodes in the stacked grids.
    """

    def __init__(self, data: Data) -> None:
        """Group the graphs of a batch by grid shape.

        Args:
            data: graph or batch with grid_cell and grid_shape.

        Raises:
            ValueError: if the graphs carry no grid, i.e. the dataset was made without with_grid.
            ValueError: if the number of nodes of a graph is not that of its grid.
        """
        if getattr(data, "grid_cell", None) is None or getattr(data, "grid_shape", None) is None:
            raise ValueError("the FNO needs grid_cell and grid_shape, make the dataset with with_grid=True")
        n_graphs = int(data.dt.numel())
        shapes = [tuple(shape) for shape in data.grid_shape.view(n_graphs, -1).tolist()]
        ptr = getattr(data, "ptr", None)
        ptr = [0, int(data.num_nodes)] if ptr is None else ptr.tolist()
        cell = data.grid_cell
        self.n_nodes = int(cell.shape[0])

        graphs_of: Dict[Tuple[int, ...], List[int]] = {}
        for graph, shape in enumerate(shapes):
            if ptr[graph + 1] - ptr[graph] != math.prod(shape):
                raise ValueError(f"graph {graph} has {ptr[graph + 1] - ptr[graph]} nodes, its grid "
                                 f"{shape} has {math.prod(shape)}")
            graphs_of.setdefault(shape, []).append(graph)

        self.groups: List[Tuple[Tuple[int, ...], int, Tensor, Tensor]] = []
        for shape, graphs in graphs_of.items():
            nodes = torch.cat([torch.arange(ptr[g], ptr[g + 1], device=cell.device) for g in graphs])
            stack = torch.cat(
                [torch.full((ptr[g + 1] - ptr[g], ), k, device=cell.device) for k, g in enumerate(graphs)])
            self.groups.append((shape, len(graphs), nodes, stack * math.prod(shape) + cell[nodes]))

    def to_grid(self, x: Tensor) -> List[Tensor]:
        """Scatter nodal features to one stack of grids per grid shape, zero where a grid has no node.

        Args:
            x: nodal features, (N, F).

        Returns:
            One (G, F, *shape) stack of grids per grid shape.
        """
        grids = []
        for shape, n_graphs, nodes, position in self.groups:
            grid = x.new_zeros(n_graphs * math.prod(shape), x.shape[-1])
            grid[position] = x[nodes]
            grids.append(grid.view(n_graphs, *shape, -1).movedim(-1, 1))
        return grids

    def to_nodes(self, grids: Sequence[Tensor]) -> Tensor:
        """Gather nodal features from one stack of grids per grid shape.

        Args:
            grids: one (G, F, *shape) stack of grids per grid shape, in the order of `to_grid`.

        Returns:
            Nodal features, (N, F).
        """
        out = grids[0].new_zeros(self.n_nodes, grids[0].shape[1])
        for (shape, n_graphs, nodes, position), grid in zip(self.groups, grids):
            out[nodes] = grid.movedim(1, -1).reshape(n_graphs * math.prod(shape), -1)[position]
        return out

    def axis_differences(self, x: Tensor) -> Tensor:
        """Forward differences of nodal features along every grid axis, zero at the last cell.

        Args:
            x: (N, F) nodal features.

        Returns:
            (N, n_axes * F) differences, axis by axis.
        """
        differences = []
        for grid in self.to_grid(x):
            parts = [
                torch.cat(
                    [torch.diff(grid, dim=axis), torch.zeros_like(grid.narrow(axis, 0, 1))], dim=axis)
                for axis in range(2, grid.dim())
            ]
            differences.append(torch.cat(parts, dim=1))
        return self.to_nodes(differences)


# --------------------------------------------------------------------------------------
# main model
# --------------------------------------------------------------------------------------
class NewmarkFNO(NewmarkSurrogate):
    """Surrogate for a single Newmark step, or a window of steps, on a structured brick mesh.

    Takes the `torch_geometric.data.Data` fields of `NewmarkGNN` except the edges, plus::

        grid_cell    (N,)      int64, flat index of the cell of every node in its grid
        grid_shape   (B, D)    int64, grid of every graph, nodes per axis
        grid_spacing (B, D)    node spacing along every axis over the mean edge length
    """

    def __init__(self,
                 node_static_dim: int,
                 n_dim: int = 3,
                 width: int = 32,
                 modes: int = 8,
                 n_layers: int = 4,
                 local_kernel: int = 3,
                 padding: int = 4,
                 beta: float = 0.25,
                 gamma: float = 0.5,
                 use_physics_features: bool = True,
                 multi_step: bool = False) -> None:
        """Create the model.

        Args:
            node_static_dim: number of static node features.
            n_dim: number of dimensions, 2 or 3.
            width: number of channels of the Fourier layers.
            modes: Fourier modes kept per axis and sign.
            n_layers: number of Fourier layers.
            local_kernel: cells per axis of the local convolution, odd; 1 for the plain FNO.
            padding: cells of zeros added at the far end of every axis.
            beta: Newmark beta.
            gamma: Newmark gamma.
            use_physics_features: Jacobi inputs from the assembled operators, otherwise loads only.
            multi_step: predict over a time stride, u, v and a independently; otherwise a single
                Newmark step through da.
        """
        super().__init__(n_dim, beta, gamma, use_physics_features, multi_step)

        # static, dynamic, differences of u along every axis, grid spacing
        in_dim = node_static_dim + self.formulation.node_dyn_dim + n_dim * n_dim + n_dim
        self.node_norm = Normalizer(in_dim)
        self.net = FNOTrunk(in_dim,
                            self.formulation.out_dim,
                            n_dim,
                            width=width,
                            modes=modes,
                            n_layers=n_layers,
                            local_kernel=local_kernel,
                            padding=padding)

    # ---------------------------------------------------------------- forward
    def forward(self, data: Data, accumulate: bool = True, grid: Optional[GridBatch] = None) -> Dict[str, Tensor]:
        """Predict the state at the end of the step or window.

        Args:
            data: graph or batch with the fields listed in the class docstring.
            accumulate: update the normalisation statistics (training only).
            grid: layout of the batch, built from data if not given; a rollout passes it to build it once.

        Returns:
            Output of `NewmarkFormulation.decode`.

        Raises:
            ValueError: if a single-step model gets a sample with a time stride.
            ValueError: if grid is not given and the graphs carry no grid, or one has another number of
                nodes than its grid.
        """
        formulation = self.formulation
        formulation.check(data)
        grid = GridBatch(data) if grid is None else grid
        a_ref, dt = formulation.scales(data)
        batch = batch_vector(data)

        parts = [
            data.x_node,
            formulation.node_features(data, a_ref, dt),
            grid.axis_differences(data.u / (a_ref * dt**2)),
            data.grid_spacing.view(int(data.dt.numel()), -1)[batch]
        ]
        x = self.node_norm(torch.cat(parts, dim=-1), accumulate)
        y_hat = grid.to_nodes([self.net(stack) for stack in grid.to_grid(x)])
        return formulation.decode(y_hat, self.out_norm, data, a_ref, dt)


__all__ = ["NewmarkFNO", "FNOTrunk", "SpectralConv", "GridBatch"]
