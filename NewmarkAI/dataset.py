"""
Dataset that turns the HDF5 files written by `scatter.export_results.Write.generate_gnn_files`
into PyTorch Geometric graphs, one per (simulation, time step) pair.

The mesh graph is static, only the state changes with time, so the static part is read once
per simulation and shared by every sample of that simulation.

All features are made dimensionless before they reach the network:
  * lengths are divided by the mean edge length of the graph,
  * material properties are centred by the graph mean of their logarithm,
  * the dynamic quantities are scaled inside the model by a reference acceleration.

This is what allows a single model to be used on meshes of different size and refinement.

With a time stride of k a sample spans k solver steps, t -> t + k: its `dt` is the window T = k dt and
its physics inputs are those of a Newmark step of size T. The stride can be fixed in steps, or set per
run in Courant numbers (`stride_courant`): the time step differs by an order of magnitude between runs,
a fixed number of steps would let a wave cross very different distances per sample.

`with_grid` adds the structured grid of the mesh, which `NewmarkFNO` needs.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import numpy.typing as npt
import torch
from scipy import sparse
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data

from utils import PhysicsOperators, trapezoid_weights


def _csr(group) -> sparse.csr_matrix:
    return sparse.csr_matrix((group["data"][:], group["indices"][:], group["indptr"][:]),
                             shape=tuple(group.attrs["shape"]))


def _share_patterns(matrices: Sequence[sparse.csr_matrix]) -> None:
    """Let matrices with equal sparsity patterns use one copy of the index arrays.

    A matrix takes the index arrays of the first earlier matrix with the same pattern. The shared index
    arrays become read-only, so that an in-place change of one matrix, such as `eliminate_zeros`,
    raises instead of silently changing the others.

    Args:
        matrices: matrices in canonical format (sorted indices, no duplicates).
    """
    distinct: List[sparse.csr_matrix] = []
    for matrix in matrices:
        for other in distinct:
            if (matrix.shape == other.shape and np.array_equal(matrix.indptr, other.indptr)
                    and np.array_equal(matrix.indices, other.indices)):
                other.indptr.flags.writeable = False
                other.indices.flags.writeable = False
                matrix.indptr = other.indptr
                matrix.indices = other.indices
                break
        else:
            distinct.append(matrix)


class Simulation:
    """Static graph, assembled operators and state history of one `scatter` run.

    With a time stride of k, a sample spans k solver steps, the window T = k dt: the Courant numbers of
    the static features, the effective matrix and the predictor are those of a step of size T.
    """

    def __init__(self, path: str, time_stride: int = 1, stride_courant: Optional[float] = None):
        """Read a run.

        Args:
            path: data.hdf5 written by the exporter.
            time_stride: solver steps per sample.
            stride_courant: choose the time stride of this run so that the fastest wave crosses about this
                many of the smallest elements per sample; overrides time_stride.

        Raises:
            ValueError: if time_stride is below 1 or stride_courant is not positive.
        """
        self.path = path
        self._file: Optional[h5py.File] = None

        with h5py.File(path, "r") as f:
            self.n_dim = int(f.attrs["n_dim"])
            self.n_nodes = int(f.attrs["n_nodes"])
            self.n_eq = int(f.attrs["n_eq"])
            self.n_time = int(f.attrs["n_time"])
            self.dt = float(f.attrs["dt"])
            self.beta = float(f.attrs["beta"])
            self.gamma = float(f.attrs["gamma"])

            self.dof_index = f["mesh/dof_index"][:].astype(np.int64)
            self.dof_mask = f["mesh/dof_mask"][:].astype(np.float32)
            self.coordinates = f["mesh/coordinates"][:].astype(np.float64)
            bc = f["mesh/bc"][:].astype(np.int64)
            edge_index = f["graph/edge_index"][:].astype(np.int64)
            edge_attr = f["graph/edge_attr"][:].astype(np.float64)
            node_material = f["node/material"][:].astype(np.float64)     # E, nu, rho
            wave_speed = f["node/wave_speed"][:].astype(np.float64)      # cp, cs

            self.M = _csr(f["matrices/mass"])
            self.C = _csr(f["matrices/damping"])
            self.K = _csr(f["matrices/stiffness"])
        # once here, the torch operators share these arrays every time they are loaded
        for matrix in (self.M, self.C, self.K):
            matrix.sum_duplicates()
        # the exporter stores C and K, and in some runs M as well, on one pattern, and the dataset holds the
        # matrices of every run in memory, so an equal pattern is kept once
        _share_patterns((self.M, self.C, self.K))
        self.shared_pattern = all(m.indptr is self.K.indptr and m.indices is self.K.indices
                                  for m in (self.M, self.C))

        # ---------------------------------------------------------------- geometry scale
        d = self.n_dim
        self.h = float(np.mean(edge_attr[:, d]))                         # mean edge length
        self.h_min = float(np.min(edge_attr[:, d]))
        # cp dt / edge length of the exporter, the largest is the Courant number of the time step
        self.courant_max = float(np.max(edge_attr[:, d + 4]))

        # ---------------------------------------------------------------- static features
        # node type per dof: free / fixed / absorbing, one hot
        node_type = np.eye(3, dtype=np.float64)[np.clip(bc, 0, 2)].reshape(self.n_nodes, -1)

        log_E = np.log10(np.clip(node_material[:, 0:1], 1e-30, None))
        log_rho = np.log10(np.clip(node_material[:, 2:3], 1e-30, None))
        cp, cs = wave_speed[:, 0:1], wave_speed[:, 1:2]
        # at the time step, __set_time_stride scales the Courant columns to the window
        self.__node_static = np.concatenate(
            [node_type,
             log_E - log_E.mean(),                     # material contrast, not absolute value
             node_material[:, 1:2],                    # poisson
             log_rho - log_rho.mean(),
             cp * self.dt / self.h,                    # Courant number
             cs / np.clip(cp, 1e-30, None)],
            axis=1,
        )
        self.__node_courant = node_type.shape[1] + 3

        # edge_attr from the exporter: rel_pos, length, log10 E, nu, log10 rho, courant
        self.__edge_static = np.concatenate(
            [edge_attr[:, :d] / self.h,
             edge_attr[:, d:d + 1] / self.h,
             edge_attr[:, d + 1:d + 2] - log_E.mean(),
             edge_attr[:, d + 2:d + 3],
             edge_attr[:, d + 3:d + 4] - log_rho.mean(),
             edge_attr[:, d + 4:d + 5]],
            axis=1,
        )
        self.__edge_courant = d + 4

        self.edge_index = torch.as_tensor(edge_index, dtype=torch.int64)
        self.dof_mask_t = torch.as_tensor(self.dof_mask, dtype=torch.float32)
        self.__grid: Optional[Tuple[npt.NDArray[np.int64], Tuple[int, ...], npt.NDArray[np.float64]]] = None
        self.__grid_tensors: Optional[Dict[str, torch.Tensor]] = None

        # ---------------------------------------------------------------- time stride, operators
        self.__set_time_stride(time_stride, stride_courant)

    def __set_time_stride(self, time_stride: int, stride_courant: Optional[float]) -> None:
        """Set the time stride and everything that depends on it.

        Args:
            time_stride: solver steps per sample.
            stride_courant: choose the time stride so that the fastest wave crosses about this many of the
                smallest elements per sample; overrides time_stride.

        Raises:
            ValueError: if time_stride is below 1.
            ValueError: if stride_courant is not positive.
        """
        if stride_courant is not None:
            if stride_courant <= 0:
                raise ValueError(f"stride_courant must be positive, got {stride_courant}")
            time_stride = max(1, round(stride_courant / self.courant_max))
        if time_stride < 1:
            raise ValueError(f"time_stride must be at least 1, got {time_stride}")
        self.time_stride = int(time_stride)
        self.window = self.time_stride * self.dt

        x_node = self.__node_static.copy()
        x_node[:, self.__node_courant] *= self.time_stride
        edge_static = self.__edge_static.copy()
        edge_static[:, self.__edge_courant] *= self.time_stride
        self.x_node = torch.as_tensor(x_node, dtype=torch.float32)
        self.edge_static = torch.as_tensor(edge_static, dtype=torch.float32)

        # K_eff is not kept, with its own pattern it would add 40-50 % to M, C and K: the samples need only
        # its products and diagonal, and the operators assemble it when they are loaded
        k_eff = self.effective_matrix()
        self.k_eff_diag = np.clip(np.abs(k_eff.diagonal()), 1e-30, None)
        self.__k_eff_nbytes = int(np.promote_types(k_eff.indptr.dtype, k_eff.indices.dtype).itemsize
                                  * (k_eff.indptr.size + k_eff.indices.size) + 8 * k_eff.nnz)

    def strided(self, time_stride: int = 1, stride_courant: Optional[float] = None) -> "Simulation":
        """Copy of this run for another time stride.

        The copy shares the matrices, the state history and the open file, closing one closes both.

        Args:
            time_stride: solver steps per sample.
            stride_courant: choose the time stride so that the fastest wave crosses about this many of the
                smallest elements per sample; overrides time_stride.

        Returns:
            The run with the new time stride.
        """
        other = copy.copy(self)
        other.__set_time_stride(time_stride, stride_courant)
        return other

    @property
    def window_courant(self) -> float:
        """Largest distance a wave travels in one sample, in elements."""
        return self.time_stride * self.courant_max

    # -------------------------------------------------------------------- grid
    def grid(self) -> Tuple[npt.NDArray[np.int64], Tuple[int, ...], npt.NDArray[np.float64]]:
        """Find where the nodes sit in the structured grid of the mesh.

        Returns:
            Flat cell index of every node (C order), grid shape (nodes per axis) and node spacing along
            every axis over the mean edge length.

        Raises:
            ValueError: if the nodes do not form a uniform structured grid.
        """
        if self.__grid is None:
            self.__grid = _grid_layout(self.coordinates, self.h_min, self.h)
        return self.__grid

    def grid_tensors(self) -> Dict[str, torch.Tensor]:
        """Grid fields of the samples: grid_cell (N,), grid_shape (1, D) and grid_spacing (1, D).

        Returns:
            The fields, built once per run.

        Raises:
            ValueError: if the nodes do not form a uniform structured grid.
        """
        if self.__grid_tensors is None:
            cell, shape, spacing = self.grid()
            self.__grid_tensors = {"grid_cell": torch.as_tensor(cell, dtype=torch.int64),
                                   "grid_shape": torch.tensor([shape], dtype=torch.int64),
                                   "grid_spacing": torch.tensor(spacing[None, :], dtype=torch.float32)}
        return self.__grid_tensors

    # -------------------------------------------------------------------- lazy hdf5
    @property
    def file(self) -> h5py.File:
        # opened per process, so that DataLoader workers do not share a handle
        if self._file is None:
            self._file = h5py.File(self.path, "r")
        return self._file

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    # -------------------------------------------------------------------- layout
    def _scatter(self, vector: np.ndarray) -> np.ndarray:
        """(n_eq,) -> (n_nodes, n_dim), zero on the prescribed dofs."""
        out = np.zeros(self.n_nodes * self.n_dim)
        flat = self.dof_index.reshape(-1)
        free = flat >= 0
        out[free] = vector[flat[free]]
        return out.reshape(self.n_nodes, self.n_dim)

    def _gather(self, field: np.ndarray) -> np.ndarray:
        """(n_nodes, n_dim) -> (n_eq,)."""
        flat = self.dof_index.reshape(-1)
        free = np.flatnonzero(flat >= 0)
        out = np.zeros(self.n_eq)
        out[flat[free]] = field.reshape(-1)[free]
        return out

    # -------------------------------------------------------------------- physics
    def effective_matrix(self) -> sparse.csr_matrix:
        """Assemble the effective matrix of a step of the size of the window.

        When M, C and K share one pattern, its values are summed entry by entry, in the order and with the
        result of `(M + gamma T C + beta T^2 K).tocsr()`, and it shares their index arrays.

        Returns:
            K_eff = M + gamma T C + beta T^2 K, with T the window [kg].
        """
        c_factor = self.gamma * self.window
        k_factor = self.beta * self.window ** 2
        if self.shared_pattern:
            data = self.M.data + self.C.data * c_factor + self.K.data * k_factor
            # scipy's sum drops the entries that come out exactly zero, so its result is used if any does
            if np.all(data != 0):
                k_eff = sparse.csr_matrix(self.M.shape, dtype=data.dtype)
                k_eff.data, k_eff.indices, k_eff.indptr = data, self.M.indices, self.M.indptr
                k_eff.has_canonical_format = True
                return k_eff
        return (self.M + c_factor * self.C + k_factor * self.K).tocsr()

    def __effective_product(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Multiply by K_eff without assembling it.

        Args:
            x: vector in equation ordering.

        Returns:
            K_eff x, in equation ordering.
        """
        return (self.M @ x + self.C @ (self.gamma * self.window * x)
                + self.K @ (self.beta * self.window ** 2 * x))

    def operators(self, device: str = "cpu") -> PhysicsOperators:
        # not cached here: OperatorCache keeps a bounded number resident, a per-simulation
        # cache would hold the torch copy of every simulation's matrices in memory
        with warnings.catch_warnings():
            # torch shares the read-only pattern of the matrices, which nothing writes to
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            return PhysicsOperators.from_scipy(self.M, self.C, self.K, self.dof_index, self.window,
                                               self.beta, self.gamma, device=device,
                                               k_eff=self.effective_matrix())

    def operator_nbytes(self) -> int:
        """Compute the memory of the operators without assembling them.

        On the device every matrix has its own pattern, so this is more than the matrices take here
        when they share theirs.

        Returns:
            What `PhysicsOperators.nbytes` returns for `operators()` [bytes].
        """
        # the csr indices are promoted to a common type and the values to float64 in from_scipy
        matrices = sum(np.promote_types(m.indptr.dtype, m.indices.dtype).itemsize
                       * (m.indptr.size + m.indices.size) + 8 * m.nnz
                       for m in (self.M, self.C, self.K))
        # diag(K_eff) in float64 and the int64 equation to dof map
        return int(matrices + self.__k_eff_nbytes + 16 * self.n_eq)

    def predictor_residual(self, u: np.ndarray, v: np.ndarray, a: np.ndarray,
                           f_next: np.ndarray) -> np.ndarray:
        """`R_pred` at the end of the window, all inputs in equation ordering."""
        dt = self.window
        return (self.M @ a + self.C @ (v + dt * a)
                + self.K @ (u + dt * v + 0.5 * dt ** 2 * a) - f_next)

    # -------------------------------------------------------------------- sample
    def sample(self, t: int, use_physics_features: bool = True, with_grid: bool = False) -> Data:
        """Graph for the transition t -> t + time_stride.

        Args:
            t: solver step at the start of the window.
            use_physics_features: attach r_pred, jacobi and jacobi_residual.
            with_grid: attach the grid fields of the FNO.

        Returns:
            The sample.
        """
        f = self.file
        k = self.time_stride
        u, v, a = (f[f"dynamic/{name}"][[t, t + k]].astype(np.float64)
                   for name in ("displacement", "velocity", "acceleration"))
        loads = f["dynamic/force"][t:t + k + 1].astype(np.float64)
        force, force_next = loads[0], loads[-1]
        force_mean = trapezoid_weights(k).numpy() @ loads

        data = Data(
            x_node=self.x_node,
            edge_index=self.edge_index,
            edge_static=self.edge_static,
            u=torch.as_tensor(self._scatter(u[0]), dtype=torch.float32),
            v=torch.as_tensor(self._scatter(v[0]), dtype=torch.float32),
            a=torch.as_tensor(self._scatter(a[0]), dtype=torch.float32),
            f=torch.as_tensor(self._scatter(force), dtype=torch.float32),
            f_next=torch.as_tensor(self._scatter(force_next), dtype=torch.float32),
            f_mean=torch.as_tensor(self._scatter(force_mean), dtype=torch.float32),
            # increments in float64 before the cast, u itself is much larger than its change
            target_du=torch.as_tensor(self._scatter(u[1] - u[0]), dtype=torch.float32),
            target_dv=torch.as_tensor(self._scatter(v[1] - v[0]), dtype=torch.float32),
            target_da=torch.as_tensor(self._scatter(a[1] - a[0]), dtype=torch.float32),
            dof_mask=self.dof_mask_t,
            dt=torch.tensor([self.window], dtype=torch.float32),
            time_stride=torch.tensor([k], dtype=torch.int64),
        )
        data.num_nodes = self.n_nodes

        if use_physics_features:
            r_pred = self.predictor_residual(u[0], v[0], a[0], force_next)
            jacobi = -r_pred / self.k_eff_diag
            # same as PhysicsOperators.jacobi_inputs, kept in numpy to stay off the device
            jacobi_residual = -(self.__effective_product(jacobi) + r_pred) / self.k_eff_diag
            data.r_pred = torch.as_tensor(self._scatter(r_pred), dtype=torch.float32)
            data.jacobi = torch.as_tensor(self._scatter(jacobi), dtype=torch.float32)
            data.jacobi_residual = torch.as_tensor(self._scatter(jacobi_residual),
                                                   dtype=torch.float32)
        if with_grid:
            for key, value in self.grid_tensors().items():
                data[key] = value
        return data


def _grid_layout(coordinates: npt.NDArray[np.float64], h_min: float,
                 h: float) -> Tuple[npt.NDArray[np.int64], Tuple[int, ...], npt.NDArray[np.float64]]:
    """Find the cell of every node of a structured grid.

    Args:
        coordinates: (n_nodes, n_dim) node coordinates [m].
        h_min: smallest edge length [m], sets the tolerance of equal coordinates.
        h: mean edge length [m], the spacing is returned over it.

    Returns:
        Flat cell index of every node (C order), grid shape and node spacing along every axis over h.

    Raises:
        ValueError: if the spacing along an axis is not uniform.
        ValueError: if the nodes do not fill the grid one node per cell.
    """
    # the coordinates are stored in float32, a thousandth of an element is far above their round-off
    tolerance = 1e-3 * h_min
    cells, shape, spacing = [], [], []
    for axis in range(coordinates.shape[1]):
        key = np.round(coordinates[:, axis] / tolerance).astype(np.int64)
        values, index = np.unique(key, return_inverse=True)
        steps = np.diff(values) * tolerance
        if steps.size and not np.allclose(steps, steps.mean(), rtol=1e-2):
            raise ValueError(f"the node spacing along axis {axis} is not uniform, "
                             f"{steps.min():.4g} to {steps.max():.4g} m")
        cells.append(index.reshape(-1))
        shape.append(int(values.size))
        spacing.append(float(steps.mean()) / h if steps.size else 0.0)
    shape_t = tuple(shape)
    flat = np.ravel_multi_index(tuple(cells), shape_t)
    if math.prod(shape_t) != coordinates.shape[0] or np.unique(flat).size != coordinates.shape[0]:
        raise ValueError(f"the {coordinates.shape[0]} nodes do not fill a structured grid of {shape_t} "
                         f"nodes, the FNO needs a structured mesh")
    return flat.astype(np.int64), shape_t, np.asarray(spacing)


class NewmarkStepDataset(Dataset):
    """One sample per (simulation, time step). Use with `torch_geometric.loader.DataLoader`.

    :param paths: HDF5 files written by the exporter
    :param stride: keep one time step out of `stride`
    :param time_range: (first, last) time index to use, `last` is exclusive and may be None
    :param use_physics_features: attach `r_pred`, `jacobi` and `diag(K_eff)` to every sample
    :param max_nodes: skip simulations with more nodes than this (memory guard)
    :param steps_per_simulation: keep at most this many evenly spaced steps per simulation, applied
                                 after `stride`
    :param time_stride: solver steps per sample, t -> t + time_stride
    :param stride_courant: time stride of every run such that the fastest wave crosses about this many
                           of the smallest elements per sample, overrides `time_stride`
    :param with_grid: attach the structured grid of the mesh (NewmarkFNO); fails on a mesh that is not
                      a structured brick
    """

    def __init__(self, paths: Sequence[str], stride: int = 1,
                 time_range: Tuple[int, Optional[int]] = (0, None),
                 use_physics_features: bool = True,
                 max_nodes: Optional[int] = None,
                 steps_per_simulation: Optional[int] = None,
                 time_stride: int = 1,
                 stride_courant: Optional[float] = None,
                 with_grid: bool = False):
        self.paths = [p for p in paths]
        self.use_physics_features = use_physics_features
        self.with_grid = with_grid

        self.simulations: List[Simulation] = []
        self.index: List[Tuple[int, int]] = []
        for path in self.paths:
            # from the header, a skipped simulation would otherwise have all its matrices read
            if max_nodes is not None and _n_nodes(path) > max_nodes:
                continue
            simulation = Simulation(path, time_stride=time_stride, stride_courant=stride_courant)
            if with_grid:
                try:
                    simulation.grid()
                except ValueError as error:
                    raise ValueError(f"{path}: {error}") from error
            sim_id = len(self.simulations)
            self.simulations.append(simulation)

            # the last sample ends at the last stored step
            last_start = simulation.n_time - simulation.time_stride
            start, stop = time_range
            stop = last_start if stop is None else min(stop, last_start)
            if stop <= start:
                print(f"{run_name(path)}: a time stride of {simulation.time_stride} steps leaves no "
                      f"sample in its {simulation.n_time} stored steps")
            steps = range(start, stop, stride)
            # the time step differs per run, without a budget a run with a small one dominates
            if steps_per_simulation is not None and len(steps) > steps_per_simulation:
                keep = np.unique(np.linspace(0, len(steps) - 1, steps_per_simulation).round())
                steps = [steps[int(k)] for k in keep]
            self.index += [(sim_id, t) for t in steps]

        if not self.simulations:
            raise ValueError("no simulation left after filtering")

        self.n_dim = self.simulations[0].n_dim
        self.node_static_dim = self.simulations[0].x_node.shape[1]
        self.edge_static_dim = self.simulations[0].edge_static.shape[1]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Data:
        sim_id, t = self.index[idx]
        data = self.simulations[sim_id].sample(t, self.use_physics_features, self.with_grid)
        data.sim = torch.tensor([sim_id], dtype=torch.int64)
        data.t = torch.tensor([t], dtype=torch.int64)
        return data

    def operators(self, sim_id: int, device: str = "cpu") -> PhysicsOperators:
        return self.simulations[sim_id].operators(device)

    def sample_nodes(self) -> npt.NDArray[np.int64]:
        """Number of nodes of every sample.

        Returns:
            Number of nodes of the graph of every sample, in the order of the dataset.
        """
        return np.array([self.simulations[sim_id].n_nodes for sim_id, _ in self.index],
                        dtype=np.int64)

    def sample_simulations(self) -> npt.NDArray[np.int64]:
        """Get the simulation of every sample.

        Returns:
            Index of the simulation of every sample, in the order of the dataset.
        """
        return np.array([sim_id for sim_id, _ in self.index], dtype=np.int64)

    def operator_nbytes(self) -> npt.NDArray[np.int64]:
        """Compute the memory of the operators of every simulation.

        Returns:
            Memory of the operators of every simulation, in the order of `simulations` [bytes].
        """
        return np.array([simulation.operator_nbytes() for simulation in self.simulations],
                        dtype=np.int64)

    def close(self) -> None:
        for simulation in self.simulations:
            simulation.close()


class NodeBudgetBatchSampler(Sampler[List[int]]):
    """Batches filled up to a number of nodes instead of a number of graphs.

    The meshes differ in size by orders of magnitude, so a fixed number of graphs per batch is either
    small for the small meshes or does not fit in memory for the large ones. A graph with more nodes
    than the budget gets a batch of its own.

    With `max_group_bytes`, a shuffled epoch is drawn in groups: the simulations are shuffled and cut
    into groups whose operators fit in that memory, and the samples are shuffled within a group. An
    `OperatorCache` of that size then loads the operators of every simulation once per epoch, a fully
    random order loads them again for most batches. A batch never spans two groups.
    """

    def __init__(self, n_nodes: Sequence[int], max_nodes: int, shuffle: bool = True, seed: int = 0,
                 simulations: Optional[Sequence[int]] = None,
                 simulation_bytes: Optional[Sequence[int]] = None,
                 max_group_bytes: Optional[float] = None):
        """Create the sampler.

        Args:
            n_nodes: number of nodes of every sample of the dataset.
            max_nodes: maximum number of nodes of a batch.
            shuffle: draw the samples in a new random order every epoch.
            seed: seed of the random order.
            simulations: simulation of every sample, needed for max_group_bytes.
            simulation_bytes: memory of the operators of every simulation, indexed by the values of
                simulations [bytes], needed for max_group_bytes.
            max_group_bytes: memory of the operators of a group of simulations [bytes]. A simulation
                that alone exceeds it gets a group of its own. None draws the samples of all
                simulations in one random order.

        Raises:
            ValueError: if max_nodes is not positive.
            ValueError: if max_group_bytes is given without simulations and simulation_bytes.
            ValueError: if max_group_bytes is not positive.
            ValueError: if simulations does not have one entry per sample.
            ValueError: if simulations refers to a simulation without simulation_bytes.
        """
        if max_nodes <= 0:
            raise ValueError(f"max_nodes must be positive, got {max_nodes}")
        self.n_nodes = np.asarray(n_nodes, dtype=np.int64)
        self.max_nodes = max_nodes
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.max_group_bytes = max_group_bytes
        if max_group_bytes is None:
            return
        if simulations is None or simulation_bytes is None:
            raise ValueError("max_group_bytes needs simulations and simulation_bytes")
        if max_group_bytes <= 0:
            raise ValueError(f"max_group_bytes must be positive, got {max_group_bytes}")
        simulations = np.asarray(simulations, dtype=np.int64)
        simulation_bytes = np.asarray(simulation_bytes, dtype=np.int64)
        if simulations.shape != self.n_nodes.shape:
            raise ValueError(f"simulations has {simulations.size} entries for "
                             f"{self.n_nodes.size} samples")
        if simulations.size and (simulations.min() < 0 or simulations.max() >= simulation_bytes.size):
            raise ValueError(f"simulations refers to simulations 0 to {simulations.max()}, "
                             f"simulation_bytes has {simulation_bytes.size}")
        # samples of every simulation, found once instead of every epoch
        self._simulation_ids, inverse = np.unique(simulations, return_inverse=True)
        self._members = [np.flatnonzero(inverse == k) for k in range(self._simulation_ids.size)]
        self._simulation_bytes = simulation_bytes[self._simulation_ids]

    def __groups(self, rng: np.random.Generator) -> List[npt.NDArray[np.int64]]:
        """Draw the groups of one epoch.

        Args:
            rng: random generator of the epoch.

        Returns:
            Samples of every group, shuffled within the group.
        """
        groups: List[npt.NDArray[np.int64]] = []
        current: List[npt.NDArray[np.int64]] = []
        total = 0
        for k in rng.permutation(self._simulation_ids.size):
            size = int(self._simulation_bytes[k])
            if current and total + size > self.max_group_bytes:
                groups.append(rng.permutation(np.concatenate(current)))
                current, total = [], 0
            current.append(self._members[k])
            total += size
        if current:
            groups.append(rng.permutation(np.concatenate(current)))
        return groups

    def _batches(self) -> List[List[int]]:
        if not self.shuffle:
            groups = [np.arange(len(self.n_nodes))]
        elif self.max_group_bytes is None:
            groups = [np.random.default_rng([self.seed, self.epoch]).permutation(len(self.n_nodes))]
        else:
            groups = self.__groups(np.random.default_rng([self.seed, self.epoch]))

        batches: List[List[int]] = []
        for order in groups:
            current: List[int] = []
            total = 0
            for idx in order:
                n = int(self.n_nodes[idx])
                if current and total + n > self.max_nodes:
                    batches.append(current)
                    current, total = [], 0
                current.append(int(idx))
                total += n
            # a batch across two groups would need the operators of both in the cache at once
            if current:
                batches.append(current)
        return batches

    def __len__(self) -> int:
        return len(self._batches())

    def __iter__(self):
        batches = self._batches()
        self.epoch += 1
        return iter(batches)


class OperatorCache:
    """Keeps the assembled operators of the most recently used simulations on the device.

    The size of the operators differs by orders of magnitude between simulations, so the cache is
    bounded by memory instead of by a number of simulations. The operators of the current batch stay
    on the device until the batch is done, even when the cache has already evicted them.
    """

    def __init__(self, dataset: NewmarkStepDataset, device: str = "cpu", max_bytes: float = 8e9):
        """Create an empty cache.

        Args:
            dataset: dataset that assembles the operators.
            device: device that holds the cached operators.
            max_bytes: memory the cached operators may use [bytes]. The operators of a simulation
                that alone exceed it are still loaded.
        """
        self.dataset = dataset
        self.device = device
        self.max_bytes = max_bytes
        self._cache: Dict[int, PhysicsOperators] = {}
        self._order: List[int] = []
        self._bytes = 0

    def __getitem__(self, sim_id: int) -> PhysicsOperators:
        if sim_id not in self._cache:
            # assembled on the cpu first, that shares the scipy arrays and gives the size to evict
            operators = self.dataset.operators(sim_id)
            size = operators.nbytes()
            while self._order and self._bytes + size > self.max_bytes:
                self._bytes -= self._cache.pop(self._order.pop(0)).nbytes()
            self._cache[sim_id] = operators.to(self.device)
            self._bytes += size
        else:
            self._order.remove(sim_id)
        self._order.append(sim_id)
        return self._cache[sim_id]

    def for_batch(self, batch) -> List[PhysicsOperators]:
        """Operators ordered like the graphs of the batch."""
        return [self[int(sim_id)] for sim_id in batch.sim]

    def clear(self) -> None:
        """Release the cached operators."""
        self._cache.clear()
        self._order.clear()
        self._bytes = 0


def _n_nodes(path: str) -> int:
    with h5py.File(path, "r") as f:
        return int(f.attrs["n_nodes"])


def run_name(path: str) -> str:
    """Get the name of the run folder of a data.hdf5 file.

    Run i has the same mesh, soil and random field in every data set (the moving-load runs reuse
    those of the static runs), so the name identifies the soil across data sets.

    Args:
        path: path of the data.hdf5 file.

    Returns:
        Name of the folder that holds the file, e.g. run_12.
    """
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def find_simulations(root: str, pattern: str = "data.hdf5") -> List[str]:
    """All `pattern` files under `root`, sorted."""
    found = []
    for directory, _, files in os.walk(root):
        if pattern in files:
            found.append(os.path.join(directory, pattern))
    return sorted(found)


__all__ = ["Simulation", "NewmarkStepDataset", "NodeBudgetBatchSampler", "OperatorCache",
           "find_simulations", "run_name"]
