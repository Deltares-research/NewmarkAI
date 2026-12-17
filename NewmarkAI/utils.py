"""Formulation shared by `NewmarkGNN` and `NewmarkFNO`, which differ only in the network.

It covers what a Newmark surrogate predicts, how its output becomes the state at the end of the step, the
losses, the rollout and the assembled operators they use.

Single step (multi_step=False, the default): Newmark written with the acceleration increment
`da = a_{n+1} - a_n` as the only unknown::

    a_{n+1} = a_n + da
    v_{n+1} = v_n + dt a_n                 + gamma dt^1 da
    u_{n+1} = u_n + dt v_n + dt^2 / 2 a_n  + beta  dt^2 da

Substituting this into the dynamic equilibrium at t + dt gives an *exact* linear system::

    K_eff da = -R_pred
    K_eff  = M + gamma dt C + beta dt^2 K
    R_pred = M a_n + C (v_n + dt a_n) + K (u_n + dt v_n + dt^2 / 2 a_n) - f_{n+1}

so predicting `da` is exactly what the iterative solver does at every step. The output is
therefore usable both as the answer (surrogate) and as `x0` for CG/GMRES (preconditioner).

The network does not predict `da` directly. It predicts a correction on top of the Jacobi
step::

    da_jacobi = -R_pred / diag(K_eff)
    da        = da_jacobi + a_ref * net(...)

with `a_ref` the per-graph RMS of `da_jacobi`. Consequences:

  * a zero-initialised decoder reproduces the Jacobi preconditioner, so training starts
    from a sane baseline instead of from noise;
  * every input and output is non-dimensional, which is what lets a single model cover
    different mesh sizes, element sizes, stiffnesses and load amplitudes;
  * the target is O(1), unlike `du` which is ~1e-6 m.

Time stride (multi_step=True): with a time stride of k solver steps the model predicts the state at t + k from
the state at t, over the window T = k dt, so a rollout calls it k times less often. k fine Newmark steps do not
satisfy the Newmark relations of a single step of size T, so u, v and a at t + k are three independent unknowns:
the model predicts a correction of each on top of the constant-acceleration predictor::

    u_{t+k} = u_t + T v_t + T^2 / 2 a_t  + a_ref T^2 net_u
    v_{t+k} = v_t + T a_t                + a_ref T   net_v
    a_{t+k} = a_t                        + a_ref     net_a

The physics features are those of the single step with dt replaced by T: R_pred is the out-of-balance
force of the predictor at t + k, and the Jacobi inputs use K_eff(T) = M + gamma T C + beta T^2 K. For
k = 1 they are exactly the single-step ones. The window-mean load is an extra input, the load at both
ends of the window misses a moving load that passes a node within it.

The GNN bounds the time stride by its number of message-passing blocks, see NewmarkGNN.py.

Losses:

  * data: MSE on the non-dimensional correction(s), masked to the free dofs.
  * physics: relative dynamic-equilibrium residual at the end of the step or window, evaluated with the
    assembled operators of the simulation::

        ||M a_end + C v_end + K u_end - f_end|| / ||R_pred||

    For the single step it is ||K_eff da + R_pred|| / ||R_pred||, the relative residual an iterative solver
    reports, so it doubles as the metric of the preconditioner use case. Over a window the reference
    satisfies it as well, but it no longer determines the state, so it is a regulariser next to the data term.

Set `use_physics_features=False` for a pure data-driven surrogate that never touches the
assembled matrices.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
from scipy import sparse
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.utils import scatter


# --------------------------------------------------------------------------------------
# feature normalisation
# --------------------------------------------------------------------------------------
class Normalizer(nn.Module):
    """Online (running) feature normaliser, as in MeshGraphNets.

    Statistics are accumulated during the first `max_accumulations` training
    batches and then frozen. Buffers are part of the state_dict, so inference is
    reproducible.

    Attributes:
        count: number of accumulated samples, (1,).
        n_accum: number of accumulated batches, (1,).
        sum: sum of every feature over the accumulated samples, (size,).
        sum_sq: sum of the square of every feature over the accumulated samples, (size,).
        max_accumulations: number of training batches after which the statistics are frozen.
        eps: variance below which a feature counts as constant, in the units of the feature squared.
    """

    # registered buffers, declared so that the type checker knows they are tensors
    count: Tensor
    n_accum: Tensor
    sum: Tensor
    sum_sq: Tensor

    def __init__(self, size: int, max_accumulations: int = 10**6, eps: float = 1e-8) -> None:
        """Create the normaliser with empty statistics.

        Args:
            size: number of features.
            max_accumulations: number of training batches after which the statistics are frozen.
            eps: variance below which a feature counts as constant, in the units of the feature squared.
        """
        super().__init__()
        # float, because freeze_normalizers sets it to n_accum
        self.max_accumulations: float = max_accumulations
        self.eps = eps
        self.register_buffer("count", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("n_accum", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("sum", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("sum_sq", torch.zeros(size, dtype=torch.float64))

    @torch.no_grad()
    def __accumulate(self, x: Tensor) -> None:
        """Add a batch of features to the statistics.

        Args:
            x: features, (n_samples, size).
        """
        self.count += x.shape[0]
        self.sum += x.detach().double().sum(0)
        self.sum_sq += (x.detach().double()**2).sum(0)
        self.n_accum += 1

    def mean(self) -> Tensor:
        """Compute the mean of every feature over the accumulated samples.

        Returns:
            Mean, (size,).
        """
        c = self.count.clamp(min=1.0)
        return (self.sum / c).float()

    def std(self) -> Tensor:
        """Compute the standard deviation of every feature over the accumulated samples.

        Returns:
            Standard deviation, (size,); 1 for a feature that is constant in the accumulated samples.
        """
        c = self.count.clamp(min=1.0)
        var = self.sum_sq / c - (self.sum / c)**2
        # a feature that is constant in the training data (e.g. a single poisson ratio) would be
        # divided by sqrt(eps) and explode for any other value at inference
        std = torch.where(var > self.eps, var.clamp(min=self.eps).sqrt(), torch.ones_like(var))
        return std.float()

    def forward(self, x: Tensor, accumulate: bool = True) -> Tensor:
        """Normalise features, after adding them to the statistics while those still accumulate.

        Args:
            x: features, (n_samples, size).
            accumulate: add x to the statistics; only in training mode and before the statistics are frozen.

        Returns:
            Normalised features, (n_samples, size).
        """
        if accumulate and self.training and float(self.n_accum) < self.max_accumulations:
            self.__accumulate(x)
        return (x - self.mean()) / self.std()

    def inverse(self, x: Tensor) -> Tensor:
        """Undo the normalisation.

        Args:
            x: normalised features, (n_samples, size).

        Returns:
            Features in their own units, (n_samples, size).
        """
        return x * self.std() + self.mean()


# --------------------------------------------------------------------------------------
# assembled operators of one simulation
# --------------------------------------------------------------------------------------
@dataclass
class PhysicsOperators:
    """Sparse M, C, K and the Newmark effective matrix of a single simulation.

    Also holds the mapping between the nodal layout (n_nodes, n_dim) and the equation
    layout (n_eq,): `eq_to_flat[e]` is the position of equation `e` in a flattened
    (n_nodes * n_dim) vector.

    With a time stride, `dt` is the window T = k dt of the prediction and `k_eff` the effective
    matrix of a step of that size.

    Attributes:
        M: mass matrix, sparse CSR (n_eq, n_eq) [kg].
        C: damping matrix, sparse CSR (n_eq, n_eq) [N s/m].
        K: stiffness matrix, sparse CSR (n_eq, n_eq) [N/m].
        k_eff: effective matrix M + gamma dt C + beta dt^2 K, sparse CSR (n_eq, n_eq) [kg].
        k_eff_diag: diagonal of k_eff, (n_eq,) [kg].
        eq_to_flat: position of every equation in a flattened nodal vector, (n_eq,) int64.
        n_nodes: number of nodes.
        n_dim: number of dimensions.
        dt: time step, or the window of the prediction with a time stride [s].
        beta: Newmark beta.
        gamma: Newmark gamma.
    """

    M: Tensor
    C: Tensor
    K: Tensor
    k_eff: Tensor
    k_eff_diag: Tensor
    eq_to_flat: Tensor
    n_nodes: int
    n_dim: int
    dt: float
    beta: float
    gamma: float

    # -------------------------------------------------------------------- construction
    @classmethod
    def from_scipy(cls,
                   M: sparse.spmatrix,
                   C: sparse.spmatrix,
                   K: sparse.spmatrix,
                   dof_index: npt.NDArray[np.int64],
                   dt: float,
                   beta: float,
                   gamma: float,
                   device: Union[str, torch.device] = "cpu",
                   dtype: torch.dtype = torch.float64,
                   k_eff: Optional[sparse.spmatrix] = None) -> "PhysicsOperators":
        """Convert the scipy operators of a simulation.

        Args:
            M: mass matrix, (n_eq, n_eq) [kg].
            C: damping matrix, (n_eq, n_eq) [N s/m].
            K: stiffness matrix, (n_eq, n_eq) [N/m].
            dof_index: equation number of every dof, -1 if prescribed, (n_nodes, n_dim).
            dt: time step, or the window of the prediction with a time stride [s].
            beta: Newmark beta.
            gamma: Newmark gamma.
            device: torch device of the operators.
            dtype: floating-point dtype of the operators.
            k_eff: M + gamma dt C + beta dt^2 K [kg], assembled here if not given.

        Returns:
            The operators.
        """
        if k_eff is None:
            k_eff = (M + gamma * dt * C + beta * dt**2 * K).tocsr()

        flat = dof_index.reshape(-1)
        free = np.flatnonzero(flat >= 0)
        eq_to_flat = np.empty(M.shape[0], dtype=np.int64)
        eq_to_flat[flat[free]] = free

        return cls(M=_scipy_to_torch(M, device, dtype),
                   C=_scipy_to_torch(C, device, dtype),
                   K=_scipy_to_torch(K, device, dtype),
                   k_eff=_scipy_to_torch(k_eff, device, dtype),
                   k_eff_diag=torch.as_tensor(k_eff.diagonal().copy(), dtype=dtype, device=device),
                   eq_to_flat=torch.as_tensor(eq_to_flat, device=device),
                   n_nodes=dof_index.shape[0],
                   n_dim=dof_index.shape[1],
                   dt=float(dt),
                   beta=float(beta),
                   gamma=float(gamma))

    def to(self, device: Union[str, torch.device]) -> "PhysicsOperators":
        """Copy the operators to a device.

        Args:
            device: torch device.

        Returns:
            The operators on that device.
        """
        return PhysicsOperators(self.M.to(device), self.C.to(device), self.K.to(device), self.k_eff.to(device),
                                self.k_eff_diag.to(device), self.eq_to_flat.to(device), self.n_nodes, self.n_dim,
                                self.dt, self.beta, self.gamma)

    def nbytes(self) -> int:
        """Memory held by the operators [bytes]."""
        matrices = sum(m.crow_indices().nbytes + m.col_indices().nbytes + m.values().nbytes
                       for m in (self.M, self.C, self.K, self.k_eff))
        return matrices + self.k_eff_diag.nbytes + self.eq_to_flat.nbytes

    # -------------------------------------------------------------------- layout
    def gather(self, field: Tensor) -> Tensor:
        """Convert a field from the nodal to the equation layout, dropping the prescribed dofs.

        Args:
            field: nodal field, (n_nodes, n_dim).

        Returns:
            Equation vector, (n_eq, 1).
        """
        return field.reshape(-1)[self.eq_to_flat].unsqueeze(-1)

    def scatter(self, vector: Tensor) -> Tensor:
        """Convert a vector from the equation to the nodal layout, zero on the prescribed dofs.

        Args:
            vector: equation vector, (n_eq, 1).

        Returns:
            Nodal field, (n_nodes, n_dim).
        """
        out = vector.new_zeros(self.n_nodes * self.n_dim)
        out[self.eq_to_flat] = vector.reshape(-1)
        return out.view(self.n_nodes, self.n_dim)

    def dof_mask(self, like: Tensor) -> Tensor:
        """Build the mask of the free dofs in the nodal layout.

        Args:
            like: tensor whose dtype and device the mask takes.

        Returns:
            1.0 on free dofs and 0.0 on prescribed dofs, (n_nodes, n_dim).
        """
        mask = like.new_zeros(self.n_nodes * self.n_dim)
        mask[self.eq_to_flat] = 1.0
        return mask.view(self.n_nodes, self.n_dim)

    # -------------------------------------------------------------------- physics
    def predictor_residual(self, u: Tensor, v: Tensor, a: Tensor, f_next: Tensor) -> Tensor:
        """Compute the out-of-balance force of the constant-acceleration predictor.

        Args:
            u: displacement at the start of the step [m], nodal layout.
            v: velocity at the start of the step [m/s], nodal layout.
            a: acceleration at the start of the step [m/s^2], nodal layout.
            f_next: external force at the end of the step [N], nodal layout.

        Returns:
            R_pred [N], nodal layout.
        """
        dt = self.dt
        residual = (torch.sparse.mm(self.M, self.gather(a)) + torch.sparse.mm(self.C, self.gather(v + dt * a)) +
                    torch.sparse.mm(self.K, self.gather(u + dt * v + 0.5 * dt**2 * a)) - self.gather(f_next))
        return self.scatter(residual)

    def jacobi_step(self, r_pred: Tensor) -> Tensor:
        """Solve `K_eff da = -R_pred` with the diagonal of K_eff only.

        Args:
            r_pred: out-of-balance force of the predictor [N], nodal layout.

        Returns:
            Jacobi step [m/s^2], nodal layout.
        """
        return self.scatter(-self.gather(r_pred) / self.k_eff_diag.unsqueeze(-1))

    def jacobi_inputs(self, r_pred: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute the Jacobi step and the Jacobi correction of the residual it leaves.

        Args:
            r_pred: out-of-balance force of the predictor [N], nodal layout.

        Returns:
            Jacobi step and next Jacobi correction [m/s^2], nodal layout.
        """
        jacobi = self.jacobi_step(r_pred)
        return jacobi, self.jacobi_step(self.residual(jacobi, r_pred))

    def residual(self, da: Tensor, r_pred: Tensor) -> Tensor:
        """Compute `K_eff da + R_pred`, the equilibrium residual at t + dt.

        Args:
            da: acceleration increment [m/s^2], nodal layout.
            r_pred: out-of-balance force of the predictor [N], nodal layout.

        Returns:
            Residual [N], nodal layout.
        """
        return self.scatter(torch.sparse.mm(self.k_eff, self.gather(da)) + self.gather(r_pred))

    def equilibrium_residual(self, du: Tensor, dv: Tensor, da: Tensor, r_pred: Tensor) -> Tensor:
        """Compute the dynamic-equilibrium residual of a state given as corrections of the predictor.

        Args:
            du: displacement minus the predictor displacement [m], nodal layout.
            dv: velocity minus the predictor velocity [m/s], nodal layout.
            da: acceleration minus the predictor acceleration [m/s^2], nodal layout.
            r_pred: out-of-balance force of the predictor [N], nodal layout.

        Returns:
            M a + C v + K u - f at the end of the step [N], nodal layout. With du, dv and da of a single
            Newmark step it equals `residual(da, r_pred)`.
        """
        # from the corrections, M a + C v + K u itself cancels to the residual and would lose its digits
        return self.scatter(
            torch.sparse.mm(self.M, self.gather(da)) + torch.sparse.mm(self.C, self.gather(dv)) +
            torch.sparse.mm(self.K, self.gather(du)) + self.gather(r_pred))


def _scipy_to_torch(matrix: sparse.spmatrix, device: Union[str, torch.device], dtype: torch.dtype) -> Tensor:
    # csr shares the scipy arrays, coo had to be sorted by coalesce every time a simulation was
    # loaded, which took seconds for the large meshes
    csr = matrix.tocsr()
    if not csr.has_canonical_format:
        # cusparse expects sorted column indices without duplicates
        csr = csr.copy()
        csr.sum_duplicates()
    index_dtype = np.promote_types(csr.indptr.dtype, csr.indices.dtype)
    return torch.sparse_csr_tensor(torch.as_tensor(csr.indptr.astype(index_dtype, copy=False)),
                                   torch.as_tensor(csr.indices.astype(index_dtype, copy=False)),
                                   torch.as_tensor(csr.data, dtype=dtype),
                                   size=csr.shape).to(device)


def ops_relative_residual(operators: PhysicsOperators, da: Tensor, r_pred: Tensor) -> Tensor:
    """Compute the relative residual ||K_eff da + R_pred|| / ||R_pred|| of an acceleration increment.

    Args:
        operators: operators of the simulation.
        da: acceleration increment [m/s^2], nodal layout.
        r_pred: out-of-balance force of the predictor [N], nodal layout.

    Returns:
        Relative residual, a float64 scalar.
    """
    residual = operators.residual(da.double(), r_pred.double())
    return residual.norm() / r_pred.double().norm().clamp(min=1e-30)


def graph_rms(x: Tensor, mask: Tensor, batch: Tensor, n_graphs: int, eps: float = 1e-30) -> Tensor:
    """Compute the RMS of `x` over the unmasked entries of every graph.

    Args:
        x: nodal values, (n_nodes, n_features).
        mask: 1.0 on the entries to include and 0.0 elsewhere, the shape of x.
        batch: graph of every node, (n_nodes,).
        n_graphs: number of graphs.
        eps: lower bound of the result, in the units of x.

    Returns:
        RMS of every graph, (n_graphs, 1).
    """
    square = scatter((x * mask).pow(2).sum(-1, keepdim=True), batch, 0, n_graphs, reduce="sum")
    count = scatter(mask.sum(-1, keepdim=True), batch, 0, n_graphs, reduce="sum").clamp(min=1.0)
    return (square / count).sqrt().clamp(min=eps)


def batch_vector(data: Data) -> Tensor:
    """Get the PyG batch vector of a graph or batch.

    Args:
        data: graph or batch.

    Returns:
        (n_nodes,) graph of every node, all zeros for a single graph without a batch vector.
    """
    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(data.num_nodes, dtype=torch.int64, device=data.u.device)
    return batch


def trapezoid_weights(time_stride: int, device: Optional[Union[str, torch.device]] = None) -> Tensor:
    """Weights of the window-mean load over the time stride + 1 loads of a window.

    Args:
        time_stride: number of solver steps of the window.
        device: torch device of the weights.

    Returns:
        (time_stride + 1,) weights, the trapezoidal rule divided by the window.
    """
    weights = torch.ones(time_stride + 1, dtype=torch.float64, device=device)
    weights[[0, -1]] = 0.5
    return weights / time_stride


# --------------------------------------------------------------------------------------
# formulation shared by the GNN and the FNO
# --------------------------------------------------------------------------------------
class NewmarkFormulation:
    """What a Newmark surrogate predicts, and how its output becomes the state at the end of the step.

    Shared by NewmarkGNN and NewmarkFNO, which differ only in the network. It holds no parameters: the
    normalisers stay in the models, so that their state_dict is that of the first NewmarkGNN.
    """

    def __init__(self, n_dim: int, beta: float, gamma: float, use_physics_features: bool, multi_step: bool) -> None:
        """Create the formulation.

        Args:
            n_dim: number of dimensions.
            beta: Newmark beta.
            gamma: Newmark gamma.
            use_physics_features: Jacobi inputs from the assembled operators, otherwise loads only.
            multi_step: predict over a time stride, u, v and a independently; otherwise a single
                Newmark step through da.
        """
        self.n_dim = n_dim
        self.beta = beta
        self.gamma = gamma
        self.use_physics_features = use_physics_features
        self.multi_step = multi_step

    @property
    def out_dim(self) -> int:
        """Number of outputs per node: da, or the corrections of u, v and a."""
        return 3 * self.n_dim if self.multi_step else self.n_dim

    @property
    def node_dyn_dim(self) -> int:
        """Number of dynamic node features."""
        # v, a, dof_mask + (jacobi, jacobi_residual) or (f_next, df), + the window-mean load
        return (6 if self.multi_step else 5) * self.n_dim

    # ---------------------------------------------------------------- checks
    def check(self, data: Data) -> None:
        """Check that the model can predict the samples.

        Args:
            data: graph or batch.

        Raises:
            ValueError: if a single-step formulation gets a sample with a time stride.
        """
        stride = getattr(data, "time_stride", None)
        if not self.multi_step and stride is not None and bool((stride != 1).any()):
            raise ValueError("a single-step model (multi_step=False) cannot predict over a time stride, "
                             "the Newmark relations of da only link consecutive steps")

    # ---------------------------------------------------------------- scaling
    def scales(self, data: Data) -> Tuple[Tensor, Tensor]:
        """Compute the reference acceleration and the time step of every node.

        The reference acceleration is the RMS of the Jacobi step (or of `a_n` without the
        physics features). Dividing every quantity by it removes the dependence on the
        load amplitude and on the material stiffness, which is what allows a single model
        to cover simulations of very different magnitude. With a time stride the time step is the
        window T.

        Args:
            data: graph or batch.

        Returns:
            Reference acceleration [m/s^2] and time step, or window, [s] of every node, each (n_nodes, 1).
        """
        batch = batch_vector(data)
        n_graphs = int(data.dt.numel())
        source = data.jacobi if self.use_physics_features else data.a
        a_ref = graph_rms(source, data.dof_mask, batch, n_graphs, eps=1e-25)
        # a graph at rest would divide by ~0
        a_ref = torch.where(a_ref > 1e-20, a_ref, torch.ones_like(a_ref))
        return a_ref[batch], data.dt.view(-1, 1)[batch]

    # ---------------------------------------------------------------- features
    def node_features(self, data: Data, a_ref: Tensor, dt: Tensor) -> Tensor:
        """Non-dimensional dynamic node features, appended to the static ones by the models.

        Args:
            data: graph or batch.
            a_ref: reference acceleration of every node [m/s^2].
            dt: time step, or window, of every node [s].

        Returns:
            (n_nodes, node_dyn_dim) features.
        """
        v_ref = a_ref * dt
        batch = batch_vector(data)
        n_graphs = int(data.dt.numel())

        if self.use_physics_features:
            # r_pred / diag(K_eff) would only repeat the Jacobi step; the next Jacobi correction
            # instead carries the off-diagonal coupling of K_eff, which the mesh edges miss
            extra = [data.jacobi / a_ref, data.jacobi_residual / a_ref]
        else:
            f_ref = graph_rms(data.f_next, data.dof_mask, batch, n_graphs, eps=1e-12)[batch]
            extra = [data.f_next / f_ref, (data.f_next - data.f) / f_ref]

        features = [data.v / v_ref, data.a / a_ref, *extra, data.dof_mask]
        if self.multi_step:
            # the loads at both ends miss a moving load that passes a node within the window
            loads = torch.cat([data.f, data.f_next, data.f_mean], dim=-1)
            load_ref = graph_rms(loads, data.dof_mask.repeat(1, 3), batch, n_graphs, eps=1e-12)[batch]
            features.append((data.f_mean - data.f_next) / load_ref)
        return torch.cat(features, dim=-1)

    # ---------------------------------------------------------------- outputs
    def newmark_update(self, u: Tensor, v: Tensor, a: Tensor, da: Tensor, dt: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Apply the Newmark relations of one step to an acceleration increment.

        Args:
            u: displacement at the start of the step [m].
            v: velocity at the start of the step [m/s].
            a: acceleration at the start of the step [m/s^2].
            da: acceleration increment over the step [m/s^2].
            dt: time step of every node [s].

        Returns:
            Displacement [m], velocity [m/s] and acceleration [m/s^2] at the end of the step.
        """
        a_next = a + da
        v_next = v + dt * a + self.gamma * dt * da
        u_next = u + dt * v + 0.5 * dt**2 * a + self.beta * dt**2 * da
        return u_next, v_next, a_next

    @staticmethod
    def predictor(data: Data, dt: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute the constant-acceleration predictor of the state at the end of the window.

        Args:
            data: graph or batch with u, v and a.
            dt: time step, or window, of every node [s].

        Returns:
            Predicted displacement [m], velocity [m/s] and acceleration [m/s^2].
        """
        return data.u + dt * data.v + 0.5 * dt**2 * data.a, data.v + dt * data.a, data.a

    def decode(self, y_hat: Tensor, out_norm: Normalizer, data: Data, a_ref: Tensor, dt: Tensor) -> Dict[str, Tensor]:
        """Turn the network output into the state at the end of the step or window.

        Args:
            y_hat: normalised network output, (n_nodes, out_dim).
            out_norm: normaliser of the output.
            data: graph or batch.
            a_ref: reference acceleration of every node [m/s^2].
            dt: time step, or window, of every node [s].

        Returns:
            y_hat, da = a_end - a, a_ref, dt and u_next, v_next, a_next; with a time stride also
            correction, the corrections of u, v and a over the predictor.
        """
        mask = data.dof_mask
        y = out_norm.inverse(y_hat)
        if not self.multi_step:
            baseline = data.jacobi if self.use_physics_features else torch.zeros_like(data.a)
            da = (baseline + a_ref * y) * mask
            u_next, v_next, a_next = self.newmark_update(data.u, data.v, data.a, da, dt)
            return {
                "y_hat": y_hat,
                "da": da,
                "a_ref": a_ref,
                "dt": dt,
                "u_next": u_next,
                "v_next": v_next,
                "a_next": a_next
            }

        y_u, y_v, y_a = y.split(self.n_dim, dim=-1)
        correction = (a_ref * dt**2 * y_u * mask, a_ref * dt * y_v * mask, a_ref * y_a * mask)
        u_pred, v_pred, a_pred = self.predictor(data, dt)
        return {
            "y_hat": y_hat,
            "da": correction[2],
            "a_ref": a_ref,
            "dt": dt,
            "correction": correction,
            "u_next": u_pred + correction[0],
            "v_next": v_pred + correction[1],
            "a_next": a_pred + correction[2]
        }

    def target(self, data: Data, a_ref: Tensor, dt: Tensor) -> Tensor:
        """Non-dimensional correction that reproduces the reference, before the output normaliser.

        Args:
            data: graph or batch with target_da, and target_du and target_dv with a time stride.
            a_ref: reference acceleration of every node [m/s^2].
            dt: time step, or window, of every node [s].

        Returns:
            (n_nodes, out_dim) target.
        """
        if not self.multi_step:
            baseline = data.jacobi if self.use_physics_features else torch.zeros_like(data.a)
            return (data.target_da - baseline) / a_ref
        # from the increments, the large u itself cancels exactly
        return torch.cat([(data.target_du - dt * data.v - 0.5 * dt**2 * data.a) / (a_ref * dt**2),
                          (data.target_dv - dt * data.a) / (a_ref * dt), data.target_da / a_ref],
                         dim=-1)

    # ---------------------------------------------------------------- losses
    def data_loss(self, out: Dict[str, Tensor], data: Data, out_norm: Normalizer, accumulate: bool = True) -> Tensor:
        """Compute the MSE of the non-dimensional correction(s), averaged over the free dofs.

        Args:
            out: output of the model.
            data: graph or batch with the targets.
            out_norm: normaliser of the output, which also normalises the target.
            accumulate: update the statistics of the output normaliser (training only).

        Returns:
            Loss, a scalar.
        """
        target = out_norm(self.target(data, out["a_ref"], out["dt"]), accumulate)
        mask = data.dof_mask.repeat(1, self.out_dim // self.n_dim)
        return ((out["y_hat"] - target)**2 * mask).sum() / mask.sum().clamp(min=1.0)

    def equilibrium_residual(self, operators: PhysicsOperators, out: Dict[str, Tensor], data: Data,
                             select: Tensor) -> Tensor:
        """Dynamic-equilibrium residual at the end of the step or window of one graph.

        Args:
            operators: operators of the graph, assembled for its time step or window.
            out: output of the model.
            data: graph or batch.
            select: nodes of the graph in the batch.

        Returns:
            M a + C v + K u - f at the end [N], nodal layout, float64.
        """
        r_pred = data.r_pred[select].double()
        if not self.multi_step:
            return operators.residual(out["da"][select].double(), r_pred)
        du, dv, da = (c[select].double() for c in out["correction"])
        return operators.equilibrium_residual(du, dv, da, r_pred)

    def physics_loss(self, out: Dict[str, Tensor], data: Data, operators: Sequence[PhysicsOperators]) -> Tensor:
        """Compute the squared relative equilibrium residual at the end, averaged over the graphs of the batch.

        Args:
            out: output of the model.
            data: graph or batch with r_pred.
            operators: operators of every graph of the batch; `operators[i]` are those of graph `i` *of the
                batch*, not of simulation i.

        Returns:
            Loss, a float32 scalar.
        """
        batch = batch_vector(data)
        losses = []
        for i, ops in enumerate(operators):
            select = batch == i
            r_pred = data.r_pred[select].double()
            residual = self.equilibrium_residual(ops, out, data, select)
            losses.append(residual.pow(2).sum() / r_pred.pow(2).sum().clamp(min=1e-30))
        return torch.stack(losses).mean().float()

    @torch.no_grad()
    def relative_residuals(self, out: Dict[str, Tensor], data: Data,
                           operators: Sequence[PhysicsOperators]) -> List[float]:
        """Compute ||M a + C v + K u - f|| / ||R_pred|| at the end, for every graph of the batch.

        Args:
            out: output of the model.
            data: graph or batch.
            operators: operators of every graph of the batch.

        Returns:
            Relative residual of every graph.
        """
        batch = batch_vector(data)
        residuals = []
        for i, ops in enumerate(operators):
            select = batch == i
            residual = self.equilibrium_residual(ops, out, data, select)
            residuals.append(float(residual.norm() / data.r_pred[select].double().norm().clamp(min=1e-30)))
        return residuals


@torch.no_grad()
def rollout(model: "NewmarkSurrogate",
            data: Data,
            force_sequence: Tensor,
            n_steps: int,
            operators: Optional[PhysicsOperators] = None) -> Dict[str, Tensor]:
    """Autoregressive rollout on a single graph, one prediction per time stride.

    Args:
        model: NewmarkGNN or NewmarkFNO.
        data: graph with the initial state; `dt` is the window of the prediction and `time_stride` its
            number of solver steps (1 if missing).
        force_sequence: (n_steps + 1, N, D) external force history at the solver steps [N].
        n_steps: number of solver steps; the rollout stops at the last whole window.
        operators: assembled operators for the window, required when the physics features are used
            because `r_pred` has to be recomputed at every prediction.

    Returns:
        Stacked (n_windows + 1, N, D) trajectories, the solver steps they are at and, if operators are
        given, the relative residual of every prediction.

    Raises:
        ValueError: if the physics features are used without operators.
        ValueError: if a single-step model gets a time stride.
        ValueError: if the operators are assembled for another window than the graph's.
    """
    formulation: NewmarkFormulation = model.formulation
    model.eval()
    if formulation.use_physics_features and operators is None:
        raise ValueError("rollout with physics features needs the assembled operators")
    stride = getattr(data, "time_stride", None)
    stride = 1 if stride is None else int(stride)
    if stride != 1 and not formulation.multi_step:
        raise ValueError(f"a single-step model cannot roll out with a time stride of {stride}")
    if operators is not None and not math.isclose(operators.dt, float(data.dt), rel_tol=1e-5):
        raise ValueError(f"the operators are assembled for a step of {operators.dt:.6e} s, "
                         f"the graph predicts over {float(data.dt):.6e} s")

    state = data.clone()
    trajectory = {"u": [state.u], "v": [state.v], "a": [state.a]}
    residuals = []
    weights = trapezoid_weights(stride, force_sequence.device).to(force_sequence.dtype)
    n_windows = n_steps // stride

    for window in range(n_windows):
        loads = force_sequence[window * stride:(window + 1) * stride + 1]
        state.f, state.f_next = loads[0], loads[-1]
        state.f_mean = torch.tensordot(weights, loads, dims=1)
        if operators is not None:
            r_pred = operators.predictor_residual(state.u.double(), state.v.double(), state.a.double(),
                                                  state.f_next.double())
            jacobi, jacobi_residual = operators.jacobi_inputs(r_pred)
            state.r_pred = r_pred.float()
            state.jacobi = jacobi.float()
            state.jacobi_residual = jacobi_residual.float()

        out = model(state, accumulate=False)
        if operators is not None:
            residuals.append(formulation.relative_residuals(out, state, [operators])[0])

        state.u, state.v, state.a = out["u_next"], out["v_next"], out["a_next"]
        trajectory["u"].append(state.u)
        trajectory["v"].append(state.v)
        trajectory["a"].append(state.a)

    result = {key: torch.stack(value) for key, value in trajectory.items()}
    result["steps"] = torch.arange(0, n_windows * stride + 1, stride)
    if residuals:
        result["relative_residual"] = torch.tensor(residuals)
    return result


# --------------------------------------------------------------------------------------
# base class of the models
# --------------------------------------------------------------------------------------
class NewmarkSurrogate(nn.Module):
    """Base class of NewmarkGNN and NewmarkFNO: the formulation, the output normaliser, the losses and inference.

    A subclass adds its network and the normalisers of its inputs, and implements `forward`.
    """

    def __init__(self, n_dim: int, beta: float, gamma: float, use_physics_features: bool, multi_step: bool) -> None:
        """Create the formulation and the output normaliser.

        Args:
            n_dim: number of dimensions.
            beta: Newmark beta.
            gamma: Newmark gamma.
            use_physics_features: Jacobi inputs from the assembled operators, otherwise loads only.
            multi_step: predict over a time stride, u, v and a independently; otherwise a single
                Newmark step through da.
        """
        super().__init__()
        self.n_dim = n_dim
        self.beta = beta
        self.gamma = gamma
        self.use_physics_features = use_physics_features
        self.multi_step = multi_step
        self.formulation = NewmarkFormulation(n_dim, beta, gamma, use_physics_features, multi_step)
        self.out_norm = Normalizer(self.formulation.out_dim)

    # ---------------------------------------------------------------- forward
    def forward(self, data: Data, accumulate: bool = True) -> Dict[str, Tensor]:
        """Predict the state at the end of the step or window.

        Args:
            data: graph or batch.
            accumulate: update the normalisation statistics (training only).

        Returns:
            Output of `NewmarkFormulation.decode`.

        Raises:
            NotImplementedError: always, a subclass provides the network.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement forward")

    def freeze_normalizers(self) -> None:
        """Stop updating the feature and target statistics, call after the statistics pass."""
        for norm in self.modules():
            if isinstance(norm, Normalizer):
                norm.max_accumulations = float(norm.n_accum)

    # ---------------------------------------------------------------- losses
    def data_loss(self, out: Dict[str, Tensor], data: Data, accumulate: bool = True) -> Tensor:
        """Compute the MSE of the non-dimensional correction, averaged over the free dofs.

        Args:
            out: output of the model.
            data: graph or batch with the targets.
            accumulate: update the statistics of the output normaliser (training only).

        Returns:
            Loss, a scalar.
        """
        return self.formulation.data_loss(out, data, self.out_norm, accumulate)

    def physics_loss(self, out: Dict[str, Tensor], data: Data, operators: Sequence[PhysicsOperators]) -> Tensor:
        """Compute the squared relative equilibrium residual at the end, averaged over the graphs of the batch.

        Args:
            out: output of the model.
            data: graph or batch with r_pred.
            operators: operators of every graph of the batch; `operators[i]` are those of graph `i` *of the
                batch*, not of simulation i.

        Returns:
            Loss, a float32 scalar.
        """
        return self.formulation.physics_loss(out, data, operators)

    def relative_residuals(self, out: Dict[str, Tensor], data: Data,
                           operators: Sequence[PhysicsOperators]) -> List[float]:
        """Compute the relative equilibrium residual at the end of every graph of the batch.

        Args:
            out: output of the model.
            data: graph or batch.
            operators: operators of every graph of the batch.

        Returns:
            Relative residual of every graph.
        """
        return self.formulation.relative_residuals(out, data, operators)

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def predict_step(self, data: Data) -> Dict[str, Tensor]:
        """Predict one step or window in evaluation mode, without updating the normalisers.

        For the single step `da` is the initial guess for `K_eff da = -R_pred`, `u_next` the surrogate answer.

        Args:
            data: graph or batch.

        Returns:
            Output of `NewmarkFormulation.decode`.
        """
        self.eval()
        return self.forward(data, accumulate=False)

    @torch.no_grad()
    def rollout(self,
                data: Data,
                force_sequence: Tensor,
                n_steps: int,
                operators: Optional[PhysicsOperators] = None) -> Dict[str, Tensor]:
        """Autoregressive rollout on a single graph, see the module function `rollout`.

        Args:
            data: graph with the initial state.
            force_sequence: (n_steps + 1, N, D) external force history at the solver steps [N].
            n_steps: number of solver steps.
            operators: assembled operators for the window, required with the physics features.

        Returns:
            Output of the module function `rollout`.
        """
        return rollout(self, data, force_sequence, n_steps, operators)


__all__ = [
    "NewmarkFormulation", "NewmarkSurrogate", "PhysicsOperators", "Normalizer", "batch_vector", "graph_rms",
    "ops_relative_residual", "rollout", "trapezoid_weights"
]
