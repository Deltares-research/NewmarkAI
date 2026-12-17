"""Simple evaluation of a trained GNN or FNO against the explicit Newmark solver of scatter.

Example:
    python GNN/evaluate.py --newmark_device gpu --data /mnt/p/11212716-026-newmarkai/data_pulse/validation \
        --checkpoint GNN/checkpoints/h100_mixed/best.pt --output GNN/new_evaluation/pulse

Every run under --data is computed again in three ways:

  1. solver: NewmarkExplicit (NewmarkExplicitGPU on the gpu), unchanged, once with every pair of an iterative
     linear solver of --linear_solvers and a preconditioner of --preconditioners (all of them by default):
         linear solvers   cg, gmres (restarted every 20 iterations), bicgstab
         preconditioners  none, jacobi, ssor (omega 1), ilu (spilu, drop tolerance 1e-4, fill factor 10)
     They are the classes of PuggleSolvers with their default parameters (rtol 1e-12, at most 10,000
     iterations), looked up by name: CGSolver, GMRESSolver, BICSTABSolver, JacobiPreconditioner,
     SSORPreconditioner and ILUPreconditioner on the cpu, the same names with GPU appended on the gpu. A pair
     that the installed PuggleSolvers does not have, or that the Newmark solver refuses, is left out with a
     message; on 2026-12-10 that is SSOR and ILU on the gpu, which have no gpu class, while NewmarkExplicitGPU
     takes no other preconditioner than JacobiPreconditionerGPU. Once PuggleSolvers has them, they are run without
     a change here. The preconditioner is built once per run, on the effective stiffness matrix, and once more on
     the mass matrix for the initial acceleration; both count in the time.
  2. surrogate: NewmarkExplicitAI (newmark_ai_solver.py), where the model replaces the linear solve. From the
     initial state it predicts the acceleration increment of every step from the state at the end of the
     previous one (autoregressive rollout). It is computed once: its one linear solve left, the initial
     acceleration, uses Jacobi-preconditioned CG on the cpu, and the runs start at rest without load, so that
     solve is M a0 = 0 and takes no iteration whatever the linear solver.
  3. warm start: every solver of 1., with the linear solver started from an initial guess of du instead of from
     zero, given by the initial_guess of NewmarkExplicit (PuggleSolvers with that argument, branch
     feature/initial-guess). Each guess is a separate run of the whole time loop:
         previous  du with the acceleration increment of the previous step, costs nothing
         model     du with the acceleration increment the model predicts
     Every guess solves to the same tolerance as the solver, so the solution is the same: only the number of
     iterations and the time change. The solver of 1. with the same linear solver and preconditioner starts from
     zero and is their reference.

The methods are named in summary.csv after the linear solver and the preconditioner, e.g. "NewmarkExplicit
CG+Jacobi", "GNN surrogate", "GMRES+ILU warm start: previous" and "BiCGSTAB+none warm start: fno", which are also
in the linear_solver and preconditioner columns. iterations_per_step is the mean number of iterations of the linear
solver per step, as PuggleSolvers counts them: an iteration of CG or BiCGSTAB, an inner iteration of GMRES
(on the gpu cupy runs every restart cycle to its end, so whole cycles of 20). A linear solve that does not converge
within the maximum number of iterations, or breaks down, ends the method: its row has the error, with the step of
the solve (step 0 is the initial acceleration), and no time or error.

--newmark_device chooses the Newmark solvers (scipy on the cpu, cupy on the gpu), --ai_device the device of the
GNN or FNO, the same as --newmark_device if not given. The surrogate runs entirely on the ai device, apart from
the initial acceleration, so it does not depend on --newmark_device; --skip_surrogate leaves it out, e.g. when it
has been computed in a run with the solvers on the other device. With the solvers on the cpu and the model on the
gpu, the warm start copies the state to the gpu and the guess back to the cpu at every step, as a cpu solver with
a gpu next to it would.

Every method is compared with the displacement and the velocity stored in the file, over all equations (every
node and direction of the mesh). They are stored in float32, so errors below ~1e-6 are not resolved. Times are wall
times of the computation, including the copy of the stored steps to the host, but not reading the file or comparing
with the stored solution.

--skip_solver leaves out the solvers and the previous-increment warm starts, which do not depend on the model, when
another checkpoint has computed them.

Output: summary.csv in --output, one row per run and method, rewritten after every method, and settings.json with
--data, the devices, the gpu, the checkpoint, --output-interval, --max-steps, and the tolerances of the linear
solvers and the parameters of the preconditioners available on the device. Started again with a subset of
--linear_solvers or --preconditioners, or once PuggleSolvers has a class it lacked, the evaluation adds to the same
summary.csv. A change to PuggleSolvers that keeps the parameters, e.g. a fix of a preconditioner, is not seen:
delete the rows it changes. Next to them, time_history/<run>.npz
holds the displacement and velocity of one node of the run at the output steps, computed by every method and stored
in the file: the node at the top surface (y = y_max) closest to its middle (x = x_max / 2, z = z_max / 2). Its
resolution in time is --output-interval, as the solvers keep no other steps. Started again with the same
--output, the evaluation continues: the run and method pairs in summary.csv are skipped, failed ones included
(delete their lines to compute them again), and different settings are refused. Stopping it, e.g. with Ctrl+C,
loses only the method in progress. A failed read of the data, e.g. when the network drive drops, stops the
evaluation in the same way, so the method is computed again at the next start. The data is read before and after
the timed computation, so a slow network does not change the times.
"""

import argparse
import csv
import gc
import json
import os
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import h5py
import numpy as np
import numpy.typing as npt
import torch
from scipy import sparse

from solvers import linear_equations_solvers, preconditioners
from solvers.base_solver import InitialGuess
from solvers.linear_equations_solvers import CGSolver, LinearSolversABC
from solvers.newmark_solver import NewmarkExplicit, NewmarkExplicitGPU
from solvers.preconditioners import JacobiPreconditioner, PreconditionerABC

from dataset import Simulation, find_simulations, run_name
from newmark_ai_solver import NewmarkExplicitAI, NewmarkModel, NewmarkModelGuess

try:
    import cupy as cp
except ImportError:
    cp = None

# numpy array on the cpu, cupy array on the gpu
Array = Any

GUESSES = ("previous", "model")
COLUMNS = ("run", "n_eq", "n_steps", "method", "linear_solver", "preconditioner", "newmark_device", "ai_device",
           "time_total", "time_per_step", "time_guess", "iterations_per_step", "rel_l2_u", "max_error_u", "rel_l2_v",
           "max_error_v", "diverged_at_step", "error")
# iterative linear solvers of the Newmark solvers, by their name on the command line: their name in summary.csv,
# and their class in PuggleSolvers on the cpu; the class on the gpu has GPU appended, as CGSolverGPU
LINEAR_SOLVERS: Dict[str, Tuple[str, str]] = {
    "cg": ("CG", "CGSolver"),
    "gmres": ("GMRES", "GMRESSolver"),
    "bicgstab": ("BiCGSTAB", "BICSTABSolver"),
}
# preconditioners in the same layout, with no class for no preconditioner. The classes are looked up by name, so
# that a gpu version added to PuggleSolvers, e.g. SSORPreconditionerGPU, is used without a change here
PRECONDITIONERS: Dict[str, Tuple[str, Optional[str]]] = {
    "none": ("none", None),
    "jacobi": ("Jacobi", "JacobiPreconditioner"),
    "ssor": ("SSOR", "SSORPreconditioner"),
    "ilu": ("ILU", "ILUPreconditioner"),
}
# what PuggleSolvers raises when a linear solve does not converge or breaks down, see _check_convergence
CONVERGENCE_ERRORS = ("did not converge", "broke down")
# fields compared with the stored solution, as the key of their columns and their name under dynamic/ in data.hdf5
FIELDS = {"u": "displacement", "v": "velocity"}
# tolerance [m] on the y coordinate of the nodes at the top surface, far below the size of an element
SURFACE_TOLERANCE = 1e-3


def class_name(name: str, device: str) -> str:
    """Name of a linear solver or preconditioner of PuggleSolvers on a device.

    Args:
        name: name of the class on the cpu, a value of LINEAR_SOLVERS or PRECONDITIONERS.
        device: "cpu" or "gpu".

    Returns:
        The name, with GPU appended on the gpu, as CGSolverGPU.
    """
    return name + ("GPU" if device == "gpu" else "")


def find_class(module: Any, name: Optional[str], device: str) -> Optional[type]:
    """Find a linear solver or preconditioner of PuggleSolvers on a device.

    Args:
        module: solvers.linear_equations_solvers or solvers.preconditioners.
        name: name of the class on the cpu, a value of LINEAR_SOLVERS or PRECONDITIONERS.
        device: "cpu" or "gpu".

    Returns:
        The class named by class_name; None if the module has no such class, or if name is None.
    """
    if name is None:
        return None
    return getattr(module, class_name(name, device), None)


class Device:
    """Newmark solver of the cpu (scipy) or of the gpu (cupy), and the torch device of the model."""

    def __init__(self, name: str, model_name: Optional[str] = None):
        """Pick the libraries of the solver and the device of the model.

        Args:
            name: device of the solvers, "cpu" or "gpu".
            model_name: device of the model, "cpu" or "gpu"; the device of the solvers if None.

        Raises:
            ImportError: if the solvers run on the gpu and cupy is not installed.
            RuntimeError: if the solvers or the model run on the gpu and torch sees no cuda device.
        """
        self.name = name
        self.model_name = name if model_name is None else model_name
        if "gpu" in (self.name, self.model_name) and not torch.cuda.is_available():
            raise RuntimeError("the gpu evaluation needs a cuda device visible to torch")
        if name == "gpu":
            if cp is None:
                raise ImportError("the gpu evaluation needs cupy, as the gpu solvers do")
            self.solver_class = NewmarkExplicitGPU
        else:
            self.solver_class = NewmarkExplicit
        self.torch_device = torch.device("cuda" if self.model_name == "gpu" else "cpu")

    def refusal(self, linear_solve: "LinearSolve") -> Optional[str]:
        """Tell why the Newmark solver of the device cannot use a linear solver and preconditioner, if it cannot.

        The Newmark solver is made once with them, so that this follows the installed PuggleSolvers: today
        NewmarkExplicitGPU refuses any preconditioner but JacobiPreconditionerGPU.

        Args:
            linear_solve: linear solver and preconditioner.

        Returns:
            The reason, None if the Newmark solver takes them.
        """
        try:
            linear_solver, preconditioner = linear_solve.build(self.name)
            self.solver_class(linear_solver=linear_solver, preconditioner=preconditioner)
        except (LookupError, ValueError) as error:
            return str(error)
        return None

    def solver_settings(self) -> Dict[str, Dict[str, Any]]:
        """Parameters of every linear solver and preconditioner of the device, as PuggleSolvers sets them by default.

        Returns:
            For every name in summary.csv of a class that PuggleSolvers has on the device, the numbers and strings
            among the attributes of a new instance, e.g. the rtol and maxiter of the linear solvers and the omega
            of SSOR.
        """
        classes = [(label, find_class(linear_equations_solvers, name, self.name))
                   for label, name in LINEAR_SOLVERS.values()]
        classes += [(label, find_class(preconditioners, name, self.name)) for label, name in PRECONDITIONERS.values()]
        # the lists of iterations are left out: they are results, not settings
        return {label: {key: value for key, value in vars(cls()).items() if isinstance(value, (int, float, str))}
                for label, cls in classes if cls is not None}

    def clock(self) -> float:
        """Wall time [s], read once the solver and the model have finished the work queued so far."""
        if self.name == "gpu":
            cp.cuda.Device().synchronize()
        if self.model_name == "gpu":
            torch.cuda.synchronize()
        return time.perf_counter()

    def free_memory(self) -> None:
        """Give the memory that cupy and torch keep cached back to the gpu."""
        gc.collect()
        if self.name == "gpu":
            cp.get_default_memory_pool().free_all_blocks()
        if self.model_name == "gpu":
            torch.cuda.empty_cache()


class FemProblem:
    """Matrices, force history and stored solution of one run."""

    def __init__(self, path: str, output_interval: int = 1, max_steps: Optional[int] = None):
        """Read a data.hdf5 file written by scatter.

        Args:
            path: the data.hdf5 file.
            output_interval: compare with the stored solution every output_interval steps.
            max_steps: compute only the first max_steps steps, all of them if None.
        """
        self.path = path
        self.name = run_name(path)
        self.simulation = Simulation(path)
        n_time = self.simulation.n_time if max_steps is None else min(self.simulation.n_time, max_steps + 1)
        self.n_steps = n_time - 1
        self.time = self.simulation.file["time/time"][:n_time].astype(np.float64)
        self.force = self.__read_force(n_time)
        self.output_interval = output_interval
        self.history_node, self.history_coordinates, self.history_dofs = self.__find_history_node()

    @property
    def n_eq(self) -> int:
        """Number of equations."""
        return self.simulation.n_eq

    def __find_history_node(self) -> Tuple[int, npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Find the node of the time history: the one at the top surface closest to its middle.

        The top surface is at y = y_max, and its middle at x = x_max / 2, z = z_max / 2; the mesh starts at 0.

        Returns:
            Index of the node, its coordinates [m], and the equations of its x, y and z displacement, -1 where the
            displacement is fixed.
        """
        coordinates = self.simulation.file["mesh/coordinates"][:].astype(np.float64)
        dof_index = self.simulation.file["mesh/dof_index"][:]
        x_max, y_max, z_max = coordinates.max(axis=0)
        surface = np.flatnonzero(np.abs(coordinates[:, 1] - y_max) < SURFACE_TOLERANCE)
        distance = np.hypot(coordinates[surface, 0] - x_max / 2, coordinates[surface, 2] - z_max / 2)
        node = int(surface[np.argmin(distance)])
        return node, coordinates[node], dof_index[node].astype(np.int64)

    def __read_force(self, n_time: int) -> sparse.csc_matrix:
        # the solver takes the force as an (n_eq, n_time) matrix; dense it would not fit in memory for the
        # large runs, while only the loaded dofs are non-zero
        dataset = self.simulation.file["dynamic/force"]
        rows, columns, values = [], [], []
        for t in range(n_time):
            row = dataset[t].astype(np.float64)
            nonzero = np.flatnonzero(row)
            rows.append(nonzero)
            columns.append(np.full(nonzero.size, t))
            values.append(row[nonzero])
        return sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                                 shape=(self.n_eq, n_time))

    def stored(self, field: str, steps: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        """Read the stored displacement or velocity at several time steps.

        Args:
            field: "displacement" [m] or "velocity" [m/s], as named under dynamic/ in data.hdf5.
            steps: time steps.

        Returns:
            Stored field, one row per step, equation ordering, in the float32 it is stored in.
        """
        stored = self.simulation.file[f"dynamic/{field}"]
        rows = np.empty((len(steps), self.n_eq), dtype=stored.dtype)
        # one read per step into the block: h5py reads a list of steps about twice as slowly, and every step is a
        # chunk of its own that is decompressed whole either way
        for k, t in enumerate(steps):
            stored.read_direct(rows, np.s_[int(t)], np.s_[k])
        return rows

    def close(self) -> None:
        """Close the data.hdf5 file."""
        self.simulation.close()


def node_values(values: npt.NDArray[np.float64], dofs: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """Take the values of one node out of the values of all equations.

    Args:
        values: displacement [m] or velocity [m/s], one row per step, equation ordering.
        dofs: equations of the x, y and z direction of the node, -1 where it is fixed.

    Returns:
        Values of the node, one row per step and one column per direction, NaN where it is fixed.
    """
    node = np.full((len(values), len(dofs)), np.nan)
    free = dofs >= 0
    node[:, free] = values[:, dofs[free]]
    return node


class ResponseError:
    """Error of the computed displacement and velocity against the stored ones, collected over the output steps.

    Both are measured over all equations, i.e. every node and direction of the mesh. The displacement and velocity
    of the node of the time history, computed and stored, are kept along the way.
    """

    def __init__(self, problem: FemProblem):
        """Start an empty record.

        Args:
            problem: run whose stored displacement and velocity are compared.
        """
        self.problem = problem
        self.errors: Dict[str, List[float]] = {key: [] for key in FIELDS}
        self.norms: Dict[str, List[float]] = {key: [] for key in FIELDS}
        self.history_steps: List[npt.NDArray[np.int64]] = []
        self.node: Dict[str, List[npt.NDArray[np.float64]]] = {
            name: [] for key in FIELDS for name in (key, f"{key}_reference")
        }

    def add(self, t: int, u: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> None:
        """Compare the displacement and velocity at time step t with the stored ones.

        Args:
            t: time step.
            u: computed displacement [m], equation ordering.
            v: computed velocity [m/s], equation ordering.
        """
        self.add_steps(np.array([t]), u[np.newaxis], v[np.newaxis])

    def add_steps(self, steps: npt.NDArray[np.int64], u: npt.NDArray[np.float64],
                  v: npt.NDArray[np.float64]) -> None:
        """Compare the displacement and velocity at several time steps with the stored ones.

        Args:
            steps: time steps.
            u: computed displacement [m], one row per step, equation ordering.
            v: computed velocity [m/s], one row per step, equation ordering.

        Raises:
            ValueError: if u or v does not have one row per step.
        """
        computed = {"u": u, "v": v}
        for key, values in computed.items():
            # a single row would broadcast against every step instead of failing
            if len(values) != len(steps):
                raise ValueError(f"{key} has {len(values)} rows for {len(steps)} time steps")
        dofs = self.problem.history_dofs
        # in blocks of about 256 MB, one field at a time, so that the stored steps are never all in memory next to
        # u and v
        block = max(1, 2**28 // (8 * self.problem.n_eq))
        for start in range(0, len(steps), block):
            block_steps = steps[start:start + block]
            self.history_steps.append(np.asarray(block_steps, dtype=np.int64))
            for key, field in FIELDS.items():
                reference = self.problem.stored(field, block_steps).astype(np.float64)
                difference = computed[key][start:start + block] - reference
                self.errors[key].extend(np.sqrt(np.einsum("ij,ij->i", difference, difference)).tolist())
                self.norms[key].extend(np.sqrt(np.einsum("ij,ij->i", reference, reference)).tolist())
                self.node[key].append(node_values(computed[key][start:start + block], dofs))
                self.node[f"{key}_reference"].append(node_values(reference, dofs))

    def history(self) -> Dict[str, npt.NDArray]:
        """Time history of the node, over the steps compared.

        Returns:
            steps: output steps.
            u: computed displacement of the node [m], one row per step and one column per direction.
            u_reference: stored displacement of the node [m], in the same layout.
            v: computed velocity of the node [m/s], in the same layout.
            v_reference: stored velocity of the node [m/s], in the same layout.
        """
        return {"steps": np.concatenate(self.history_steps),
                **{name: np.concatenate(values) for name, values in self.node.items()}}

    def summary(self) -> Dict[str, float]:
        """Error measures over the steps compared, for the displacement (_u) and the velocity (_v).

        The norms are over all equations, every node and direction of the mesh.

        Returns:
            rel_l2_u: space-time relative error, sqrt(sum_t |u - u_ref|^2 / sum_t |u_ref|^2).
            max_error_u: largest error of a step over the peak norm of the stored displacement; over the norm
                of the same step it would divide by ~0 at the start, when the soil is at rest.
            rel_l2_v: rel_l2_u for the velocity.
            max_error_v: max_error_u for the velocity.
        """
        result = {}
        for key in FIELDS:
            errors, norms = np.array(self.errors[key]), np.array(self.norms[key])
            result[f"rel_l2_{key}"] = float(np.sqrt(np.sum(errors ** 2) / max(float(np.sum(norms ** 2)), 1e-300)))
            result[f"max_error_{key}"] = float(errors.max() / max(float(norms.max()), 1e-300))
        return result


@dataclass(frozen=True)
class LinearSolve:
    """Iterative linear solver and preconditioner of the Newmark solvers, by their names on the command line."""

    # Key of LINEAR_SOLVERS.
    solver: str
    # Key of PRECONDITIONERS.
    preconditioner: str

    @property
    def columns(self) -> Dict[str, str]:
        """Names of the linear solver and of the preconditioner in summary.csv, e.g. CG and Jacobi."""
        return {"linear_solver": LINEAR_SOLVERS[self.solver][0],
                "preconditioner": PRECONDITIONERS[self.preconditioner][0]}

    @property
    def label(self) -> str:
        """Name of the pair in the methods of summary.csv, e.g. CG+Jacobi."""
        return "+".join(self.columns.values())

    def build(self, device: str) -> Tuple[LinearSolversABC, Optional[PreconditionerABC]]:
        """Make a new linear solver and preconditioner, with the default parameters of PuggleSolvers.

        Args:
            device: device of the linear solve, "cpu" or "gpu".

        Returns:
            The linear solver, and the preconditioner, None for no preconditioner.

        Raises:
            LookupError: if PuggleSolvers has no such linear solver on the device.
            LookupError: if PuggleSolvers has no such preconditioner on the device.
        """
        solver_name = LINEAR_SOLVERS[self.solver][1]
        solver_class = find_class(linear_equations_solvers, solver_name, device)
        if solver_class is None:
            raise LookupError(f"PuggleSolvers has no {class_name(solver_name, device)}")
        preconditioner_name = PRECONDITIONERS[self.preconditioner][1]
        if preconditioner_name is None:
            return solver_class(), None
        preconditioner_class = find_class(preconditioners, preconditioner_name, device)
        if preconditioner_class is None:
            raise LookupError(f"PuggleSolvers has no {class_name(preconditioner_name, device)}")
        return solver_class(), preconditioner_class()


class ConvergenceError(RuntimeError):
    """A linear solve of a Newmark solver did not converge or broke down."""


@contextmanager
def failed_step(linear_solver: LinearSolversABC) -> Iterator[None]:
    """Add the step of the failed solve to the error of a linear solve that does not converge or breaks down.

    Args:
        linear_solver: linear solver of the Newmark solver run inside the context.

    Yields:
        Nothing: the Newmark solver runs inside the context.

    Raises:
        ConvergenceError: if a linear solve does not converge or breaks down, with the step of the solve; step 0 is
            the initial acceleration.
    """
    try:
        yield
    except RuntimeError as error:
        if not any(text in str(error) for text in CONVERGENCE_ERRORS):
            raise
        # PuggleSolvers records the iterations of a solve before it checks the convergence, so the failed solve
        # is the last one recorded, and the first one is the initial acceleration
        raise ConvergenceError(f"{error} at step {len(linear_solver.iterations) - 1}") from error


def run_solver(problem: FemProblem, device: Device, linear_solve: LinearSolve) -> Dict[str, Any]:
    """Run NewmarkExplicit (NewmarkExplicitGPU on the gpu), unchanged.

    Args:
        problem: run.
        device: device of the solver.
        linear_solve: linear solver and preconditioner of the solver.

    Returns:
        Time, iterations of the linear solver and error of the run, and the time history of its node.
    """
    sim = problem.simulation
    linear_solver, preconditioner = linear_solve.build(device.name)
    solver = device.solver_class(beta=sim.beta, gamma=sim.gamma, linear_solver=linear_solver,
                                 preconditioner=preconditioner)
    solver.state.output_interval = problem.output_interval
    solver.initialise(problem.n_eq, problem.time)

    start = device.clock()
    with failed_step(linear_solver):
        solver.calculate(sim.M, sim.C, sim.K, problem.force, 0, problem.n_steps)
    elapsed = device.clock() - start

    error = ResponseError(problem)
    error.add_steps(solver.state.output_time_indices, solver.state.u, solver.state.v)

    # the first solve is the initial acceleration, with the mass matrix
    iterations = linear_solver.iterations[1:]
    return {"time_total": elapsed, "time_per_step": elapsed / problem.n_steps,
            "iterations_per_step": float(np.mean(iterations)), **error.summary(), "history": error.history()}


def run_surrogate(problem: FemProblem, device: Device, checkpoint: str) -> Dict[str, Any]:
    """Run NewmarkExplicitAI, where the model replaces the linear solve: autoregressive rollout from the initial state.

    The initial acceleration, the one linear solve left, uses Jacobi-preconditioned CG on the cpu, as on both
    devices the solver computes it on the cpu.

    Args:
        problem: run.
        device: device of the model.
        checkpoint: best.pt written by train.py.

    Returns:
        Time and error of the run, the step at which the rollout diverged (None if it did not), and the time
        history of its node. The time per step, the errors and the time history are over the steps computed. The
        time includes loading the model.
    """
    sim = problem.simulation

    start = device.clock()
    solver = NewmarkExplicitAI(checkpoint, sim, beta=sim.beta, gamma=sim.gamma, device=device.torch_device,
                               linear_solver=CGSolver(), preconditioner=JacobiPreconditioner())
    solver.state.output_interval = problem.output_interval
    solver.initialise(problem.n_eq, problem.time)
    solver.calculate(sim.M, sim.C, sim.K, problem.force, 0, problem.n_steps)
    elapsed = device.clock() - start

    steps = solver.state.output_time_indices
    if solver.diverged_at is not None:
        # the steps from the divergence on are not computed
        steps = steps[steps < solver.diverged_at]
    error = ResponseError(problem)
    error.add_steps(steps, solver.state.u[:len(steps)], solver.state.v[:len(steps)])

    steps_done = problem.n_steps if solver.diverged_at is None else solver.diverged_at - 1
    return {"time_total": elapsed, "time_per_step": elapsed / max(steps_done, 1), **error.summary(),
            "diverged_at_step": solver.diverged_at, "history": error.history()}


class PreviousIncrementGuess:
    """Initial guess of du from the acceleration increment of the previous step, which costs nothing."""

    def __init__(self, beta: float):
        """Start without a previous step.

        Args:
            beta: Newmark beta.
        """
        self.beta = beta
        self.a_previous: Optional[Array] = None

    def __call__(self, context: InitialGuess) -> Array:
        """Guess du of a step from the state at its start, as the initial_guess of NewmarkExplicit calls it.

        Args:
            context: state of the step, given by the solver: time step [s], and velocity [m/s] and acceleration
                [m/s^2] at its start.

        Returns:
            Initial guess of du [m].
        """
        dt, v, a = context.t_step, context.v, context.a
        # without a previous step the increment is zero, and the guess is the constant-acceleration predictor
        da = 0 * a if self.a_previous is None else a - self.a_previous
        self.a_previous = a
        return dt * v + 0.5 * dt ** 2 * a + self.beta * dt ** 2 * da


class TimedGuess:
    """Initial guess that adds up the time spent on it."""

    def __init__(self, guess: Callable[[InitialGuess], Array], device: Device):
        """Wrap an initial guess.

        Args:
            guess: initial guess, called as the initial_guess of NewmarkExplicit.
            device: device of the solver, whose clock waits for the queued work.
        """
        self.guess = guess
        self.device = device
        self.time = 0.0

    def __call__(self, context: InitialGuess) -> Array:
        """Compute the guess and add its time [s].

        Args:
            context: state of the step, given by the solver.

        Returns:
            Initial guess of du [m].
        """
        start = self.device.clock()
        x0 = self.guess(context)
        self.time += self.device.clock() - start
        return x0


def run_warm_start(problem: FemProblem, device: Device, checkpoint: str, guess: str,
                   linear_solve: LinearSolve) -> Dict[str, Any]:
    """Run the solver of run_solver, with the linear solver started from an initial guess of du.

    Args:
        problem: run.
        device: device of the solver and of the model.
        checkpoint: best.pt written by train.py, used by the "model" guess only.
        guess: "previous" or "model", see the module docstring.
        linear_solve: linear solver and preconditioner of the solver.

    Returns:
        Time (time_guess is the part spent on the guess, loading the model included), iterations of the linear
        solver and error of the run, and the time history of its node.
    """
    sim = problem.simulation

    start = device.clock()
    if guess == "previous":
        initial_guess = PreviousIncrementGuess(sim.beta)
    else:
        model = NewmarkModel(checkpoint, sim, beta=sim.beta, gamma=sim.gamma, device=device.torch_device)
        model.set_matrices(sim.M, sim.C, sim.K, sim.dt)
        initial_guess = NewmarkModelGuess(model)
    timed_guess = TimedGuess(initial_guess, device)
    time_load = device.clock() - start

    linear_solver, preconditioner = linear_solve.build(device.name)
    solver = device.solver_class(beta=sim.beta, gamma=sim.gamma, linear_solver=linear_solver,
                                 preconditioner=preconditioner, initial_guess=timed_guess)
    solver.state.output_interval = problem.output_interval
    solver.initialise(problem.n_eq, problem.time)

    start = device.clock()
    with failed_step(linear_solver):
        solver.calculate(sim.M, sim.C, sim.K, problem.force, 0, problem.n_steps)
    elapsed = device.clock() - start + time_load

    error = ResponseError(problem)
    error.add_steps(solver.state.output_time_indices, solver.state.u, solver.state.v)

    # the first solve is the initial acceleration, with the mass matrix
    iterations = linear_solver.iterations[1:]
    return {"time_total": elapsed, "time_per_step": elapsed / problem.n_steps,
            "time_guess": time_load + timed_guess.time, "iterations_per_step": float(np.mean(iterations)),
            **error.summary(), "history": error.history()}


@dataclass(frozen=True)
class Method:
    """A way of computing a run."""

    # Computes the method on a run.
    run: Callable[[FemProblem], Dict[str, Any]]
    # Linear solver and preconditioner of the method, None for the surrogate, which solves no linear system.
    linear_solve: Optional[LinearSolve] = None


def usable(linear_solves: List[LinearSolve], refusal: Callable[[LinearSolve], Optional[str]],
           methods: str) -> List[LinearSolve]:
    """Keep the linear solvers and preconditioners that some methods can use, and print why the others are left out.

    Args:
        linear_solves: linear solvers and preconditioners asked for.
        refusal: tells why the methods cannot use one, None if they can.
        methods: names the methods in the message.

    Returns:
        The linear solvers and preconditioners that the methods can use, in their order.
    """
    kept = []
    refused: Dict[str, List[str]] = {}
    for linear_solve in linear_solves:
        reason = refusal(linear_solve)
        if reason is None:
            kept.append(linear_solve)
        else:
            refused.setdefault(reason, []).append(linear_solve.label)
    for reason, labels in refused.items():
        print(f"left out of {methods}: {', '.join(labels)}: {reason}")
    return kept


def build_methods(args: argparse.Namespace, device: Device, kind: str,
                  linear_solves: List[LinearSolve]) -> Dict[str, Method]:
    """Name the methods to compute on every run, in their order.

    Args:
        args: command line.
        device: device of the solvers and of the model.
        kind: "gnn" or "fno", names the rows of the model.
        linear_solves: linear solvers and preconditioners of the solvers and of the warm starts.

    Returns:
        Every method, by its name in summary.csv.
    """
    methods: Dict[str, Method] = {}
    if not args.skip_surrogate:
        methods[f"{kind.upper()} surrogate"] = Method(partial(run_surrogate, device=device,
                                                              checkpoint=args.checkpoint))
    for linear_solve in linear_solves:
        if not args.skip_solver:
            methods[f"{device.solver_class.__name__} {linear_solve.label}"] = Method(
                partial(run_solver, device=device, linear_solve=linear_solve), linear_solve)
        for guess in GUESSES:
            if guess != "model" and args.skip_solver:
                continue
            label = kind if guess == "model" else guess
            methods[f"{linear_solve.label} warm start: {label}"] = Method(
                partial(run_warm_start, device=device, checkpoint=args.checkpoint, guess=guess,
                        linear_solve=linear_solve), linear_solve)
    return methods


def save_history(folder: str, problem: FemProblem, method: str, history: Dict[str, npt.NDArray]) -> None:
    """Add the time history of one method on one run to <folder>/<run>.npz.

    The file holds the time of every step [s], "time"; the node, "node" (index), "coordinates" [m] and "dofs" (its
    equations, -1 where fixed); and for every method <method>/steps, <method>/u, <method>/u_reference, <method>/v
    and <method>/v_reference, as returned by ResponseError.history. Every method keeps its own reference, as a
    diverged rollout stops early.

    Args:
        folder: folder of the time histories.
        problem: run.
        method: name of the method, as in summary.csv.
        history: time history of the method, from ResponseError.history.
    """
    path = os.path.join(folder, f"{problem.name}.npz")
    arrays: Dict[str, npt.NDArray] = {}
    if os.path.exists(path):
        with np.load(path) as previous:
            arrays = {key: previous[key] for key in previous.files}
    arrays.update({"time": problem.time, "node": np.array(problem.history_node),
                   "coordinates": problem.history_coordinates, "dofs": problem.history_dofs})
    arrays.update({f"{method}/{key}": value for key, value in history.items()})
    # written next to it and renamed, so that an interruption while writing leaves the previous file whole
    with open(path + ".tmp", "wb") as fid:
        np.savez(fid, **arrays)
    os.replace(path + ".tmp", path)


def evaluate_run(path: str, args: argparse.Namespace, device: Device, methods: Dict[str, Method],
                 max_steps: Optional[int] = None, history_folder: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """Compute one run with the given methods.

    A method that fails, e.g. out of memory on a large run, is recorded with its error and the others still run.
    A failure to read the data file, e.g. when the network drive drops, is not the method's: it ends the
    evaluation without a row, so that the method is computed again when the evaluation is started again.

    Args:
        path: the data.hdf5 file.
        args: command line.
        device: device of the solvers and of the model.
        methods: methods to compute, from build_methods.
        max_steps: compute only the first max_steps steps, all of them if None.
        history_folder: folder where the time history of every method is saved, before its row is yielded;
            not saved if None.

    Yields:
        One row per method, as soon as it is computed.

    Raises:
        OSError: if reading the data file fails.
    """
    problem = FemProblem(path, args.output_interval, max_steps)
    print(f"\n{problem.name}: {problem.n_eq} equations, {problem.n_steps} steps")
    try:
        for method, computation in methods.items():
            device.free_memory()
            try:
                result = computation.run(problem)
            except OSError:
                # h5py raises OSError when a read fails, e.g. the network drive dropped: the file is unusable from
                # here on, and recording the method as failed would keep it from being computed again
                raise
            except ConvergenceError as error:
                # an outcome of the linear solver, not a fault of the script: its message says it all
                result = {"error": str(error)}
            except Exception as error:  # noqa: BLE001
                # one method running out of memory must not end the evaluation of the other runs
                traceback.print_exc()
                result = {"error": repr(error)}
            # saved before the row is written, so that a method in summary.csv always has its time history
            history = result.pop("history", None)
            if history is not None and history_folder is not None:
                save_history(history_folder, problem, method, history)
            solve = {} if computation.linear_solve is None else computation.linear_solve.columns
            row = {"run": problem.name, "n_eq": problem.n_eq, "n_steps": problem.n_steps, "method": method, **solve,
                   "newmark_device": device.name, "ai_device": device.model_name, **result}
            print_row(row)
            yield row
    finally:
        problem.close()


def print_row(row: Dict[str, Any]) -> None:
    """Print the time, iterations of the linear solver and error of one method on one run.

    Args:
        row: result of the method.
    """
    if "error" in row:
        print(f"  {row['method']:40s} failed: {row['error']}")
        return
    line = (f"  {row['method']:40s} {row['time_total']:8.2f} s {1e3 * row['time_per_step']:8.2f} ms/step"
            f"  rel L2 u {row['rel_l2_u']:.2e}  v {row['rel_l2_v']:.2e}")
    if row.get("iterations_per_step") is not None:
        line += f"  it/step {row['iterations_per_step']:6.1f}"
    if row.get("diverged_at_step") is not None:
        line += f"  diverged at step {row['diverged_at_step']}"
    print(line)


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    """Write all rows to a csv file, empty where a method has no value.

    Args:
        rows: results of all runs and methods.
        path: csv file.
    """
    # written next to it and renamed, so that an interruption while writing leaves the previous file whole
    with open(path + ".tmp", "w", newline="") as fid:
        writer = csv.DictWriter(fid, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + ".tmp", path)


def read_previous_rows(output: str, settings: Dict[str, Any]) -> List[Dict[str, str]]:
    """Read the rows of an earlier evaluation into the same folder, to continue it.

    The settings of the evaluation are kept in settings.json next to summary.csv. Rows computed with other
    settings are not comparable, so the evaluation only continues if they are the same. The data folder is one of
    them: run i has the same name in every data set, so the rows of one data set must not pass for another's. The
    parameters of the linear solvers and preconditioners only have to agree for those in both: one added to
    PuggleSolvers since, e.g. a preconditioner on the gpu, is added to settings.json, and its rows to summary.csv.

    Args:
        output: folder of summary.csv.
        settings: settings of this evaluation.

    Returns:
        Rows of summary.csv as read, empty if there is none.

    Raises:
        SystemExit: if summary.csv exists without settings.json.
        SystemExit: if the settings differ from those of summary.csv.
    """
    summary = os.path.join(output, "summary.csv")
    settings_path = os.path.join(output, "settings.json")
    if os.path.exists(summary):
        if not os.path.exists(settings_path):
            raise SystemExit(f"{summary} has no settings.json next to it, so it cannot be continued: move it "
                             f"away or choose another --output")
        with open(settings_path) as fid:
            previous = json.load(fid)
        differences = []
        for key, value in settings.items():
            before = previous.get(key)
            if key == "linear_solvers" and isinstance(before, dict):
                differences += [f"{label} {before[label]} before, {value[label]} now"
                                for label in before.keys() & value.keys() if before[label] != value[label]]
            elif before != value:
                differences.append(f"{key} {before} before, {value} now")
        if differences:
            raise SystemExit(f"{summary} was computed with other settings ({'; '.join(differences)}): move it away "
                             f"or choose another --output")
        added = settings["linear_solvers"].keys() - previous["linear_solvers"].keys()
        if added:
            print(f"adding {', '.join(sorted(added))} to the linear solvers and preconditioners of {settings_path}")
            previous["linear_solvers"].update({label: settings["linear_solvers"][label] for label in added})
            write_settings(previous, settings_path)
        with open(summary, newline="") as fid:
            return list(csv.DictReader(fid))
    write_settings(settings, settings_path)
    return []


def write_settings(settings: Dict[str, Any], path: str) -> None:
    """Write the settings of an evaluation to settings.json.

    Args:
        settings: settings of the evaluation.
        path: settings.json file.
    """
    # written next to it and renamed, so that an interruption while writing leaves the previous file whole
    with open(path + ".tmp", "w") as fid:
        json.dump(settings, fid, indent=4)
    os.replace(path + ".tmp", path)


def read_checkpoint(checkpoint: str, paths: List[str]) -> Tuple[str, Optional[int]]:
    """Find the kind of model and the epoch of a checkpoint, and warn if it has seen some of the runs.

    Run i has the same mesh and soil in every data set, so the runs are compared by name.

    Args:
        checkpoint: best.pt written by train.py.
        paths: data.hdf5 files to evaluate.

    Returns:
        "gnn" or "fno", and the epoch of the checkpoint.
    """
    state = torch.load(checkpoint, map_location="cpu")
    names = {run_name(path) for path in paths}
    trained = len(names & set(state.get("train_runs", [])))
    validated = len(names & set(state.get("val_runs", [])))
    if trained or validated:
        print(f"warning: of the {len(names)} runs, the model was trained on {trained} and validated on "
              f"{validated} (run i has the same soil in every data set)")
    return state["model_config"]["kind"], state.get("epoch")


def main() -> None:
    """Evaluate the model of --checkpoint on every run under --data."""
    # torch's openmp threads keep spinning after every parallel region: on the cpu they take the cores of
    # the single-threaded scipy CG and slow it by about a third. The policy is read when torch is loaded,
    # so the script starts again with it set
    if "OMP_WAIT_POLICY" not in os.environ:
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "OMP_WAIT_POLICY": "PASSIVE"})

    parser = argparse.ArgumentParser(description="Compare the Newmark GNN with the scatter solver")
    parser.add_argument("--data", required=True, help="root folder with the data.hdf5 files")
    parser.add_argument("--checkpoint", required=True, help="best.pt written by train.py")
    parser.add_argument("--newmark_device", choices=("cpu", "gpu"), required=True,
                        help="device of the Newmark solvers: cpu with scipy, gpu with cupy; also of the GNN or FNO "
                             "unless --ai_device is given")
    parser.add_argument("--ai_device", choices=("cpu", "gpu"), default=None,
                        help="device of the GNN or FNO, if it differs from --newmark_device")
    parser.add_argument("--skip_surrogate", action="store_true",
                        help="leave out the surrogate rollout, which runs on --ai_device whatever --newmark_device")
    parser.add_argument("--skip_solver", action="store_true",
                        help="leave out the solvers and the warm starts from the previous increment, which do not "
                             "depend on the model, e.g. when they have been computed with another checkpoint")
    parser.add_argument("--linear_solvers", nargs="+", choices=tuple(LINEAR_SOLVERS), default=list(LINEAR_SOLVERS),
                        help="iterative linear solvers of the Newmark solvers and the warm starts (default: all)")
    parser.add_argument("--preconditioners", nargs="+", choices=tuple(PRECONDITIONERS),
                        default=list(PRECONDITIONERS),
                        help="preconditioners of the linear solvers, each one with every linear solver (default: "
                             "all); a pair that the installed PuggleSolvers lacks or refuses on the device is left "
                             "out with a message, as ssor and ilu on the gpu")
    parser.add_argument("--output", default="GNN/new_evaluation")
    parser.add_argument("--output-interval", type=int, default=1,
                        help="compare with the stored solution every N steps; the solver keeps these steps "
                             "in memory, a larger N lowers its memory on the large runs")
    parser.add_argument("--max-eq", type=int, default=None, help="skip runs with more equations")
    parser.add_argument("--max-steps", type=int, default=None, help="compute the first N steps of every run only")
    args = parser.parse_args()

    device = Device(args.newmark_device, args.ai_device)
    # a name given twice would only compute the same method twice
    asked = [LinearSolve(solver, preconditioner) for solver in dict.fromkeys(args.linear_solvers)
             for preconditioner in dict.fromkeys(args.preconditioners)]
    linear_solves = usable(asked, device.refusal, "the solvers and warm starts")
    os.makedirs(args.output, exist_ok=True)

    paths = find_simulations(args.data)

    # check maximum number of equations per run
    n_eq = {}
    for path in paths:
        with h5py.File(path, "r") as f:
            n_eq[path] = int(f.attrs["n_eq"])
    if args.max_eq is not None:
        paths = [path for path in paths if n_eq[path] <= args.max_eq]
    # if not paths:
    #     raise SystemExit(f"no data.hdf5 to evaluate under {args.data}")
    kind, epoch = read_checkpoint(args.checkpoint, paths)
    print(f"{len(paths)} runs, {kind.upper()} model, solvers on the {device.name}, model on the {device.model_name}")
    methods = build_methods(args, device, kind, linear_solves)
    if not methods:
        raise SystemExit("no method to compute: the surrogate is skipped, and no linear solver and preconditioner "
                         f"given exists on the {device.name}")
    print(f"{len(methods)} methods per run: {', '.join(methods)}")

    summary = os.path.join(args.output, "summary.csv")
    # the gpu is part of the settings, so that the times of two machines do not end up in one summary. The
    # parameters of all linear solvers and preconditioners of the device are, not only those of the ones chosen,
    # so that a later evaluation with others adds to the same summary
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    settings = {"data": os.path.abspath(args.data), "newmark_device": device.name, "ai_device": device.model_name,
                "gpu": gpu, "kind": kind, "epoch": epoch, "output_interval": args.output_interval,
                "max_steps": args.max_steps, "linear_solvers": device.solver_settings()}
    rows: List[Dict[str, Any]] = list(read_previous_rows(args.output, settings))
    done = {(row["run"], row["method"]) for row in rows}
    todo = {path: {method: computation for method, computation in methods.items()
                   if (run_name(path), method) not in done}
            for path in paths}
    todo = {path: remaining for path, remaining in todo.items() if remaining}
    if rows:
        failed = sum(1 for row in rows if row.get("error"))
        print(f"continuing {summary}: {len(rows)} rows done, of which {failed} failed (delete their lines to "
              f"compute them again); {sum(map(len, todo.values()))} to compute on {len(todo)} runs")
    if not todo:
        print("nothing left to compute")
        return

    # the first calls compile the gpu kernels and load the libraries, which would count in the first run
    print("\nwarm-up on the smallest run, not recorded")
    for _ in evaluate_run(min(paths, key=n_eq.get), args, device, methods, max_steps=5):
        pass

    # the warm-up above saves no time history, as its five steps would overwrite those of a run already done
    history_folder = os.path.join(args.output, "time_history")
    os.makedirs(history_folder, exist_ok=True)
    for path, remaining in todo.items():
        for row in evaluate_run(path, args, device, remaining, args.max_steps, history_folder):
            rows.append(row)
            # rewritten after every method, so that an interrupted evaluation keeps what is done and continues
            # from there when started again
            write_csv(rows, summary)


if __name__ == "__main__":
    main()
