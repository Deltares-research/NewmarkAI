import math
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
import torch
from tqdm import tqdm
from torch_geometric.data import Data

# CuPy is only needed for the initial guess of the GPU solvers
try:
    import cupy as cp
except ImportError:
    cp = None

from solvers.linear_equations_solvers import LinearSolversABC, SparseDirectSolverLU
from solvers.preconditioners import PreconditionerABC
from solvers.base_solver import (BaseSolverABC, Force, State, Matrix, calculate_initial_acceleration, InitialGuess,
                                 TimeIntegrationType)

from NewmarkFNO import GridBatch, NewmarkFNO
from NewmarkGNN import NewmarkGNN
from dataset import Simulation
from utils import PhysicsOperators

# model classes, by the kind stored in the checkpoint
MODELS = {"gnn": NewmarkGNN, "fno": NewmarkFNO}


class NewmarkModel:
    """
    Trained GNN or FNO that predicts the acceleration increment of one Newmark step.

    The model works on the nodes of the mesh graph, the solvers on the equations: the state is scattered onto the
    nodes before the prediction, and the prediction is gathered back onto the equations.
    """
    def __init__(self,
                 checkpoint: str,
                 simulation: Simulation,
                 beta: float = 0.25,
                 gamma: float = 0.5,
                 device: Union[str, torch.device] = "cpu"):
        """
        Constructor of the trained model.

        Args:
            checkpoint (str): Checkpoint written by train.py (best.pt or last.pt), of a GNN or an FNO
            simulation (Simulation): Run that provides the mesh graph and the static features of the model
            beta (float): Newmark numerical stability parameter (default: 0.25)
            gamma (float): Newmark numerical stability parameter (default: 0.5)
            device (Union[str, torch.device]): Torch device of the model (default: "cpu")

        Raises:
            ValueError: If the model predicts over a time stride of several steps
        """
        self.device = torch.device(device)
        self.simulation = simulation
        self.beta = beta
        self.gamma = gamma

        state = torch.load(checkpoint, map_location=self.device)
        config = state["model_config"]
        # a model trained with a time stride predicts every k-th step, not the increment of one step
        if config["kwargs"].get("multi_step", False) or state.get("time_stride", 1) != 1:
            raise ValueError(f"{checkpoint} predicts over a time stride: only single-step models give the "
                             f"acceleration increment of one step.")
        self.kind = config["kind"]

        model = MODELS[self.kind](**config["kwargs"], beta=beta, gamma=gamma)
        model.load_state_dict(state["model"])
        self.model = model.to(self.device).eval()

        # static graph of the run; the dynamic fields are set at every prediction
        self.data = Data(x_node=simulation.x_node,
                         edge_index=simulation.edge_index,
                         edge_static=simulation.edge_static,
                         dof_mask=simulation.dof_mask_t,
                         dt=torch.tensor([simulation.window], dtype=torch.float32)).to(self.device)
        self.data.num_nodes = simulation.n_nodes

        # the grid layout of the FNO is the same at every step, so it is built once
        self.grid = None
        if self.kind == "fno":
            for key, value in simulation.grid_tensors().items():
                self.data[key] = value.to(self.device)
            self.grid = GridBatch(self.data)

        self.operators = None

    def set_matrices(self, M: Matrix, C: Matrix, K: Matrix, t_step: float):
        """
        Builds the physics operators from which the model inputs are computed.

        Args:
            M (Matrix): Mass matrix
            C (Matrix): Damping matrix
            K (Matrix): Stiffness matrix
            t_step (float): Time step size

        Raises:
            ValueError: If the time step differs from the time step of the run
        """
        # the Courant numbers of the static features are those of the time step of the run
        if not np.isclose(t_step, self.simulation.window, rtol=1e-6, atol=0):
            raise ValueError(f"Time step {t_step} differs from the time step of the run {self.simulation.window}.")

        self.operators = PhysicsOperators.from_scipy(M, C, K, self.simulation.dof_index, t_step, self.beta,
                                                     self.gamma, device=self.device)

    @torch.no_grad()
    def predict_da(self, u: torch.Tensor, v: torch.Tensor, a: torch.Tensor, f: torch.Tensor,
                   f_next: torch.Tensor) -> torch.Tensor:
        """
        Predicts the acceleration increment of one time step from the state at its start.

        Args:
            u (torch.Tensor): Displacement at the start of the step, in equation ordering
            v (torch.Tensor): Velocity at the start of the step, in equation ordering
            a (torch.Tensor): Acceleration at the start of the step, in equation ordering
            f (torch.Tensor): External force at the start of the step, in equation ordering
            f_next (torch.Tensor): External force at the end of the step, in equation ordering

        Returns:
            torch.Tensor: Acceleration increment of the step (float64), in equation ordering

        Raises:
            ValueError: If the matrices have not been set
        """
        if self.operators is None:
            raise ValueError("The matrices must be set with set_matrices before a prediction.")

        operators, data = self.operators, self.data

        # state on the nodes of the graph
        nodal = [operators.scatter(x.to(torch.float64)) for x in (u, v, a, f, f_next)]

        # the predictor residual and its Jacobi steps are the physics inputs of the model, as in training
        r_pred = operators.predictor_residual(nodal[0], nodal[1], nodal[2], nodal[4])
        jacobi, jacobi_residual = operators.jacobi_inputs(r_pred)

        data.u, data.v, data.a, data.f, data.f_next = (x.float() for x in nodal)
        data.r_pred, data.jacobi, data.jacobi_residual = r_pred.float(), jacobi.float(), jacobi_residual.float()

        if self.grid is not None:
            output = self.model(data, accumulate=False, grid=self.grid)
        else:
            output = self.model(data, accumulate=False)

        # prediction back on the equations
        return operators.gather(output["da"].double()).reshape(-1)


class NewmarkModelGuess:
    """
    Initial guess of the displacement increment of each time step from the acceleration increment predicted by a
    trained model, for the ``initial_guess`` of NewmarkExplicit and NewmarkExplicitGPU.

    The displacement increment of a Newmark step is du = dt v + dt^2 / 2 a + beta dt^2 da, so a prediction of the
    acceleration increment da gives a guess of du. The iterative solver then solves to its own tolerance, so the
    guess changes only the number of iterations, not the solution.
    """
    def __init__(self, model: NewmarkModel):
        """
        Constructor of the initial guess.

        Args:
            model (NewmarkModel): Trained model, with the matrices of the solver set

        Raises:
            ValueError: If the matrices of the model have not been set
        """
        if model.operators is None:
            raise ValueError("The matrices of the model must be set with set_matrices.")
        self.model = model

    def __call__(self, context: InitialGuess):
        """
        Computes the initial guess of the displacement increment of a time step.

        Args:
            context (InitialGuess): State of the time step, given by the solver; its arrays are NumPy arrays in the
                CPU solvers and CuPy arrays in the GPU solvers

        Returns:
            Union[npt.NDArray[np.float64], cp.ndarray]: Initial guess of the displacement increment, on the CPU as
                NumPy array or on the GPU as CuPy array, like the state

        Raises:
            ValueError: If the time step of the solver differs from the time step the model is set for
        """
        t_step = self.model.operators.dt
        # the model predicts the acceleration increment of its own time step only
        if not math.isclose(context.t_step, t_step, rel_tol=1e-9):
            raise ValueError(f"Time step of the solver {context.t_step} differs from the time step of the model "
                             f"{t_step}.")

        # dlpack shares the arrays of the solver with torch, without a copy when they are on the device of the model
        state = [
            torch.from_dlpack(x).to(self.model.device)
            for x in (context.u, context.v, context.a, context.F_previous, context.F)
        ]
        da = self.model.predict_da(*state)

        if isinstance(context.u, np.ndarray):
            da = da.cpu().numpy()
        else:
            da = cp.from_dlpack(da.to(torch.device("cuda", context.u.device.id)))

        beta = self.model.operators.beta
        return t_step * context.v + 0.5 * t_step ** 2 * context.a + beta * t_step ** 2 * da


class NewmarkExplicitAI(BaseSolverABC):
    """
    Explicit Newmark Solver class, where a trained GNN or FNO replaces the linear solve of each time step.

    From the state at the start of each time step, the model predicts the acceleration increment, and the
    displacement and velocity follow from the Newmark relations. Only the initial acceleration requires a linear
    solve, which is computed on the CPU using ``linear_solver``.

    The state is kept in float64 on the device of the model: the displacement increment of a time step is small
    with respect to the displacement, and adding it in float32 would lose most of its digits over thousands of steps.
    """
    def __init__(self,
                 checkpoint: str,
                 simulation: Simulation,
                 force: Optional[Force] = None,
                 state: Optional[State] = None,
                 beta: float = 0.25,
                 gamma: float = 0.5,
                 device: Union[str, torch.device] = "cpu",
                 linear_solver: Optional[LinearSolversABC] = None,
                 preconditioner: Optional[PreconditionerABC] = None):
        """
        Constructor of the AI Explicit Newmark Solver.

        Args:
            checkpoint (str): Checkpoint written by train.py (best.pt or last.pt), of a GNN or an FNO
            simulation (Simulation): Run that provides the mesh graph and the static features of the model
            force (Optional[Force]): Force definitions (default: None)
            state (Optional[State]): Solver state (default: None)
            beta (float): Newmark numerical stability parameter (default: 0.25)
            gamma (float): Newmark numerical stability parameter (default: 0.5)
            device (Union[str, torch.device]): Torch device of the model and of the time stepping (default: "cpu")
            linear_solver (Optional[LinearSolversABC]): Linear solver used only for the initial acceleration
                computation on the CPU (default: None)
            preconditioner (Optional[PreconditionerABC]): Preconditioner for the CPU initial-acceleration solve
                (default: None)
        """
        self.beta = beta
        self.gamma = gamma
        self.device = torch.device(device)
        self.model = NewmarkModel(checkpoint, simulation, beta=beta, gamma=gamma, device=self.device)
        self.linear_solver = linear_solver if linear_solver is not None else SparseDirectSolverLU()
        self.preconditioner = preconditioner
        self.force = force if force is not None else Force()
        self.state = state if state is not None else State()
        # time index at which the displacement stopped being finite, None if it did not
        self.diverged_at = None

    @property
    def type(self) -> TimeIntegrationType:
        """
        Time integration type of the solver.

        Returns:
            TimeIntegrationType: The time integration type of the solver.
        """
        return TimeIntegrationType.DYNAMIC

    def initialise(self, number_eq: int, time: npt.NDArray[np.float64]):
        """
        Initialise the solver state.

        Args:
            number_eq (int): Number of equations
            time (npt.NDArray[np.float64]): Time array
        """
        self.state.initialise(number_eq, time)

    def calculate(self, M: Matrix, C: Matrix, K: Matrix, F: Matrix, t_start_idx: int, t_end_idx: int):
        """
        Explicit newmark integration scheme, with the acceleration increment predicted by the model.
        Incremental formulation.

        When the displacement of an output time step is not finite, the rollout has diverged: the calculation stops,
        the time index is stored in ``diverged_at`` and the output arrays of the later time steps remain zero.

        Args:
            M (Matrix): Mass matrix
            C (Matrix): Damping matrix
            K (Matrix): Stiffness matrix
            F (Matrix): External force matrix
            t_start_idx (int): time index of starting time for the stage analysis
            t_end_idx (int): time index of end time for the stage analysis
        """
        # initialize force for the stage
        self.force.initialise_stage(F)

        # validate force input
        self.force.validate_input(t_start_idx, t_end_idx, self.state.time, self.force.force_matrix)

        # update output arrays for the stage
        self.state.update_output_arrays(t_start_idx, t_end_idx)

        # calculate time step size
        t_step = (self.state.time[t_end_idx] - self.state.time[t_start_idx]) / ((t_end_idx - t_start_idx))

        # operators of the model inputs, before the conversion to csc, which would copy csr matrices
        self.model.set_matrices(M, C, K, t_step)

        # check if sparse calculation should be performed
        M, C, K = self.state.check_for_sparse(M, C, K)

        # constants for the Newmark integration
        beta = self.beta
        gamma = self.gamma

        # initial force conditions: for computation of initial acceleration
        self.force.update_rhs_at_time_step(t_start_idx)
        self.force.update_rhs_at_non_linear_iteration(t_start_idx, u=self.state.u0)
        d_force = self.force.F

        # initial conditions u, v, a
        u_cpu = self.state.u0
        v_cpu = self.state.v0
        a_cpu = calculate_initial_acceleration(M, C, K, d_force, u_cpu, v_cpu, self.linear_solver,
                                               self.preconditioner)

        output_time_idx = np.where(self.state.output_time_indices == t_start_idx)[0][0]
        t2 = output_time_idx + 1

        # add to results initial conditions
        self.state.store_step(output_time_idx, u_cpu, v_cpu, a_cpu, d_force, self.force.F)

        # transfer the state to the device of the model
        u = self.__to_device(u_cpu)
        v = self.__to_device(v_cpu)
        a = self.__to_device(a_cpu)
        K_device = self.model.operators.K

        # define progress bar
        pbar = tqdm(total=(t_end_idx - t_start_idx), unit_scale=True, unit_divisor=1000, unit="steps")

        # initialise Force from load function
        F_previous = np.copy(self.force.F)
        self.diverged_at = None

        # iterate for each time step
        for t in range(t_start_idx + 1, t_end_idx + 1):
            # update progress bar
            pbar.update(1)

            # the load functions take the displacement on the CPU
            u_current = u.cpu().numpy()

            # update force at time step
            self.force.update_rhs_at_time_step(t, u=u_current)
            _, F_next = self.force.update_force(u_current, F_previous, t)

            # acceleration increment predicted by the model, in place of the linear solve
            da = self.model.predict_da(u, v, a, self.__to_device(F_previous), self.__to_device(F_next))

            # displacement and velocity through the Newmark relations; u first, it needs v and a of the start
            u = u + v * t_step + a * (0.5 * t_step ** 2) + da * (beta * t_step ** 2)
            v = v + a * t_step + da * (gamma * t_step)
            a = a + da

            F_previous = F_next

            # add to results
            if t == self.state.output_time_indices[t2]:
                u_out = u.cpu().numpy()
                f_internal = torch.sparse.mm(K_device, u.unsqueeze(-1)).reshape(-1)
                self.state.store_step(t2, u_out, v.cpu().numpy(), a.cpu().numpy(), f_internal.cpu().numpy(),
                                      self.force.F)
                t2 += 1

                # a diverged rollout only produces non-finite values from here on
                if not np.all(np.isfinite(u_out)):
                    self.diverged_at = t
                    break

        # close the progress bar
        pbar.close()

    def __to_device(self, x: npt.NDArray[np.float64]) -> torch.Tensor:
        """
        Copies a vector to the device of the model.

        Args:
            x (npt.NDArray[np.float64]): Vector on the CPU

        Returns:
            torch.Tensor: Vector on the device of the model (float64)
        """
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)
