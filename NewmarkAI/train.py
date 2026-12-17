"""
Training loop for `NewmarkGNN` and `NewmarkFNO`.

Example
-------
    python GNN/train.py --train-data data/train data_moving/train \
        --val-data data/val data_moving/val --epochs 100 --batch-size 4 --physics-weight 1.0

    # FNO surrogate over windows in which the fastest wave crosses about 4 elements
    python GNN/train.py --model fno --stride-courant 4 --train-data ... --val-data ...

The loss combines
  * a data term on the correction of the FEM reference (da for a single step; u, v and a at the
    end of the window with a time stride), and
  * the relative dynamic-equilibrium residual at the end of the step or window, which for a single
    step is ||K_eff da + R_pred|| / ||R_pred||.

The residual term needs no labels, so for a single step it is also used as a self-supervised term on
states perturbed with noise. That is the cheapest way to make the model robust for autoregressive
rollouts: the perturbed state has no reference label, but its equilibrium residual is still exactly
computable. With a time stride the noisy state keeps the reference end state as its label, so the
model learns to return to the reference trajectory; a single step cannot, its end state is tied to
the start state by da.

A time stride (--time-stride or --stride-courant) trains a multi-step model, which can only be used
as a surrogate: there is no linear system to warm start over a window.

A stopped run is resumed with the same command plus --resume:

    python GNN/train.py <same arguments> --resume GNN/checkpoints/h100_mixed/last.pt

last.pt holds the full training state of the last finished epoch. best.pt holds only the weights:
resuming from it restarts the optimizer moments, with a short warmup of the learning rate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from NewmarkFNO import NewmarkFNO
from NewmarkGNN import NewmarkGNN, required_blocks
from dataset import (NewmarkStepDataset, NodeBudgetBatchSampler, OperatorCache, find_simulations,
                     run_name)
from utils import ops_relative_residual

MODELS = {"gnn": NewmarkGNN, "fno": NewmarkFNO}

# arguments that may change on a resume: where the run writes, the hardware and its memory budget,
# and the data folders, whose runs are compared by name instead
RESUME_FREE_ARGS = {"output", "device", "workers", "operator_cache_gb", "checkpointing", "no_tf32",
                    "stats_batches", "train_data", "val_data", "resume", "resume_warmup_steps"}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _find_all(roots: Sequence[str]) -> List[str]:
    """Find all data.hdf5 files under the folders.

    Args:
        roots: folders searched recursively.

    Returns:
        Paths of the files, sorted per folder, in the order of the folders.

    Raises:
        ValueError: if a folder holds no data.hdf5.
        ValueError: if a file is found under two of the folders.
    """
    paths: List[str] = []
    for root in roots:
        found = find_simulations(root)
        if not found:
            raise ValueError(f"no data.hdf5 found under {root}")
        paths += found
    unique = {os.path.realpath(p) for p in paths}
    if len(unique) != len(paths):
        raise ValueError(f"{len(paths) - len(unique)} data.hdf5 files are found twice, "
                         f"one of {', '.join(roots)} is inside another")
    return paths


def collect_simulations(train_roots: Sequence[str], validation_roots: Sequence[str]
                        ) -> Tuple[List[str], List[str]]:
    """Gather the training and validation runs from their folders.

    The split is by run, never by time step: the steps of one run are highly correlated. Run i of
    the moving-load runs reuses the mesh, soil and random field of the static run i, so a run name
    may not be both in the training and in the validation folders.

    Args:
        train_roots: folders with the training runs, searched recursively.
        validation_roots: folders with the validation runs, searched recursively.

    Returns:
        Paths of the training and of the validation data.hdf5 files.

    Raises:
        ValueError: if a run name is both in the training and in the validation folders.
    """
    train_paths = _find_all(train_roots)
    validation_paths = _find_all(validation_roots)
    shared = sorted({run_name(p) for p in train_paths} & {run_name(p) for p in validation_paths})
    if shared:
        raise ValueError(f"{len(shared)} runs are both in the training and in the validation "
                         f"folders, run i has the same soil in every data set: "
                         f"{', '.join(shared[:5])}{', ...' if len(shared) > 5 else ''}")
    return train_paths, validation_paths


def _same_value(a: Any, b: Any) -> bool:
    """Compare two command-line values, floats with a tolerance."""
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)
    return a == b


def check_resume_args(args: argparse.Namespace, saved: Dict[str, Any], parser: argparse.ArgumentParser) -> None:
    """Check that a resumed run trains the same model on the same data and schedule as its checkpoint.

    Args:
        args: command line of the resumed run.
        saved: command line stored in the checkpoint. An argument it lacks was added to train.py after
            the checkpointed run was started, it is compared with its default.
        parser: parser of the command line, gives the defaults.

    Raises:
        ValueError: if an argument outside RESUME_FREE_ARGS differs from the checkpoint.
    """
    mismatches = [f"--{key.replace('_', '-')} {value!r}, checkpoint {saved.get(key, parser.get_default(key))!r}"
                  for key, value in sorted(vars(args).items())
                  if key not in RESUME_FREE_ARGS
                  and not _same_value(value, saved.get(key, parser.get_default(key)))]
    if mismatches:
        raise ValueError(f"the command line differs from that of {args.resume}: {'; '.join(mismatches)}")


def restore_history(checkpoint_path: str, epoch: int) -> List[Dict[str, float]]:
    """Read the history of a checkpointed run up to and including the epoch of its checkpoint.

    Args:
        checkpoint_path: checkpoint, its history.json is in the same folder.
        epoch: epoch of the checkpoint.

    Returns:
        The records of epochs 0 to `epoch`.

    Raises:
        FileNotFoundError: if there is no history.json next to the checkpoint.
        ValueError: if the history does not hold every epoch from 0 to `epoch`.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "history.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found, the history of the run is needed to resume it")
    with open(path) as fid:
        history = json.load(fid)
    kept = [record for record in history if record["epoch"] <= epoch]
    if [record["epoch"] for record in kept] != list(range(epoch + 1)):
        raise ValueError(f"{path} does not hold every epoch from 0 to {epoch}, the epoch of {checkpoint_path}")
    if len(kept) < len(history):
        # best.pt can be older than the last epoch, the epochs after it are trained again
        print(f"the {len(history) - len(kept)} epochs after epoch {epoch} are dropped from the history")
    return kept


def save_atomic(obj: Any, path: str) -> None:
    """Save with torch.save through a temporary file, so that a job killed while saving keeps the old file."""
    temporary = f"{path}.tmp"
    torch.save(obj, temporary)
    os.replace(temporary, path)


def write_json_atomic(obj: Any, path: str) -> None:
    """Write json through a temporary file, so that a job killed while writing keeps the old file."""
    temporary = f"{path}.tmp"
    with open(temporary, "w") as fid:
        json.dump(obj, fid, indent=2)
    os.replace(temporary, path)


def perturb(batch, operators: Optional[List], noise_std: float, keep_targets: bool = False) -> None:
    """Add scaled noise to the state and recompute the physics inputs in place.

    The noise is proportional to the per-graph RMS of the field, so it is meaningful for
    every simulation regardless of the load amplitude.

    Args:
        batch: batch, changed in place.
        operators: operators of every graph of the batch, None without physics features.
        noise_std: standard deviation of the noise relative to the RMS of the field.
        keep_targets: take the noise off the target increments, so that the label is still the
            reference end state (time stride only).
    """
    for i in range(int(batch.num_graphs)):
        sel = batch.batch == i
        mask = batch.dof_mask[sel]
        for name in ("u", "v", "a"):
            field = getattr(batch, name)
            scale = field[sel].pow(2).mean().sqrt()
            # prescribed dofs stay at zero, otherwise the edge features see a moving support
            noise = noise_std * scale * torch.randn_like(field[sel]) * mask
            field[sel] += noise
            if keep_targets:
                getattr(batch, f"target_d{name}")[sel] -= noise

        if operators is None:
            continue
        ops = operators[i]
        r_pred = ops.predictor_residual(batch.u[sel].double(), batch.v[sel].double(),
                                        batch.a[sel].double(), batch.f_next[sel].double())
        jacobi, jacobi_residual = ops.jacobi_inputs(r_pred)
        batch.r_pred[sel] = r_pred.float()
        batch.jacobi[sel] = jacobi.float()
        batch.jacobi_residual[sel] = jacobi_residual.float()


@torch.no_grad()
def fit_normalizers(model: nn.Module, loader: DataLoader, device: str,
                    max_batches: Optional[int] = None) -> None:
    """Accumulate the feature and target statistics without training, then freeze them.

    Statistics that keep moving during training shift the inputs under the optimiser.
    """
    model.train()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = batch.to(device)
        out = model(batch, accumulate=True)
        model.data_loss(out, batch, accumulate=True)
    model.freeze_normalizers()


# --------------------------------------------------------------------------------------
# train / validate
# --------------------------------------------------------------------------------------
def run_epoch(model: nn.Module, loader: DataLoader, cache: Optional[OperatorCache],
              optimizer: Optional[torch.optim.Optimizer], device: str,
              physics_weight: float, data_weight: float = 1.0,
              noise_std: float = 0.0, noise_probability: float = 0.0,
              grad_clip: float = 1.0, accumulate_stats: bool = True,
              warmup_steps: int = 0) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    multi_step = model.formulation.multi_step
    # the learning rate of the epoch, the warmup scales it and it is restored before the scheduler steps
    base_lrs = [group["lr"] for group in optimizer.param_groups] if training else []
    step = 0

    totals = {"loss": 0.0, "data": 0.0, "physics": 0.0, "n": 0}
    for batch in loader:
        batch = batch.to(device)
        operators = cache.for_batch(batch) if cache is not None else None

        noisy = training and noise_std > 0 and random.random() < noise_probability
        if noisy:
            perturb(batch, operators, noise_std, keep_targets=multi_step)

        with torch.set_grad_enabled(training):
            out = model(batch, accumulate=accumulate_stats and training)

            # a perturbed state has no reference label for a single step, only the residual is still
            # valid; over a window the label is still the reference end state
            data_term = (torch.zeros((), device=device) if noisy and not multi_step
                         else model.data_loss(out, batch, accumulate=accumulate_stats and training))
            physics_term = (model.physics_loss(out, batch, operators)
                            if physics_weight > 0 and operators is not None
                            else torch.zeros((), device=device))
            loss = data_weight * data_term + physics_weight * physics_term

        if training:
            if step < warmup_steps:
                for group, lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = lr * (step + 1) / warmup_steps
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            step += 1

        n = int(batch.num_graphs)
        totals["loss"] += float(loss.detach()) * n
        totals["data"] += float(data_term.detach()) * n
        totals["physics"] += float(physics_term.detach()) * n
        totals["n"] += n

    for group, lr in zip(optimizer.param_groups if training else [], base_lrs):
        group["lr"] = lr
    n = max(totals.pop("n"), 1)
    return {key: value / n for key, value in totals.items()}


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, cache: Optional[OperatorCache],
             device: str, with_jacobi: bool = True, kind: str = "gnn") -> Dict[str, float]:
    """Reports the relative residual, which is the metric of the preconditioner use case.

    The residual of the Jacobi step does not depend on the model, so it is only computed with
    `with_jacobi`. With a time stride it is the residual of the Jacobi step of one Newmark step of
    the window's size. The relative errors of da and du need no operators.

    Args:
        model: model to validate.
        loader: validation batches.
        cache: operators, None without physics features.
        device: torch device.
        with_jacobi: also compute the residual of the Jacobi step.
        kind: "gnn" or "fno", names the residual of the model, residual_<kind>.

    Returns:
        Metrics averaged over the graphs.
    """
    model.eval()
    residual_key = f"residual_{kind}"
    totals = {"data": 0.0, residual_key: 0.0, "da_rel_error": 0.0, "du_rel_error": 0.0, "n": 0}
    if with_jacobi:
        totals["residual_jacobi"] = 0.0

    for batch in loader:
        batch = batch.to(device)
        operators = cache.for_batch(batch) if cache is not None else None
        out = model(batch, accumulate=False)
        totals["data"] += float(model.data_loss(out, batch, accumulate=False)) * batch.num_graphs

        if operators is not None:
            totals[residual_key] += sum(model.relative_residuals(out, batch, operators))
            if with_jacobi:
                for i, ops in enumerate(operators):
                    sel = batch.batch == i
                    totals["residual_jacobi"] += float(
                        ops_relative_residual(ops, batch.jacobi[sel], batch.r_pred[sel]))
        du = out["u_next"] - batch.u
        for i in range(int(batch.num_graphs)):
            sel = batch.batch == i
            error = (out["da"][sel] - batch.target_da[sel]).norm()
            totals["da_rel_error"] += float(error / batch.target_da[sel].norm().clamp(min=1e-30))
            error = (du[sel] - batch.target_du[sel]).norm()
            totals["du_rel_error"] += float(error / batch.target_du[sel].norm().clamp(min=1e-30))
        totals["n"] += int(batch.num_graphs)

    n = max(totals.pop("n"), 1)
    return {key: value / n for key, value in totals.items()}


def build_model(args: argparse.Namespace, dataset: NewmarkStepDataset) -> Tuple[nn.Module, Dict[str, Any]]:
    """Create the model of the command line.

    Args:
        args: command line.
        dataset: training data, gives the feature sizes and the Newmark parameters.

    Returns:
        The model and its configuration, from which evaluate.py rebuilds it: kind and the keyword
        arguments of its class, without beta and gamma, which come from the run.
    """
    common = {"n_dim": dataset.n_dim, "use_physics_features": not args.no_physics_features,
              "multi_step": is_multi_step(args)}
    if args.model == "gnn":
        kwargs = {"node_static_dim": dataset.node_static_dim, "edge_static_dim": dataset.edge_static_dim,
                  "hidden": args.hidden, "n_blocks": args.blocks, **common}
        # recomputation only matters for training, it is not part of the configuration
        extra = {"checkpoint_blocks": args.checkpointing}
    else:
        kwargs = {"node_static_dim": dataset.node_static_dim, "width": args.width, "modes": args.modes,
                  "n_layers": args.fno_layers, "local_kernel": args.local_kernel, "padding": args.padding,
                  **common}
        extra = {}
    simulation = dataset.simulations[0]
    model = MODELS[args.model](**kwargs, **extra, beta=simulation.beta, gamma=simulation.gamma)
    return model, {"kind": args.model, "kwargs": kwargs}


def is_multi_step(args: argparse.Namespace) -> bool:
    """Check whether the command line trains a model over a time stride.

    Args:
        args: command line.

    Returns:
        True for --multi-step, a --time-stride above 1 or --stride-courant.
    """
    return args.multi_step or args.time_stride > 1 or args.stride_courant is not None


def check_receptive_field(args: argparse.Namespace, dataset: NewmarkStepDataset) -> None:
    """Warn when a GNN sees less far than a wave travels in one prediction.

    Args:
        args: command line.
        dataset: training data.
    """
    if args.model != "gnn" or not is_multi_step(args):
        return
    widest = max(dataset.simulations, key=lambda simulation: simulation.window_courant)
    needed = required_blocks(widest.window_courant, dataset.n_dim)
    if args.blocks < needed:
        print(f"warning: in {run_name(widest.path)} a wave crosses {widest.window_courant:.1f} elements per "
              f"prediction (time stride {widest.time_stride}), {needed} message-passing blocks see that far "
              f"along a diagonal, --blocks is {args.blocks}; use more blocks, a smaller stride or the FNO")


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Newmark GNN or FNO surrogate")
    parser.add_argument("--train-data", nargs="+", required=True,
                        help="folders with the training runs (data.hdf5), searched recursively")
    parser.add_argument("--val-data", nargs="+", required=True,
                        help="folders with the validation runs, they select best.pt")
    parser.add_argument("--output", default="GNN/checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-nodes", type=int, default=None,
                        help="fill every batch up to N nodes instead of --batch-size graphs, a "
                             "larger graph gets a batch of its own; the training samples are drawn "
                             "in groups of simulations whose operators fit in --operator-cache-gb")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-final", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--model", choices=tuple(MODELS), default="gnn",
                        help="gnn: MeshGraphNet on the mesh graph; fno: Fourier neural operator on the "
                             "structured grid of the brick meshes")
    parser.add_argument("--hidden", type=int, default=128, help="gnn: width of the MLPs")
    parser.add_argument("--blocks", type=int, default=10, help="gnn: message-passing blocks")
    parser.add_argument("--width", type=int, default=32, help="fno: channels of the Fourier layers")
    parser.add_argument("--modes", type=int, default=8, help="fno: Fourier modes per axis and sign")
    parser.add_argument("--fno-layers", type=int, default=4, help="fno: Fourier layers")
    parser.add_argument("--local-kernel", type=int, default=3,
                        help="fno: cells per axis of the local convolution of every layer, 1 for the "
                             "plain FNO")
    parser.add_argument("--padding", type=int, default=4,
                        help="fno: cells of zeros at the far end of every axis, the solution is not "
                             "periodic")
    parser.add_argument("--stride", type=int, default=1,
                        help="keep one start step out of N (not the time stride of a sample)")
    parser.add_argument("--time-stride", type=int, default=1,
                        help="solver steps per prediction; above 1 trains a multi-step surrogate")
    parser.add_argument("--stride-courant", type=float, default=None,
                        help="time stride of every run such that the fastest wave crosses about this "
                             "many of the smallest elements per prediction, overrides --time-stride; "
                             "the time step differs by an order of magnitude between runs")
    parser.add_argument("--multi-step", action="store_true",
                        help="predict u, v and a independently even with a time stride of 1, implied "
                             "by --time-stride above 1 and by --stride-courant")
    parser.add_argument("--steps-per-simulation", type=int, default=None,
                        help="keep at most N evenly spaced steps per simulation, so that runs "
                             "with a small time step do not dominate")
    parser.add_argument("--val-steps-per-simulation", type=int, default=None,
                        help="--steps-per-simulation of the validation runs, the same if not set; "
                             "fewer make the validation of every epoch cheaper")
    parser.add_argument("--physics-weight", type=float, default=1.0)
    parser.add_argument("--physics-warmup", type=int, default=5,
                        help="epochs before the physics term is switched on")
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--noise-probability", type=float, default=0.25)
    parser.add_argument("--max-train-simulations", type=int, default=None,
                        help="train on N training simulations drawn with --seed only, the "
                             "subsets of increasing N are nested (learning curves)")
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--stats-batches", type=int, default=500,
                        help="batches used to fit the normalisation statistics")
    parser.add_argument("--operator-cache-gb", type=float, default=8.0,
                        help="device memory for the cached operators [GB], shared by training "
                             "and validation")
    parser.add_argument("--checkpointing", action="store_true",
                        help="gnn: recompute the message-passing blocks in the backward pass, needed "
                             "for the largest meshes")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-tf32", action="store_true",
                        help="full float32 matrix products in the network instead of TensorFloat32; "
                             "the physics operators are float64 either way")
    parser.add_argument("--no-physics-features", action="store_true",
                        help="pure data-driven surrogate, the matrices are never used")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", default=None,
                        help="checkpoint of a stopped run to continue, last.pt (full state) or best.pt "
                             "(weights only); the other arguments must be those of the stopped run")
    parser.add_argument("--resume-warmup-steps", type=int, default=100,
                        help="optimizer steps over which the learning rate is ramped up when the checkpoint "
                             "has no optimizer state")
    return parser


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if args.time_stride < 1:
        parser.error(f"--time-stride must be at least 1, got {args.time_stride}")
    if args.stride_courant is not None and args.stride_courant <= 0:
        parser.error(f"--stride-courant must be positive, got {args.stride_courant}")
    if args.resume_warmup_steps < 0:
        parser.error(f"--resume-warmup-steps must not be negative, got {args.resume_warmup_steps}")
    return args


def main() -> None:
    parser = build_parser()
    args = parse_args(parser)
    resume: Optional[Dict[str, Any]] = None
    if args.resume is not None:
        # the checkpoint is our own and holds the command line, not only tensors
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        check_resume_args(args, resume["args"], parser)
    set_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    if not args.no_tf32:
        # the mlps are most of the gpu time, tf32 runs their float32 matmuls on the tensor cores
        torch.set_float32_matmul_precision("high")

    train_paths, validation_paths = collect_simulations(args.train_data, args.val_data)
    if args.max_train_simulations is not None:
        # the folders are concatenated, a plain slice would take the first data set only
        random.Random(args.seed).shuffle(train_paths)
        train_paths = train_paths[:args.max_train_simulations]
    print(f"{len(train_paths)} training and {len(validation_paths)} validation simulations")

    use_physics = not args.no_physics_features
    common = dict(stride=args.stride, use_physics_features=use_physics,
                  max_nodes=args.max_nodes, steps_per_simulation=args.steps_per_simulation,
                  time_stride=args.time_stride, stride_courant=args.stride_courant,
                  with_grid=args.model == "fno")
    train_set = NewmarkStepDataset(train_paths, **common)
    validation_steps = (args.steps_per_simulation if args.val_steps_per_simulation is None
                        else args.val_steps_per_simulation)
    validation_set = NewmarkStepDataset(validation_paths,
                                        **{**common, "steps_per_simulation": validation_steps})
    print(f"{len(train_set)} training and {len(validation_set)} validation steps")
    strides = [simulation.time_stride for simulation in train_set.simulations]
    if is_multi_step(args):
        print(f"time stride {min(strides)} to {max(strides)} solver steps (median {int(np.median(strides))})")
    check_receptive_field(args, train_set)

    cache_bytes = args.operator_cache_gb * 1e9
    if args.batch_nodes is None:
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.workers, drop_last=True)
        stats_loader = train_loader
        validation_loader = DataLoader(validation_set, batch_size=args.batch_size,
                                       shuffle=False, num_workers=args.workers)
    else:
        # a random order reloads the operators of most simulations for every batch, in groups
        # that fit in the cache they are loaded once per epoch
        train_loader = DataLoader(train_set, num_workers=args.workers,
                                  batch_sampler=NodeBudgetBatchSampler(
                                      train_set.sample_nodes(), args.batch_nodes, seed=args.seed,
                                      simulations=train_set.sample_simulations(),
                                      simulation_bytes=train_set.operator_nbytes(),
                                      max_group_bytes=cache_bytes if use_physics else None))
        # the normalisation statistics need no operators, a fully random order sees more runs
        stats_loader = DataLoader(train_set, num_workers=args.workers,
                                  batch_sampler=NodeBudgetBatchSampler(
                                      train_set.sample_nodes(), args.batch_nodes, seed=args.seed))
        # in dataset order, the operators of every simulation are loaded once
        validation_loader = DataLoader(validation_set, num_workers=args.workers,
                                       batch_sampler=NodeBudgetBatchSampler(
                                           validation_set.sample_nodes(), args.batch_nodes,
                                           shuffle=False))
    print(f"{len(train_loader)} training and {len(validation_loader)} validation batches")

    model, model_config = build_model(args, train_set)
    model = model.to(args.device)
    multi_step = model.formulation.multi_step
    # a complex parameter of the FNO counts twice, it holds two numbers
    n_parameters = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    print(f"{args.model}, {'multi-step' if multi_step else 'single step'}, {n_parameters:,} parameters")

    train_cache = OperatorCache(train_set, args.device, cache_bytes) if use_physics else None
    validation_cache = (OperatorCache(validation_set, args.device, cache_bytes)
                        if use_physics else None)
    on_gpu = torch.device(args.device).type == "cuda"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    decay = (args.lr_final / args.lr) ** (1.0 / max(args.epochs - 1, 1))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay)

    # in the checkpoint, so that evaluate.py can refuse a test run the model has already seen
    seen_runs = {"train_runs": sorted(run_name(s.path) for s in train_set.simulations),
                 "val_runs": sorted(run_name(s.path) for s in validation_set.simulations)}

    residual_key = f"residual_{args.model}"
    # over a window the residual does not determine the state, only the data term does
    score_key = residual_key if use_physics and not multi_step else "data"

    history: List[Dict[str, float]] = []
    best = float("inf")
    # the validation set and its order are fixed, so the Jacobi residual is the same every epoch
    jacobi_residual: Optional[float] = None
    start_epoch = 0
    warmup_steps = 0
    if resume is None:
        fit_normalizers(model, stats_loader, args.device, args.stats_batches)
    else:
        for key in ("train_runs", "val_runs"):
            if resume.get(key, seen_runs[key]) != seen_runs[key]:
                raise ValueError(f"the {key.replace('_', ' ')} differ from those of {args.resume}: "
                                 f"{len(seen_runs[key])} found, {len(resume[key])} in the checkpoint, "
                                 f"{len(set(seen_runs[key]) ^ set(resume[key]))} in only one of the two")
        model.load_state_dict(resume["model"])
        # the statistics are buffers of the state_dict, that they are frozen is not
        model.freeze_normalizers()
        start_epoch = int(resume["epoch"]) + 1
        history = restore_history(args.resume, start_epoch - 1)
        if "optimizer" in resume:
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            best = float(resume["best"])
        else:
            # without its moments adam takes full-size steps at first, so the learning rate is ramped up
            warmup_steps = args.resume_warmup_steps
            with warnings.catch_warnings():
                # no optimizer step has been taken yet, these steps only advance the schedule
                warnings.simplefilter("ignore", UserWarning)
                for _ in range(start_epoch):
                    scheduler.step()
            best = min(record[f"val_{score_key}"] for record in history)
        lr = scheduler.get_last_lr()[0]
        if not math.isclose(lr, history[-1]["lr"], rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"the learning rate of epoch {start_epoch} is {lr:.6e}, the history of "
                             f"{args.resume} has {history[-1]['lr']:.6e}")
        if use_physics:
            jacobi_residual = history[-1].get("val_residual_jacobi")
        if args.batch_nodes is not None:
            # the batch order of epoch e is seeded by (seed, e), continue it where the run stopped
            train_loader.batch_sampler.epoch = start_epoch
        print(f"resuming {args.resume} at epoch {start_epoch}: best val {score_key} {best:.3e}, lr {lr:.3e}, "
              + ("optimizer state restored" if "optimizer" in resume
                 else f"no optimizer state, learning rate warmup over {warmup_steps} steps"))

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        if on_gpu:
            torch.cuda.reset_peak_memory_stats(args.device)
        physics_weight = args.physics_weight if epoch >= args.physics_warmup else 0.0
        train_metrics = run_epoch(model, train_loader, train_cache, optimizer, args.device,
                                  physics_weight=physics_weight,
                                  noise_std=args.noise_std if epoch >= args.physics_warmup else 0.0,
                                  noise_probability=args.noise_probability,
                                  accumulate_stats=False,
                                  warmup_steps=warmup_steps if epoch == start_epoch else 0)
        # one cache at a time holds the device memory, so both can use the whole budget
        if train_cache is not None:
            train_cache.clear()
        validation_metrics = validate(model, validation_loader, validation_cache, args.device,
                                      with_jacobi=use_physics and jacobi_residual is None,
                                      kind=args.model)
        if validation_cache is not None:
            validation_cache.clear()
        if use_physics:
            jacobi_residual = validation_metrics.setdefault("residual_jacobi", jacobi_residual)
        scheduler.step()

        record = {"epoch": epoch, "lr": scheduler.get_last_lr()[0],
                  "time": time.time() - started,
                  **{f"train_{k}": v for k, v in train_metrics.items()},
                  **{f"val_{k}": v for k, v in validation_metrics.items()}}
        if on_gpu:
            # what --batch-nodes and --operator-cache-gb are tuned on
            record["max_memory_gb"] = torch.cuda.max_memory_allocated(args.device) / 1e9
        history.append(record)
        print(f"epoch {epoch:3d}  train {train_metrics['loss']:.3e}  "
              f"val data {validation_metrics['data']:.3e}  "
              + (f"residual {args.model} {validation_metrics[residual_key]:.3e} "
                 f"(jacobi {validation_metrics['residual_jacobi']:.3e})  " if use_physics else "")
              + f"du error {validation_metrics['du_rel_error']:.3e}  "
              f"{record['time']:.1f}s"
              + (f"  {record['max_memory_gb']:.1f} GB" if on_gpu else ""))

        # the history first: a checkpoint is only resumed when its epoch is in the history
        write_json_atomic(history, os.path.join(args.output, "history.json"))

        state = {"model": model.state_dict(),
                 "model_config": model_config,
                 "args": vars(args),
                 "node_static_dim": train_set.node_static_dim,
                 "edge_static_dim": train_set.edge_static_dim,
                 "n_dim": train_set.n_dim,
                 # evaluate.py rebuilds the time stride of every test run from these
                 "time_stride": args.time_stride,
                 "stride_courant": args.stride_courant,
                 "epoch": epoch,
                 **seen_runs}
        score = validation_metrics[score_key]
        if score < best:
            best = score
            save_atomic(state, os.path.join(args.output, "best.pt"))
        # the full training state of the last epoch, so that a stopped run keeps its optimizer moments
        save_atomic({**state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "best": best},
                    os.path.join(args.output, "last.pt"))

    train_set.close()
    validation_set.close()


if __name__ == "__main__":
    main()
