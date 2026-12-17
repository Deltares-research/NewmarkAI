import csv
import json
import os
import pickle
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

# names of the models and devices in the figures
MODEL_NAMES = {"mixed": "GNN", "fno": "FNO"}
DEVICE_NAMES = {"cpu": "CPU", "gpu": "GPU"}

# order of the linear solvers and preconditioners in the figures, as evaluate.py runs them; others go last
SOLVERS = ["CG", "GMRES", "BiCGSTAB"]
PRECONDITIONERS = ["none", "Jacobi", "SSOR", "ILU"]

# the ways of computing a run, in the order of the figures: the Newmark solver with its linear solver started from
# zero, the same warm started from the previous increment or from the model, and the surrogate
KINDS = ["newmark", "previous", "model", "surrogate"]
# okabe-ito colours, which stay apart under red/green colour blindness (the default C1 and C2 merge under
# protanopia); blues for the runs without the model, oranges for those with it
KIND_COLOURS = {"newmark": "#0072B2", "previous": "#56B4E9", "model": "#E69F00", "surrogate": "#D55E00"}
DEVICE_STYLES = {"cpu": "o-", "gpu": "s--"}

# methods in the time history plots, as (model, method); the reference is the one stored in data.hdf5
TIME_HISTORY_METHODS = [("mixed", "NewmarkExplicitGPU CG+Jacobi (gpu)"),
                        ("mixed", "GNN surrogate (gpu)"),
                        ("fno", "FNO surrogate (gpu)")]
DIRECTIONS = ["x", "y", "z"]

# quantities that can be plotted: the letter of their keys in summary.csv and the time histories, and their unit
QUANTITIES = {"displacement": ("u", "m"), "velocity": ("v", "m/s")}

# limits of a y axis as (bottom, top); None fits them to the data as before, and an end left None keeps the fitted
# one, e.g. (None, 1e-1) to set only the top
YLim = Optional[Tuple[Optional[float], Optional[float]]]

# plot_data, per row: the mean max. error of each quantity, relative to the peak of its reference [-], the mean time
# per step [s] and the mean iterations per step [-]; the same for every model and loading
DATA_YLIMS: Dict[str, YLim] = {"max_error_u": None, "max_error_v": None, "time_per_step": None,
                               "iterations_per_step": None}
# plot_data_size, the time per step [s]
SIZE_YLIM: YLim = None
# plot_solvers_size, the time per step [s], the same for every guess
SOLVERS_SIZE_YLIM: YLim = None
# plot_time_history, per quantity and direction, the displacement [m] and the velocity [m/s]; the same for every run
TIME_HISTORY_YLIMS: Dict[str, Dict[str, YLim]] = {"displacement": {"x": None, "y": None, "z": None},
                                                  "velocity": {"x": None, "y": None, "z": None}}

# values of the non_converged argument of the plot functions: True keeps every surrogate rollout, False leaves out
# those that diverged, "no_blowups" also those that blew up without diverging, "courant" every run with a Courant
# number above the limit, for every method; with the note of each in the titles
NON_CONVERGED = (True, False, "no_blowups", "courant")
NON_CONVERGED_TITLES = {False: ", diverged rollouts left out",
                        "no_blowups": ", diverged and blown-up rollouts left out",
                        "courant": ", runs with a Courant number above {courant_limit:g} left out"}

# largest max_error_u of a rollout kept by non_converged="no_blowups", relative to the peak norm of the reference
# displacement [-]; the same limit as the stability count of the earlier H100 evaluations
BLOWUP_LIMIT = 0.1

# default largest Courant number [-] of a run kept by non_converged="courant"; the GNN of the earlier H100 evaluations
# had no unstable rollout below 0.47
COURANT_LIMIT = 0.5

# column of the Courant number of the time step in graph/edge_attr of data.hdf5, after the relative position: length,
# log10 E, nu, log10 rho, Courant number
COURANT_COLUMN = 4

# the cluster's project drive, where settings.json names the data, and where it is mounted on this machine
DATA_MOUNTS = {"/p/": "/mnt/p/"}

# method names of summary.csv, with the device that main appends, e.g. "NewmarkExplicit CG+Jacobi (cpu)",
# "GMRES+ILU warm start: previous (cpu)", "BiCGSTAB+none warm start: fno (gpu)" and "GNN surrogate (gpu)"
NEWMARK_PATTERN = re.compile(r"^NewmarkExplicit(?:GPU)? (?P<pair>\S+) \((?P<device>cpu|gpu)\)$")
WARM_START_PATTERN = re.compile(r"^(?P<pair>\S+) warm start: (?P<guess>\w+) \((?P<device>cpu|gpu)\)$")
SURROGATE_PATTERN = re.compile(r"^(?P<model>\w+) surrogate \((?P<device>cpu|gpu)\)$")


@dataclass(frozen=True)
class Method:
    """A method of summary.csv, taken apart."""

    # "newmark", "previous", "model" or "surrogate", see KINDS.
    kind: str
    # Linear solver and preconditioner, e.g. "CG+Jacobi"; None for a surrogate.
    pair: Optional[str]
    # Device of the Newmark solver, or of the surrogate.
    device: str
    # Name of the model of a model warm start or of a surrogate, e.g. "GNN"; None otherwise.
    model: Optional[str] = None

    @property
    def label(self) -> str:
        """Short name of the method in the figures."""
        device = DEVICE_NAMES[self.device]
        if self.kind == "newmark":
            return f"Newmark {self.pair} {device}"
        if self.kind == "previous":
            return f"{self.pair} prev. {device}"
        if self.kind == "model":
            return f"{self.pair} {self.model} guess {device}"
        return f"{self.model}"


@dataclass(frozen=True)
class Guess:
    """An initial guess of the linear solver in plot_solvers_size."""

    # Kind of the methods with this guess, see KINDS.
    kind: str
    # Name of the model of a model guess, e.g. "GNN"; None otherwise.
    model: Optional[str]
    # End of the figure title after "Newmark solvers".
    title: str
    # Label of a line, with the linear solver and preconditioner as {pair}.
    label: str


# initial guesses of the linear solver: zero (the Newmark solver without warm start), the previous increment and the
# prediction of the GNN or the FNO
GUESSES = {"zero": Guess("newmark", None, "from zero", "{pair}"),
           "previous": Guess("previous", None, "from the previous increment", "{pair} + prev."),
           "gnn": Guess("model", "GNN", "from the GNN guess", "{pair} + GNN"),
           "fno": Guess("model", "FNO", "from the FNO guess", "{pair} + FNO")}


def parse_method(method: str) -> Method:
    """Take apart the name of a method.

    Args:
        method: name in summary.csv followed by the device in brackets, e.g. "NewmarkExplicit CG+Jacobi (cpu)".

    Returns:
        The kind, linear solver and preconditioner, device and model of the method.

    Raises:
        ValueError: if the name is not one that evaluate.py writes since the linear solver comparison.
    """
    match = NEWMARK_PATTERN.match(method)
    if match:
        return Method("newmark", match["pair"], match["device"])
    match = WARM_START_PATTERN.match(method)
    if match:
        if match["guess"] == "previous":
            return Method("previous", match["pair"], match["device"])
        return Method("model", match["pair"], match["device"], match["guess"].upper())
    match = SURROGATE_PATTERN.match(method)
    if match:
        return Method("surrogate", None, match["device"], match["model"].upper())
    raise ValueError(f"unknown method {method!r}: summary.csv was not written by an evaluate.py with the linear "
                     f"solver comparison")


def pair_order(pair: str) -> Tuple[int, int, str]:
    """Sort key of a linear solver and preconditioner, in the order of SOLVERS and PRECONDITIONERS."""
    solver, _, preconditioner = pair.partition("+")
    return (SOLVERS.index(solver) if solver in SOLVERS else len(SOLVERS),
            PRECONDITIONERS.index(preconditioner) if preconditioner in PRECONDITIONERS else len(PRECONDITIONERS),
            pair)


def method_order(method: str) -> Tuple[int, int]:
    """Sort key of a method in a legend: by kind, then by device."""
    parsed = parse_method(method)
    return KINDS.index(parsed.kind), list(DEVICE_NAMES).index(parsed.device)


def check_quantity(quantity: str) -> Tuple[str, str]:
    """Look up a quantity that can be plotted.

    Args:
        quantity: "displacement" or "velocity".

    Returns:
        The letter of its keys in summary.csv and the time histories, and its unit.

    Raises:
        ValueError: if the quantity is not one of QUANTITIES.
    """
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {list(QUANTITIES)}, not {quantity!r}")
    return QUANTITIES[quantity]


def to_value(value: str) -> Any:
    """Convert a field of summary.csv: a number, None if empty, else the text."""
    # empty fields (no time_guess, no iterations, no divergence, no error) become None
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def local_data_dir(folder: str) -> Optional[str]:
    """Find the data of an evaluation on this machine.

    Args:
        folder: evaluation, with the settings.json of evaluate.py.

    Returns:
        The folder of the runs that settings.json names, at that path or under DATA_MOUNTS; None if it is at neither.
    """
    with open(os.path.join(folder, "settings.json"), "r") as f:
        path = json.load(f)["data"]
    candidates = [path] + [mount + path[len(cluster):] for cluster, mount in DATA_MOUNTS.items()
                           if path.startswith(cluster)]
    return next((c for c in candidates if os.path.isdir(c)), None)


def read_courant(data_dir: str, run: str) -> float:
    """Read the largest Courant number of the time step of a run, over the edges of its graph [-].

    Args:
        data_dir: folder of the runs.
        run: name of the run, e.g. "run_1".

    Returns:
        The largest Courant number.
    """
    with h5py.File(os.path.join(data_dir, run, "data.hdf5"), "r") as f:
        column = int(f.attrs["n_dim"]) + COURANT_COLUMN
        return float(f["graph/edge_attr"][:, column].max())


def main(base_path: str, models: Sequence[str], type_loading: Sequence[str], devices: Sequence[str],
         output_file: str) -> None:
    """Collect the evaluations of evaluate.py in a pickle.

    The evaluations are the folders <base_path>/<model>_<loading>_<device>, with summary.csv and time_history/. A
    folder that is not there (yet) is left out with a message, as are the runs a method failed on, by a linear solve
    that did not converge or broke down, from the figures. The largest Courant number of every run is read from its
    data.hdf5 and added as the column "courant"; it is None when the data is not on this machine (see DATA_MOUNTS).

    Args:
        base_path: folder of the evaluations.
        models: models, "mixed" (the GNN) or "fno".
        type_loading: loadings, "pulse" or "moving".
        devices: devices of the Newmark solvers, "cpu" or "gpu".
        output_file: pickle written, read by the plot functions.

    Raises:
        ValueError: if a summary.csv was written by an evaluate.py from before the linear solver comparison.
        ValueError: if summary.csv has a method that parse_method does not know.
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    data = {model: {t: {} for t in type_loading} for model in models}
    # Courant numbers by data folder and run, as the folders of a loading share their runs
    courant_numbers: Dict[str, Dict[str, float]] = {}

    for m in models:
        for t in type_loading:
            for d in devices:
                folder = os.path.join(base_path, "_".join([m, t, d]))
                summary = os.path.join(folder, "summary.csv")
                if not os.path.isfile(summary):
                    print(f"{folder} has no summary.csv: left out")
                    continue

                data_dir = local_data_dir(folder)
                if data_dir is None:
                    print(f"{folder}: the data of its settings.json is not on this machine, so no Courant numbers")
                courant = courant_numbers.setdefault(data_dir, {}) if data_dir is not None else {}

                # the csv module, as the error messages have commas inside quotes
                with open(summary, "r", newline="") as f:
                    reader = csv.DictReader(f)
                    header = reader.fieldnames or []
                    if "iterations_per_step" not in header:
                        raise ValueError(f"{summary} has no iterations_per_step: it was written by an evaluate.py "
                                         f"from before the linear solver comparison")
                    for row in reader:
                        # the same method runs on the cpu and on the gpu, so the device goes in the key
                        method = f"{row['method']} ({d})"
                        parse_method(method)
                        if method not in data[m][t]:
                            data[m][t][method] = {h: [] for h in [*header, "courant"]}
                        for h in header:
                            data[m][t][method][h].append(to_value(row[h]))
                        if data_dir is not None and row["run"] not in courant:
                            courant[row["run"]] = read_courant(data_dir, row["run"])
                        data[m][t][method]["courant"].append(courant.get(row["run"]))
                        if row["error"]:
                            print(f"{m}_{t}_{d}: {row['method']} failed on {row['run']}: {row['error']}")

                # time histories of the node at the middle of the surface, written by evaluate.py next to summary.csv
                history_dir = os.path.join(folder, "time_history")
                if os.path.isdir(history_dir):
                    for file in sorted(os.listdir(history_dir)):
                        if not file.endswith(".npz"):
                            continue
                        run = file[:-len(".npz")]
                        with np.load(os.path.join(history_dir, file)) as f:
                            for key in f.files:
                                if not key.endswith("/steps"):
                                    continue
                                name = key[:-len("/steps")]
                                method = f"{name} ({d})"
                                if method not in data[m][t]:
                                    continue
                                history = {"time": f["time"][f[key]], "coordinates": f["coordinates"],
                                           "u": f[f"{name}/u"], "u_reference": f[f"{name}/u_reference"],
                                           "v": f[f"{name}/v"], "v_reference": f[f"{name}/v_reference"]}
                                data[m][t][method].setdefault("time_history", {})[run] = history

    with open(output_file, "wb") as f:
        pickle.dump(data, f)


def load_data(pickle_file: str, type_loading: Sequence[str]) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """Read the pickle of main, with the cpu Newmark solvers of the GNN folders added to the FNO.

    Args:
        pickle_file: pickle written by main.
        type_loading: loadings.

    Returns:
        The columns of summary.csv and the time histories, by model, loading and method.
    """
    with open(pickle_file, "rb") as f:
        data = pickle.load(f)

    # the fno cpu folders only have the fno warm starts; the cpu solvers from zero and from the previous increment
    # ran on the same runs in the mixed folders (the gpu folders have them both)
    if "mixed" in data and "fno" in data:
        for t in type_loading:
            cpu = {}
            for method, rows in data["mixed"][t].items():
                parsed = parse_method(method)
                if parsed.device == "cpu" and parsed.kind in ("newmark", "previous"):
                    cpu[method] = rows
            data["fno"][t] = {**cpu, **data["fno"][t]}

    return data


def used_runs(rows: Dict[str, List[Any]], non_converged: Union[bool, str],
              courant_limit: float = COURANT_LIMIT) -> npt.NDArray[np.bool_]:
    """Choose the runs of a method that go in the figures.

    Args:
        rows: columns of the method in summary.csv.
        non_converged: True keeps every rollout, False leaves out those that diverged, "no_blowups" also those whose
            max_error_u is above BLOWUP_LIMIT, "courant" the runs whose Courant number is above courant_limit (of any
            method, so that every method keeps the same runs, and with the rollouts that diverge below it).
        courant_limit: largest Courant number of a run kept by non_converged="courant" [-].

    Returns:
        Mask of the runs: those without a failed linear solve, and the rollouts that non_converged keeps.

    Raises:
        ValueError: if non_converged is not one of NON_CONVERGED.
        ValueError: if non_converged is "courant" and a run has no Courant number.
    """
    if non_converged not in NON_CONVERGED:
        raise ValueError(f"non_converged must be one of {NON_CONVERGED}, not {non_converged!r}")
    if non_converged == "courant":
        if "courant" not in rows or any(c is None for c in rows["courant"]):
            raise ValueError("a run has no Courant number: main reads them from the data.hdf5 of the runs, which must "
                             "be on this machine (see DATA_MOUNTS), and pickles from before 2026-12-17 have none")
        return np.array([e is None for e in rows["error"]], dtype=bool) & \
            (np.array(rows["courant"], dtype=float) <= courant_limit)

    # a failed linear solve leaves its row without time or error
    used = np.array([e is None for e in rows["error"]], dtype=bool)
    no_blowups = non_converged == "no_blowups"
    if no_blowups or not non_converged:
        # diverged_at_step is None when the rollout did not diverge
        used &= np.array([s is None for s in rows["diverged_at_step"]], dtype=bool)
    if no_blowups:
        # diverged_at_step is only set when the rollout stops, so one that blows up to a finite error and runs to
        # the end counts as not diverged
        used &= np.array(rows["max_error_u"], dtype=float) <= BLOWUP_LIMIT
    return used


def column(rows: Dict[str, List[Any]], name: str, used: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Values of a column of summary.csv on the runs used, None (no iterations of a surrogate) as nan."""
    return np.array(rows[name], dtype=float)[used]


def size_bins(n_eq: npt.NDArray[np.float64], n_bins: int) -> npt.NDArray[np.float64]:
    """Edges of the size bins: log-spaced, as n_eq spans almost three orders of magnitude.

    Args:
        n_eq: number of equations of all the runs of a panel.
        n_bins: number of bins.

    Returns:
        The n_bins + 1 edges, the last nudged up so the largest run falls inside the last bin.
    """
    return np.geomspace(n_eq.min(), n_eq.max() * 1.001, n_bins + 1)


def binned(n_eq: npt.NDArray[np.float64], values: npt.NDArray[np.float64], bins: npt.NDArray[np.float64]) \
        -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Average a value of the runs over the size bins.

    Each run has a single value, so the mean and std are over the runs in each bin.

    Args:
        n_eq: number of equations of the runs.
        values: value of the runs.
        bins: edges of the bins.

    Returns:
        Geometric mean of the number of equations, so that the point sits in the middle of its runs on the log axis,
        and mean and std of the values, of the bins that have runs.
    """
    idx = np.digitize(n_eq, bins) - 1
    centre, mean, std = [], [], []
    for b in range(len(bins) - 1):
        in_bin = idx == b
        if not np.any(in_bin):
            continue
        centre.append(np.exp(np.mean(np.log(n_eq[in_bin]))))
        mean.append(np.mean(values[in_bin]))
        std.append(np.std(values[in_bin]))
    return np.array(centre), np.array(mean), np.array(std)


def plot_data(pickle_file: str, type_loading: Sequence[str], output_dir: str,
              non_converged: Union[bool, str] = True, quantity: str = "displacement",
              courant_limit: float = COURANT_LIMIT) -> None:
    """Plot the error, time per step and iterations of every method, one figure per model.

    The x axis has every linear solver and preconditioner on every device, then the surrogate; each has the Newmark
    solver from zero and its two warm starts side by side. A label ends with the number of runs when some method of
    it has fewer than the panel (an evaluation still running, or failed linear solves). The y limits are those of
    DATA_YLIMS where set, else fitted to the data.

    Args:
        pickle_file: pickle written by main.
        type_loading: loadings, one column each.
        output_dir: folder of the figures.
        non_converged: True keeps every surrogate rollout, False leaves out those that diverged, "no_blowups" also
            those that blew up, "courant" the runs above courant_limit, see used_runs.
        quantity: "displacement" or "velocity", of the error.
        courant_limit: largest Courant number of a run kept by non_converged="courant" [-].

    Raises:
        ValueError: if the quantity is not one of QUANTITIES.
        ValueError: if a summary.csv was written by an evaluate.py without velocities.
        ValueError: if non_converged is not one of NON_CONVERGED, or is "courant" and a run has no Courant number.
    """
    os.makedirs(output_dir, exist_ok=True)

    key, _ = check_quantity(quantity)
    columns = [f"max_error_{key}", "time_per_step", "iterations_per_step"]
    y_labels = [f"Mean max. error ({quantity})", "Mean time per step [s]", "Mean iterations per step"]

    data = load_data(pickle_file, type_loading)

    # mean and std over the runs of every method, and the limits of the y axes, the same for every model
    stats = {model: {t: {} for t in type_loading} for model in data}
    limits = [[np.inf, -np.inf] for _ in columns]
    for model in data:
        for t in type_loading:
            for method, rows in data[model][t].items():
                if columns[0] not in rows:
                    raise ValueError(f"{model} {t} {method} has no {columns[0]}: its summary.csv was written by an "
                                     f"evaluate.py without velocities")
                used = used_runs(rows, non_converged, courant_limit)
                if not np.any(used):
                    continue
                entry = {"n": int(np.sum(used))}
                for r, name in enumerate(columns):
                    values = column(rows, name, used)
                    if np.all(np.isnan(values)):
                        # the surrogates do no linear solve
                        continue
                    mean, std = np.mean(values), np.std(values)
                    entry[name] = (mean, std)
                    # the lower bar of a log axis has no end when it goes below zero
                    limits[r][0] = min(limits[r][0], mean - std if mean - std > 0 else mean)
                    limits[r][1] = max(limits[r][1], mean + std)
                stats[model][t][method] = entry

    offsets = {"newmark": -0.25, "previous": 0.0, "model": 0.25, "surrogate": 0.0}

    for model in data:
        fig, ax = plt.subplots(nrows=3, ncols=len(type_loading), figsize=(8 * len(type_loading), 12), squeeze=False)
        title = f"Newmark solvers and {MODEL_NAMES[model]}"
        fig.suptitle(title + NON_CONVERGED_TITLES.get(non_converged, "").format(courant_limit=courant_limit))
        handles = {}

        for i, t in enumerate(type_loading):
            entries = stats[model][t]
            parsed = {m: parse_method(m) for m in entries}
            n_max = max([e["n"] for e in entries.values()], default=0)

            # one position per device and linear solver with preconditioner, then the surrogate
            categories = sorted({(p.device, p.pair) for p in parsed.values() if p.kind != "surrogate"},
                                key=lambda c: (list(DEVICE_NAMES).index(c[0]), pair_order(c[1])))
            categories += sorted({(p.device, None) for p in parsed.values() if p.kind == "surrogate"})
            position = {c: k for k, c in enumerate(categories)}

            tick_labels = []
            for device, pair in categories:
                label = f"{pair} {DEVICE_NAMES[device]}" if pair is not None else MODEL_NAMES[model]
                runs = sorted({entries[m]["n"] for m, p in parsed.items() if (p.device, p.pair) == (device, pair)})
                if runs[0] < n_max:
                    label += f" (n={'/'.join(str(n) for n in runs)})"
                tick_labels.append(label)

            for kind in KINDS:
                methods = [m for m, p in parsed.items() if p.kind == kind]
                if not methods:
                    continue
                x = np.array([position[(parsed[m].device, parsed[m].pair)] for m in methods]) + offsets[kind]
                model_name = MODEL_NAMES[model]
                legend = {"newmark": "Newmark, from zero", "previous": "warm start: previous increment",
                          "model": f"warm start: {model_name} guess", "surrogate": f"{model_name} surrogate"}[kind]
                for r, name in enumerate(columns):
                    points = [(xi, *entries[m][name]) for xi, m in zip(x, methods) if name in entries[m]]
                    if not points:
                        continue
                    xs, mean, std = np.array(points).T
                    handles[legend] = ax[r, i].errorbar(xs, mean, yerr=std, fmt="o", markersize=4, capsize=2,
                                                        color=KIND_COLOURS[kind])

            # lines between the devices and before the surrogate
            boundaries = [k - 0.5 for k in range(1, len(categories))
                          if categories[k][0] != categories[k - 1][0] or categories[k][1] is None]

            for r in range(len(columns)):
                for b in boundaries:
                    ax[r, i].axvline(b, color="grey", linewidth=0.8)
                ax[r, i].set_xticks(range(len(categories)))
                ax[r, i].set_xticklabels(tick_labels if r == len(columns) - 1 else [], rotation=90)
                ax[r, i].set_xlim(-0.6, len(categories) - 0.4)
                ax[r, i].set_yscale("log")
                if np.isfinite(limits[r][0]):
                    ax[r, i].set_ylim(limits[r][0] / 1.5, limits[r][1] * 1.5)
                if DATA_YLIMS.get(columns[r]) is not None:
                    ax[r, i].set_ylim(*DATA_YLIMS[columns[r]])
                ax[r, i].grid(True, axis="y")
                ax[r, 0].set_ylabel(y_labels[r])
            ax[0, i].set_title(f"{t} loading")

        order = [h for h in ["Newmark, from zero", "warm start: previous increment"] if h in handles]
        order += [h for h in handles if h not in order]
        fig.legend([handles[h] for h in order], order, loc="upper center", ncol=len(order),
                   bbox_to_anchor=(0.5, 0.965))
        fig.tight_layout(rect=(0, 0, 1, 0.95))

        # the displacement keeps the file names it had before the velocity was added
        name = model if quantity == "displacement" else f"{model}_{quantity}"
        plt.savefig(f"{output_dir}/{name}.png")
        plt.savefig(f"{output_dir}/{name}.pdf")
        plt.close(fig)


def plot_data_size(pickle_file: str, type_loading: Sequence[str], output_dir: str,
                   non_converged: Union[bool, str] = False, n_bins: int = 8,
                   pairs: Optional[Sequence[str]] = None, courant_limit: float = COURANT_LIMIT) -> None:
    """Plot the time per step against the number of equations, one figure per linear solver and preconditioner.

    Each figure has the Newmark solvers from zero and the warm starts with that linear solver and preconditioner on
    every device, and the surrogate: one row per model, one column per loading. The y limits are those of SIZE_YLIM
    where set, else matplotlib's.

    Args:
        pickle_file: pickle written by main.
        type_loading: loadings, one column each.
        output_dir: folder of the figures, size_<pair>.png.
        non_converged: True keeps every surrogate rollout, False leaves out those that diverged, "no_blowups" also
            those that blew up, "courant" the runs above courant_limit, see used_runs.
        n_bins: number of size bins.
        pairs: linear solvers and preconditioners, e.g. ["CG+Jacobi"]; all of the evaluations if None.
        courant_limit: largest Courant number of a run kept by non_converged="courant" [-].

    Raises:
        ValueError: if non_converged is not one of NON_CONVERGED, or is "courant" and a run has no Courant number.
    """
    os.makedirs(output_dir, exist_ok=True)

    data = load_data(pickle_file, type_loading)
    models = [model for model in MODEL_NAMES if model in data]
    if pairs is None:
        pairs = sorted({parse_method(m).pair for model in models for t in type_loading for m in data[model][t]}
                       - {None}, key=pair_order)

    for pair in pairs:
        # one row per model (GNN on top, FNO below), one column per loading, the same axes everywhere
        fig, axes = plt.subplots(nrows=len(models), ncols=len(type_loading), figsize=(12, 4.5 * len(models)),
                                 sharex=True, sharey=True, squeeze=False)
        fig.suptitle(f"Time per step vs number of equations, {pair}")

        for j, model in enumerate(models):
            for i, t in enumerate(type_loading):
                ax = axes[j, i]
                ax.set_title(f"{MODEL_NAMES[model]}, {t} loading")
                methods = sorted([m for m in data[model][t]
                                  if parse_method(m).pair == pair or parse_method(m).kind == "surrogate"],
                                 key=method_order)

                selected = {}
                for m in methods:
                    rows = data[model][t][m]
                    used = used_runs(rows, non_converged, courant_limit)
                    if np.any(used):
                        selected[m] = (column(rows, "n_eq", used), column(rows, "time_per_step", used))
                if not selected:
                    continue

                bins = size_bins(np.concatenate([n_eq for n_eq, _ in selected.values()]), n_bins)
                for m, (n_eq, time_step) in selected.items():
                    parsed = parse_method(m)
                    colour = KIND_COLOURS[parsed.kind]
                    style = DEVICE_STYLES[parsed.device]
                    centre, mean, std = binned(n_eq, time_step, bins)
                    ax.errorbar(centre, mean, yerr=std, fmt=style, capsize=3, color=colour, label=parsed.label)
                    ax.scatter(n_eq, time_step, s=8, alpha=0.3, color=colour)

                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.grid(True)
                ax.legend(loc="upper left", fontsize=8)

            axes[j, 0].set_ylabel("Mean time per step [s]")

        for i in range(len(type_loading)):
            axes[-1, i].set_xlabel("Number of equations")

        fig.tight_layout()
        plt.savefig(f"{output_dir}/size_{pair}.png")
        plt.savefig(f"{output_dir}/size_{pair}.pdf")
        plt.close(fig)


def plot_solvers_size(pickle_file: str, type_loading: Sequence[str], output_dir: str,
                      non_converged: Union[bool, str] = False, n_bins: int = 8,
                      courant_limit: float = COURANT_LIMIT, guess: str = "zero") -> None:
    """Plot the time per step of the Newmark solvers with one initial guess against the number of equations.

    One row per device, one column per loading, a line per linear solver and preconditioner started from the guess,
    e.g. "CG+Jacobi + GNN"; the surrogates, which run on the gpu, are in the gpu row. The y axis is the same for every
    guess, so that their figures can be compared: SOLVERS_SIZE_YLIM where set, else fitted to the data.

    Args:
        pickle_file: pickle written by main.
        type_loading: loadings, one column each.
        output_dir: folder of the figure, size_solvers.png for the guess "zero", size_solvers_<guess>.png otherwise.
        non_converged: True keeps every surrogate rollout, False leaves out those that diverged, "no_blowups" also
            those that blew up, "courant" the runs above courant_limit, see used_runs.
        n_bins: number of size bins.
        courant_limit: largest Courant number of a run kept by non_converged="courant" [-].
        guess: initial guess of the linear solver, a key of GUESSES: "zero", "previous", "gnn" or "fno".

    Raises:
        ValueError: if guess is not one of GUESSES.
        ValueError: if non_converged is not one of NON_CONVERGED, or is "courant" and a run has no Courant number.
    """
    if guess not in GUESSES:
        raise ValueError(f"guess must be one of {list(GUESSES)}, not {guess!r}")
    initial = GUESSES[guess]

    os.makedirs(output_dir, exist_ok=True)

    data = load_data(pickle_file, type_loading)
    models = [model for model in MODEL_NAMES if model in data]

    # colour by preconditioner, line by linear solver; okabe-ito colours, which stay apart from each other and from the
    # surrogates' black and grey under colour blindness (okabe-ito's bluish green merges with grey under deuteranopia)
    colours = dict(zip(PRECONDITIONERS, ["#0072B2", "#E69F00", "#56B4E9", "#D55E00"]))
    styles = {s: style for s, style in zip(SOLVERS, ["o-", "s--", "^:"])}
    surrogate_styles = {"GNN": ("k", "*-"), "FNO": ("grey", "P-")}

    # the y axis spans the time per step of every method, whatever the guess; the binned means lie inside it
    times = np.concatenate([column(rows, "time_per_step", used_runs(rows, non_converged, courant_limit))
                            for model in models for t in type_loading for rows in data[model][t].values()])
    times = times[np.isfinite(times)]

    devices = [d for d in DEVICE_NAMES
               if any(parse_method(m).device == d for model in models for t in type_loading for m in data[model][t])]
    fig, axes = plt.subplots(nrows=len(devices), ncols=len(type_loading), figsize=(12, 4.5 * len(devices)),
                             sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"Time per step of the Newmark solvers {initial.title} vs number of equations")

    for i, t in enumerate(type_loading):
        # the solvers from zero and from the previous increment ran in the folders of every model, on the same runs:
        # the first model's are used
        selected = {}
        for model in models:
            for m, rows in data[model][t].items():
                parsed = parse_method(m)
                if m in selected or not (parsed.kind == "surrogate" or
                                         (parsed.kind, parsed.model) == (initial.kind, initial.model)):
                    continue
                used = used_runs(rows, non_converged, courant_limit)
                if np.any(used):
                    selected[m] = (column(rows, "n_eq", used), column(rows, "time_per_step", used))
        if not selected:
            continue
        bins = size_bins(np.concatenate([n_eq for n_eq, _ in selected.values()]), n_bins)

        for j, device in enumerate(devices):
            ax = axes[j, i]
            ax.set_title(f"{DEVICE_NAMES[device]}, {t} loading")
            methods = sorted([m for m in selected if parse_method(m).device == device],
                             key=lambda m: (KINDS.index(parse_method(m).kind), pair_order(parse_method(m).pair or "")))
            for m in methods:
                parsed = parse_method(m)
                centre, mean, _ = binned(*selected[m], bins)
                if parsed.kind == "surrogate":
                    colour, style = surrogate_styles.get(parsed.model, ("k", "*-"))
                    label = f"{parsed.model} surrogate"
                else:
                    solver, _, preconditioner = parsed.pair.partition("+")
                    colour, style = colours.get(preconditioner, "k"), styles.get(solver, "x-")
                    label = initial.label.format(pair=parsed.pair)
                ax.plot(centre, mean, style, color=colour, label=label, markersize=5)

            ax.set_xscale("log")
            ax.set_yscale("log")
            if times.size:
                ax.set_ylim(times.min() / 1.5, times.max() * 1.5)
            if SOLVERS_SIZE_YLIM is not None:
                ax.set_ylim(*SOLVERS_SIZE_YLIM)
            ax.grid(True)
            if methods:
                ax.legend(loc="upper left", fontsize=7, ncol=2)
            else:
                # e.g. an evaluation of this device not run yet
                ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", va="center")
            axes[j, 0].set_ylabel("Mean time per step [s]")
        axes[-1, i].set_xlabel("Number of equations")

    fig.tight_layout()
    name = "size_solvers" if guess == "zero" else f"size_solvers_{guess}"
    plt.savefig(f"{output_dir}/{name}.png")
    plt.savefig(f"{output_dir}/{name}.pdf")
    plt.close(fig)


def plot_time_history(pickle_file: str, type_loading: Sequence[str], output_dir: str, number: int = 1, seed: int = 0,
                      quantity: str = "displacement") -> None:
    """Plot the time histories of TIME_HISTORY_METHODS and the reference at the middle of the surface.

    The y limits are those of TIME_HISTORY_YLIMS where set, else fitted to the reference.

    Args:
        pickle_file: pickle written by main.
        type_loading: loadings, one column each.
        output_dir: folder of the figures.
        number: number of random runs, one figure each.
        seed: seed of the choice of the runs.
        quantity: "displacement" or "velocity".

    Raises:
        ValueError: if the quantity is not one of QUANTITIES.
        ValueError: if no run of a loading has a time history of every method.
    """
    os.makedirs(output_dir, exist_ok=True)

    key, unit = check_quantity(quantity)

    data = load_data(pickle_file, type_loading)

    # random runs, the same for every method: those with a time history of the quantity for all of them
    rng = np.random.default_rng(seed)
    runs = {}
    for t in type_loading:
        histories = [data[model][t].get(method, {}).get("time_history", {}) for model, method in TIME_HISTORY_METHODS]
        common = sorted(set.intersection(*[{r for r, h in hist.items() if key in h} for hist in histories]))
        if not common:
            raise ValueError(f"no {t} run has a {quantity} time history of all of "
                             f"{[m for _, m in TIME_HISTORY_METHODS]}: evaluate.py writes them to time_history/ "
                             f"next to summary.csv")
        runs[t] = [str(r) for r in rng.choice(common, size=min(number, len(common)), replace=False)]
    number = min(len(r) for r in runs.values())

    for k in range(number):
        fig, ax = plt.subplots(nrows=3, ncols=len(type_loading), figsize=(12, 9), sharex="col")
        fig.suptitle(f"{quantity.capitalize()} at the middle of the surface, realisation {k + 1}")

        for i, t in enumerate(type_loading):
            run = runs[t][k]
            histories = {method: data[model][t][method]["time_history"][run] for model, method in TIME_HISTORY_METHODS}
            # the reference is the same for every method; a diverged rollout stops early, so take the longest
            reference = max(histories.values(), key=lambda h: len(h["time"]))

            model, method = TIME_HISTORY_METHODS[0]
            n_eq = int(data[model][t][method]["n_eq"][data[model][t][method]["run"].index(run)])
            x, y, z = reference["coordinates"]
            ax[0, i].set_title(f"{t} loading, {run} ({n_eq} eq.)\nnode at x = {x:.2f}, y = {y:.2f}, z = {z:.2f} m")

            for j, direction in enumerate(DIRECTIONS):
                ax[j, i].plot(reference["time"], reference[f"{key}_reference"][:, j], color="k", linewidth=3, alpha=0.4,
                              label="Reference")
                for (model, method), h in zip(TIME_HISTORY_METHODS, histories.values()):
                    label = parse_method(method).label
                    rows = data[model][t][method]
                    diverged = rows["diverged_at_step"][rows["run"].index(run)]
                    if diverged is not None:
                        label += f" (diverged at step {int(diverged)})"
                    ax[j, i].plot(h["time"], h[key][:, j], linewidth=1, label=label)

                # limits from the reference, so that a rollout blowing up does not flatten the other lines
                low, high = np.nanmin(reference[f"{key}_reference"][:, j]), np.nanmax(reference[f"{key}_reference"][:, j])
                if np.isfinite(low) and np.isfinite(high) and high - low > 1e-30:
                    margin = 0.25 * (high - low)
                    ax[j, i].set_ylim(low - margin, high + margin)
                if TIME_HISTORY_YLIMS[quantity][direction] is not None:
                    ax[j, i].set_ylim(*TIME_HISTORY_YLIMS[quantity][direction])

                ax[j, i].grid(True)
                ax[j, i].legend(loc="upper right", fontsize=8)
                ax[j, 0].set_ylabel(f"{quantity.capitalize()} {direction} [{unit}]")

            ax[-1, i].set_xlabel("Time [s]")

        fig.tight_layout()
        plt.savefig(f"{output_dir}/time_history_{quantity}_{k + 1}.png")
        plt.savefig(f"{output_dir}/time_history_{quantity}_{k + 1}.pdf")
        plt.close(fig)


if __name__ == "__main__":


    # Pre-process data
    results_file = "results/h100.pickle"
    path_results = "results/h100"
    # main("GNN/new_evaluation/h100",
    #      ["mixed", "fno"],
    #      ["pulse", "moving"],
    #      ["cpu", "gpu"],
    #      )

    # make plots
    for q in QUANTITIES:
        plot_data(results_file, ["pulse", "moving"], os.path.join(path_results, "non_converged", q), non_converged=True, quantity=q)
        plot_data(results_file, ["pulse", "moving"], os.path.join(path_results, "converged", q), non_converged=False, quantity=q)
        plot_data(results_file, ["pulse", "moving"], os.path.join(path_results, "no_blowups", q), non_converged="no_blowups", quantity=q)
        plot_data(results_file, ["pulse", "moving"], os.path.join(path_results, "courant", q), non_converged="courant", quantity=q)

        plot_time_history(results_file, ["pulse", "moving"], os.path.join(path_results, "time_history", q), number=10, quantity=q)

    plot_data_size(results_file, ["pulse", "moving"], os.path.join(path_results, "non_converged"), non_converged=True)
    plot_data_size(results_file, ["pulse", "moving"], os.path.join(path_results, "converged"), non_converged=False)
    plot_data_size(results_file, ["pulse", "moving"], os.path.join(path_results, "no_blowups"), non_converged="no_blowups")
    plot_data_size(results_file, ["pulse", "moving"], os.path.join(path_results, "courant"), non_converged="courant")

    for guess in GUESSES:
        plot_solvers_size(results_file, ["pulse", "moving"], os.path.join(path_results, "non_converged"),
                        non_converged=True, guess=guess)
        plot_solvers_size(results_file, ["pulse", "moving"], os.path.join(path_results, "converged"),
                        non_converged=False, guess=guess)
        plot_solvers_size(results_file, ["pulse", "moving"], os.path.join(path_results, "no_blowups"),
                        non_converged="no_blowups", guess=guess)
        plot_solvers_size(results_file, ["pulse", "moving"], os.path.join(path_results, "courant"),
                        non_converged="courant", guess=guess)
