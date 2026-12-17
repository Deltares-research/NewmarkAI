"""
Generates the scatter runs with a moving load that train the GNN in GNN/.

The runs are those of run_scatter_gnn.py (the geometry, mesh, soil and random field of run i are
those of run i there), but the point load moves along the symmetry axis, the top edge of the x = 0
plane, in the z direction. Every run samples its own speed of the load, seeded by the run index, and
a run whose load is faster than MAX_RAYLEIGH_FRACTION of the Rayleigh wave speed of its mean soil is
skipped. The runs are independent, so on a cluster they can be split over an array job:

    python run_scatter_moving_gnn.py --first 0 --count 50 --output GNN_moving
"""
import argparse
import math
from pathlib import Path

import numpy as np

import data_generation.create_geo_file as create_geo_file
from data_generation.run_scatter_pulse import critical_time_step, material, n_mesh_nodes, random_field, sample_run, time_step
from scatter.scatter import scatter
from solvers.newmark_solver import NewmarkExplicit
from solvers.preconditioners import JacobiPreconditioner
from solvers.linear_equations_solvers import CGSolver

# speed of the moving load [m/s]
SPEED_RANGE = (20, 60)
# largest speed of the load as a fraction of the Rayleigh wave speed of the mean soil; closer to
# the Rayleigh speed the response turns critical
MAX_RAYLEIGH_FRACTION = 0.9


def rayleigh_speed(young: float, density: float, poisson: float) -> float:
    """Rayleigh wave speed of a homogeneous elastic half-space.

    Solves the Rayleigh equation for (c_R / c_S)^2, which has a single root between 0 and 1.

    Args:
        young: Young modulus [Pa].
        density: density [kg/m^3].
        poisson: Poisson ratio.

    Returns:
        Rayleigh wave speed [m/s].
    """
    shear_speed = np.sqrt(young / (2 * (1 + poisson) * density))
    # (c_S / c_P)^2
    speed_ratio = (1 - 2 * poisson) / (2 * (1 - poisson))
    roots = np.roots([1, -8, 24 - 16 * speed_ratio, -16 * (1 - speed_ratio)])
    # for large Poisson ratios the other two roots are complex, the real one keeps a round-off imaginary part
    root = roots[(np.abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)].real[0]
    return float(shear_speed * np.sqrt(root))


def sample_speed(i: int) -> float:
    """Draw the speed of the moving load of run i.

    Args:
        i: index of the run.

    Returns:
        Speed of the load [m/s].
    """
    # a generator of its own, so the draws of sample_run, and with them the soil of run i, stay
    # those of run_scatter_gnn.py
    rng = np.random.default_rng(i)
    return float(rng.uniform(*SPEED_RANGE))


def run(i: int, output: Path) -> None:
    """Run scatter for run i and write output/run_<i>/data.hdf5.

    The run is skipped, before meshing, if its load is faster than MAX_RAYLEIGH_FRACTION of the
    Rayleigh wave speed of the mean soil.

    Args:
        i: index of the run.
        output: folder that receives the run folders.
    """
    # computational settings
    sett = {"gamma": 0.5,
            "beta": 0.25,
            "int_order": 2,
            "damping": [1, 0.01, 80, 0.01],
            "absorbing_BC": [1, 1],
            "absorbing_BC_stiff": 1e3,
            "pickle": True,
            "pickle_nodes": "4",
            "VTK": False,
            "VTK_binary": True,
            "output_interval": 1,
            "write_GNN": True,
            }

    p = sample_run(i)
    speed = sample_speed(i)
    # the mean soil, the random field makes the local wave speeds scatter around it
    c_rayleigh = rayleigh_speed(p["young"], p["density"], p["poisson"])
    if speed > MAX_RAYLEIGH_FRACTION * c_rayleigh:
        print(f"run {i}: skipped, speed {speed:.1f} m/s is above {MAX_RAYLEIGH_FRACTION:.0%} of the "
              f"Rayleigh speed {c_rayleigh:.1f} m/s")
        return

    print(f"run {i}: {p}, speed {speed:.1f} m/s, Rayleigh speed {c_rayleigh:.1f} m/s, "
          f"{n_mesh_nodes(p['x'], p['y'], p['z'], p['element_size'])} nodes")
    folder = output / f"run_{i}"
    x, y, z = p["x"], p["y"], p["z"]

    # front is absorbing, not a symmetry plane: a single load enters the model there and leaves z = 0
    BC = {"bottom": ["010", [[0, 0, 0], [x, 0, 0], [0, 0, z], [x, 0, z]]],
          "left": ["100", [[0, 0, 0], [0, 0, z], [0, y, 0], [0, y, z]]],
          "right": ["200", [[x, 0, 0], [x, 0, z], [x, y, 0], [x, y, z]]],
          "front": ["002", [[0, 0, 0], [x, 0, 0], [0, y, 0], [x, y, 0]]],
          "back": ["002", [[0, 0, z], [x, 0, z], [0, y, z], [x, y, z]]],
          }

    create_geo_file.main(x, y, z, p["element_size"], folder, name="brick")

    mat = material(p)
    RF_props = random_field(i, p)

    # scatter removes the load at once when it reaches the back, which sends an unloading pulse into
    # the model; the load stands still for the first ini_steps steps, so at z / speed it is still short
    duration = z / speed
    dt_critical = critical_time_step(folder / "brick.msh", mat, RF_props, p["element_size"])
    # scatter rounds the number of steps up, so the step it uses is never larger than this one
    dt = time_step(p["time_step_fraction"], dt_critical, duration)

    # node 4 is the top corner at x = 0, z = 0; scatter moves the load from there along z, over the
    # nodes with the same x and y, i.e. along the x = 0 symmetry plane
    load = {"force": [0, -1e6, 0],
            "node": [4],
            "time": duration,
            "type": "moving",
            "speed": speed}

    print(f"run {i}: duration {load['time']:.3f} s, critical time step {dt_critical:.3e} s, "
          f"time step {dt:.3e} s, {math.ceil(load['time'] / dt)} steps")

    # run scatter
    scatter(folder / "brick.msh", folder, mat, BC, sett, load, time_step=dt,
            solver=NewmarkExplicit(linear_solver=CGSolver(),
                                   preconditioner=JacobiPreconditioner()), random_props=RF_props)


def parse_args() -> argparse.Namespace:
    """Parse the command line.

    Returns:
        Index of the first run, number of runs and output folder.
    """
    parser = argparse.ArgumentParser(description="Generate the scatter runs with a moving load for the GNN training")
    parser.add_argument("--first", type=int, default=0, help="index of the first run")
    parser.add_argument("--count", type=int, default=50, help="number of runs")
    parser.add_argument("--output", type=Path, default=Path("GNN_moving"), help="folder that receives run_<i>/")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for i in range(args.first, args.first + args.count):
        run(i, args.output)
