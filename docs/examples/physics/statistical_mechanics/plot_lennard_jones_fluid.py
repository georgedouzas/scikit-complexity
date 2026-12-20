"""
# Lennard-Jones fluid

Particles that repel at short range and attract weakly at longer range, the Lennard-Jones system of simple atoms like
argon, start on a square lattice with random velocities. The lattice melts within a few collision times and the
particles move as a dense fluid in which every particle sits in a cage of neighbours at about the distance of the
potential minimum. The view shows 400 particles in a periodic box at density 0.5.
"""

# %%
# The example builds `LennardJonesFluidSystem` at constant energy. The velocity Verlet stepper takes steps of 0.005
# and the observer saves every second step with the default blueprint, whose primary view shows the particles.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.physics.particles import (
    LAMMPS_FIXES,
    LAMMPS_PAIRS,
    ConstantForceInteraction,
    DampingInteraction,
    InertiaInteraction,
    LangevinThermostatInteraction,
    LennardJonesInteraction,
)
from skcomplex.core.analysis import neighbors
from skcomplex.core.components.interactions import BaseInteraction
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, LammpsSolver, ScipyODESolver, SymplecticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class LennardJonesFluidSystem(BaseSystem):
    """Lennard-Jones particles in a periodic square box.

    A thermostat optionally holds the particles at a temperature.

    The system has the particle group `fluid` in two dimensions, whose mass the interaction `inertia` holds.

    Args:
        n_particles:
            The number of particles.

        density:
            The number of particles per unit area.

        temperature:
            The temperature of the Langevin thermostat, or `None` for constant energy. A thermostat makes the system
            stochastic, so it runs with the Euler-Maruyama solver instead of the default velocity Verlet.

        cutoff:
            The distance beyond which pairs do not interact.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial jitter and velocities.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Lennard-Jones 1924
        - Verlet 1967
    """

    _topics = ('molecular dynamics', 'pair potential', 'ode')

    def __init__(
        self,
        *,
        n_particles: int = 400,
        density: float = 0.5,
        temperature: float | None = None,
        cutoff: float = 2.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_particles = n_particles
        self.density = density
        self.temperature = temperature
        self.cutoff = cutoff

    def _build_system(self) -> System:
        """Return the particles on a jittered grid, with an optional thermostat."""
        rng = check_random_state(self.random_state)
        size = float(np.sqrt(self.n_particles / self.density))
        side = int(np.ceil(np.sqrt(self.n_particles)))
        spacing = size / side
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[: self.n_particles]
        positions = np.mod((grid + 0.5) * spacing + rng.normal(0, 0.02 * spacing, (self.n_particles, 2)), size)
        velocities = rng.normal(0, np.sqrt(self.temperature or 1.0), (self.n_particles, 2))
        velocities -= velocities.mean(axis=0)
        interactions: list[BaseInteraction] = [
            InertiaInteraction('inertia', target='fluid'),
            LennardJonesInteraction('lj', target='fluid', cutoff=self.cutoff),
        ]
        if self.temperature is not None:
            interactions.append(
                LangevinThermostatInteraction('thermostat', target='fluid', temperature=self.temperature),
            )
        box = ContinuousSpace(extent=(size, size), boundary='periodic')
        fluid = PointElement('fluid', x=positions, values={"x'": velocities}, n_members=self.n_particles, space=box)
        solver = SymplecticSolver() if self.temperature is None else 'auto'
        return System(self.label, elements=[fluid], interactions=interactions, space=box, solver=solver)


SYSTEM = 'lennard_jones_fluid'

system = LennardJonesFluidSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(501) * 0.005)

# %%
# Structure of a gas and a liquid
# -------------------------------
# The radial distribution function `g(r)` is the density of neighbours at the distance `r` relative to an ideal gas.
# It vanishes inside the repulsive core and peaks near the potential minimum `2^(1/6) = 1.12`. With a thermostat at
# `T = 1`, the dilute fluid at density 0.2 should show a single peak of close pairs and little structure beyond it,
# and the dense liquid at density 0.8 a first peak followed by damped shells near 2.1 and 3.2, with `g` tending to one
# far away in both.

fig, ax = plt.subplots(figsize=(7, 4))
for density in (0.2, 0.8):
    side = np.sqrt(400 / density)
    fluid = LennardJonesFluidSystem(density=density, temperature=1.0, random_state=1).prepare()
    run = fluid.simulate(horizon=np.arange(151) * 0.05)
    positions = np.mod(run.get_values('fluid.x')[50:], side)
    settings = {'box': [side, side], 'bins': 120, 'r_max': 5.0}
    pairs = neighbors(positions, kind='radial-distribution', kind_params=settings)
    distances, g = pairs.radii, pairs.distribution
    ax.plot(distances, g, label=f'density {density}')
ax.axvline(2 ** (1 / 6), color='gray', linestyle='--', label='potential minimum 2^(1/6)')
ax.axhline(1.0, color='lightgray')
ax.set_xlabel('distance r')
ax.set_ylabel('radial distribution g(r)')
ax.set_title('Neighbour shells of a dilute fluid and a dense liquid')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The Lennard-Jones force vanishes at its minimum and pulls
# particles beyond it together, a constant force and a damping move particles as their exact solutions say, and the
# LAMMPS fixes and pairs give the same motion as the native solvers.


def _pair(distance, solver='auto'):
    """Return a system of two particles at a distance under the Lennard-Jones potential."""
    return System(
        elements=[PointElement('pair', x=np.array([[0.0, 0.0], [distance, 0.0]]), n_members=2)],
        interactions=[
            InertiaInteraction('inertia', target='pair', mass=1.0),
            LennardJonesInteraction('lj', target='pair', cutoff=2.5),
        ],
        space=ContinuousSpace(n_dim=2),
        solver=solver,
    )


def _pushed_and_damped(solver):
    """Return two particles of mass 2 under a constant force and a damping."""
    return System(
        elements=[PointElement('gas', x=np.array([[0.0, 0.0], [5.0, 0.0]]), n_members=2)],
        interactions=[
            InertiaInteraction('inertia', target='gas', mass=2.0),
            ConstantForceInteraction('push', target='gas', F=[0.5, -0.2]),
            DampingInteraction('air', target='gas', gamma=0.3),
        ],
        space=ContinuousSpace(n_dim=2),
        solver=solver,
    )


check_system(LennardJonesFluidSystem(random_state=0))
tenths = np.arange(11) * 0.1
for solver in (SymplecticSolver(dt=0.01), LammpsSolver(dt=0.01, pairs=LAMMPS_PAIRS, fixes=LAMMPS_FIXES)):
    velocities = _pair(2 ** (1 / 6), solver).prepare().simulate(horizon=tenths).get_values("pair.x'")
    assert np.allclose(velocities, 0.0, atol=1e-10)
positions = _pair(1.5).prepare().simulate(horizon=np.array([0.0, 0.5])).get_values('pair.x')[-1]
assert positions[1, 0] - positions[0, 0] < 1.5
for solver in (SymplecticSolver(dt=0.001), LammpsSolver(dt=0.001, pairs=LAMMPS_PAIRS, fixes=LAMMPS_FIXES)):
    velocities = _pushed_and_damped(solver).prepare().simulate(horizon=tenths).get_values("gas.x'")
    assert math.isclose(velocities[-1, 0, 0], 0.5 / 0.3 * (1 - np.exp(-0.15)), rel_tol=1e-3)
    assert math.isclose(velocities[-1, 1, 1], -0.2 / 0.3 * (1 - np.exp(-0.15)), rel_tol=1e-3)
pushed = System(
    elements=[PointElement('p', x=[0.0, 0.0, 0.0])],
    interactions=[
        InertiaInteraction('inertia', target='p', mass=2.0),
        ConstantForceInteraction('push', target='p', F=[4.0, 0.0, -2.0]),
    ],
    space=ContinuousSpace(n_dim=3),
)
assert np.allclose(pushed.prepare().simulate(horizon=np.arange(5) * 0.5).get_values('p.x')[-1], [4.0, 0.0, -2.0])
pushed = System(
    elements=[PointElement('p', x=[0.0, 0.0])],
    interactions=[InertiaInteraction('inertia', target='p'), ConstantForceInteraction('push', target='p', F=1.0)],
    space=ContinuousSpace(n_dim=2),
)
assert np.allclose(pushed.prepare().simulate(horizon=np.arange(3.0)).get_values('p.x')[-1], [2.0, 2.0])
damped = System(
    elements=[PointElement('p', x=[0.0], values={"x'": [1.0]})],
    interactions=[InertiaInteraction('inertia', target='p'), DampingInteraction('air', target='p', gamma=0.5)],
    space=ContinuousSpace(n_dim=1),
)
velocity = damped.prepare().simulate(horizon=np.arange(5) * 0.5).get_values("p.x'")[-1, 0]
assert math.isclose(velocity, np.exp(-1.0), rel_tol=1e-4)
damped = System(
    elements=[PointElement('p', x=[0.0, 0.0], values={"x'": [2.0, -1.0]})],
    interactions=[
        InertiaInteraction('inertia', target='p', mass=4.0),
        DampingInteraction('air', target='p', gamma=2.0),
    ],
    space=ContinuousSpace(n_dim=2),
    solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
)
run = damped.prepare().simulate(horizon=np.arange(9) * 0.5)
expected = np.exp(-0.5 * run.times)[:, None] * np.array([2.0, -1.0])
np.testing.assert_allclose(run.get_values("p.x'"), expected, rtol=1e-7)
