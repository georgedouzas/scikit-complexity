"""
# HPP lattice gas

Particles hop along the four directions of a square lattice, and a head-on pair turns by a quarter turn when it meets.
These deterministic, reversible rules conserve particles and momentum, and a dense disc spreads as a sound wave. They
also conserve the momentum of every row and column, so the square gas never becomes an isotropic fluid.
"""

# %%
# The gas fills a periodic 64 x 64 lattice at the density 0.2 per channel, with a denser disc at the centre. The
# default blueprint shows the number of particles at every site.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.lattice_gases import (
    SQUARE_CHANNELS,
    SQUARE_DIRECTIONS,
    LatticeGasCollisionInteraction,
    LatticeGasPropagationInteraction,
    ParticleCountInteraction,
)
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class HPPSiteElement(Element):
    """Sites of the HPP lattice gas.

    Every site has one boolean channel per direction of the square lattice, and the number `density` of its particles.

    Args:
        label:
            The label of the site or the lattice of sites.

        n0:
            The initial occupation of the channel along the columns, towards higher column indices.

        n1:
            The initial occupation of the channel along the rows, towards higher row indices.

        n2:
            The initial occupation of the channel along the columns, towards lower column indices.

        n3:
            The initial occupation of the channel along the rows, towards lower row indices.

        density:
            The initial number of particles at the site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        n0: object = 0.0,
        n1: object = 0.0,
        n2: object = 0.0,
        n3: object = 0.0,
        density: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n0 = n0
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.density = density


class HPPLatticeGasSystem(BaseSystem):
    """The HPP lattice gas on a periodic square lattice.

    Its particles move along four directions and collide.

    Every site holds up to four particles, one per direction. Every step the particles first collide, where a site with
    exactly two particles of opposite directions turns them by a quarter turn and every other site keeps its particles,
    and then every particle moves one site along its direction. The rules are deterministic and reversible, and they
    conserve the number of particles and the momentum, and also the momentum along every row and every column, a
    spurious invariant that keeps the HPP gas from isotropic hydrodynamics. Every channel is occupied at random with
    probability `density`, or `bump` inside a disc at the centre. With `full`, as in Problem 4.3 of Lindgren, the
    particles start only in full cells, which hold all four directions, placed at random with probability `density`. The
    system has the channels `gas.n0` to `gas.n3` and the particle numbers `gas.density`.

    Args:
        shape:
            The number of rows and columns.

        density:
            The occupation probability of a channel outside the disc, or of a full cell with `full`.

        bump:
            The occupation probability of a channel inside the disc, unused with `full`.

        radius:
            The radius of the disc in lattice spacings, or `None` for a sixth of the smaller side.

        full:
            Whether the particles start in full cells only.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial occupations.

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
        - Hardy, de Pazzis, and Pomeau 1976
        - Lindgren 2024
    """

    _topics = ('lattice', 'lattice gas', 'deterministic', 'conservation', 'reversible')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        density: float = 0.2,
        bump: float = 0.6,
        radius: float | None = None,
        full: bool = False,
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
        self.shape = shape
        self.density = density
        self.bump = bump
        self.radius = radius
        self.full = full

    def _build_system(self) -> System:
        """Return the system of the gas, built from its model parameters."""
        space = LatticeSpace(tuple(self.shape), boundary='periodic').prepare()
        rng = check_random_state(self.random_state)
        if self.full:
            occupied = np.repeat((rng.random((space.size_, 1)) < self.density).astype(float), SQUARE_DIRECTIONS, axis=1)
        else:
            rows, columns = np.indices(tuple(self.shape))
            positions = np.column_stack([rows.ravel(), columns.ravel()]).astype(float)
            size = min(self.shape) / 6 if self.radius is None else self.radius
            inside = np.linalg.norm(positions - positions.mean(axis=0), axis=1) < size
            probability = np.where(inside, self.bump, self.density)[:, None]
            occupied = (rng.random((space.size_, SQUARE_DIRECTIONS)) < probability).astype(float)
        channels = {name: occupied[:, direction] for direction, name in enumerate(SQUARE_CHANNELS)}
        gas = HPPSiteElement('gas', density=occupied.sum(axis=1), space=space, **channels)
        return System(
            self.label,
            elements=[gas],
            interactions=[
                LatticeGasCollisionInteraction('collision', target='gas', geometry='square'),
                LatticeGasPropagationInteraction('propagation', target='gas', geometry='square'),
                ParticleCountInteraction('count', target='gas', channels=SQUARE_CHANNELS),
            ],
        )


SYSTEM = 'hpp_lattice_gas'

system = HPPLatticeGasSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Spreading of the dense disc
# ---------------------------
# Averaged over three steps, the excess particles of the disc should run outwards as a sound wave and leave a depleted
# centre behind them, while the total number of particles stays fixed.

density = np.asarray(trajectory.get_values('gas.density'), dtype=float).reshape(-1, 64, 64)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, step in zip(axes, (0, 10, 20), strict=True):
    ax.imshow(density[step : step + 3].mean(axis=0), cmap='viridis', vmin=0, vmax=2.4)
    ax.set_title(f'steps {step} to {step + 2}')
    ax.set_axis_off()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a lone particle moves one site per step along its
# direction, the particle number and the momentum of every row and column stay fixed, and full cells break up.


def _channels(system, until):
    """Return the four channels of a run, as arrays of frames, rows, and columns."""
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + 1 / 2, 1))
    shape = (-1, *system.elements[0].space.shape)
    return [
        np.asarray(trajectory.get_values(f'gas.n{direction}'), dtype=float).reshape(shape) for direction in range(4)
    ]


check_system(HPPLatticeGasSystem())
lone = HPPLatticeGasSystem(shape=(6, 6), density=0.0, bump=0.0).prepare().system_
values = {f'n{direction}': np.zeros(36) for direction in range(4)}
values['n0'][0], values['n1'][7] = 1.0, 1.0
lone.elements[0].set_params(**values, density=values['n0'] + values['n1'])
east, north = _channels(lone, 2)[:2]
assert [np.flatnonzero(frame.ravel()).tolist() for frame in east] == [[0], [1], [2]]
assert [np.flatnonzero(frame.ravel()).tolist() for frame in north] == [[7], [13], [19]]
for full in (False, True):
    east, north, west, south = _channels(HPPLatticeGasSystem(shape=(32, 32), full=full).prepare().system_, 40)
    totals = (east + north + west + south).sum(axis=(1, 2))
    rows, columns = (east - west).sum(axis=2), (north - south).sum(axis=1)
    assert np.all(totals == totals[0])
    assert np.all(rows == rows[0])
    assert np.all(columns == columns[0])
east, north, west, south = _channels(HPPLatticeGasSystem(shape=(32, 32), density=0.2, full=True).prepare().system_, 20)
full = east * north * west * south
assert full[0].sum() > 0
assert full[-1].sum() < full[0].sum()
