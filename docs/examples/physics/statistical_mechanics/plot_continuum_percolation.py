"""
# Continuum percolation

Disks of radius 1 at uniform positions overlap more as their filling factor grows, and near a filling of 1.13 a cluster
of touching disks first joins the opposite sides of the square. The transition sharpens with the size of the square, so
the spanning probabilities of two sizes cross near the threshold.
"""

# %%
# The disks are drawn once from the seed, as a static frame of points in the square.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import clusters
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class DiskElement(Element):
    """Disk of the plane at a position that no law moves.

    Args:
        label:
            The label of the disk or the group.

        x:
            The position of its centre.

        radius:
            The radius of the disk, which it is drawn with.

        n_members:
            The number of disks, or `None` for one.

        space:
            The plane of the disks, or `None` for none.
    """

    _visual = ('points', {'position': 'x', 'radius': 'radius', 'states': ()})

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        *,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.radius = radius


class ContinuumPercolationSystem(BaseSystem):
    """Overlapping disks at uniform positions in a square.

    Their clusters percolate near a filling of 1.13.

    The number of disks is `filling side^2 / (pi radius^2)`. The clusters of touching disks are read by
    `clusters(source, radius=radius)`, and a `sweep` varies `filling` and `random_state` for the spanning
    probability (Satz 2022 ch. 3). The system has the positions `disks.x`.

    Args:
        filling:
            The filling factor, the total area of the disks over the area of the square.

        side:
            The side of the square.

        radius:
            The radius of a disk.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the positions.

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
        - Satz 2022
        - Mertens and Moore 2012
    """

    _topics = ('percolation', 'disorder', 'clusters', 'static')

    def __init__(
        self,
        *,
        filling: float = 1.1,
        side: float = 60.0,
        radius: float = 1.0,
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
        self.filling = filling
        self.side = side
        self.radius = radius

    def _build_system(self) -> System:
        """Return the disks at uniform positions in the square."""
        size = round(self.filling * self.side**2 / (np.pi * self.radius**2))
        positions = check_random_state(self.random_state).uniform(0.0, self.side, (size, 2))
        square = ContinuousSpace(extent=[self.side, self.side])
        disks = DiskElement('disks', x=positions, radius=self.radius, n_members=size, space=square)
        return System(self.label, elements=[disks], space=square)


SYSTEM = 'continuum_percolation'

system = ContinuumPercolationSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Spanning probability against the filling factor
# -----------------------------------------------
# A `sweep` varies the filling factor and the seed for two sizes, and `clusters` reads the contact clusters of
# every run.


def spanning(run):
    """Return whether a contact cluster of the disks of a run spans the square."""
    return bool(clusters(run, kind='percolation', radius=1.0).spanning)


fillings = [0.8, 1.0, 1.15, 1.3, 1.5]
seeds = list(range(10))
fig, ax = plt.subplots(figsize=(7, 4))
for side in (20.0, 50.0):
    result = sweep(
        ContinuumPercolationSystem(),
        {'side': [side], 'filling': fillings, 'random_state': seeds},
        scoring={'spanning': spanning},
        horizon=1.0,
    )
    spans = result['score_spanning'].astype(float)
    ax.plot(fillings, spans.reshape(len(fillings), len(seeds)).mean(axis=1), 'o-', label=f'side {side:.0f}')
ax.axvline(1.128, color='black', linestyle='--', label='threshold 1.128')
ax.set_xlabel('filling factor')
ax.set_ylabel('spanning probability')
ax.set_title('The transition sharpens with the size')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The spanning probabilities of two sizes of the square cross
# between the filling factors 1.0 and 1.25, and the number of disks gives the filling factor.

FILLINGS = [0.8, 1.0, 1.25, 1.5]
SEEDS = list(range(40))


def _disks(**parameters):
    """Return the disks of a continuum percolation system for its model parameters, as an experiment runs them."""
    return ContinuumPercolationSystem(**parameters).prepare().system_


def _spans(trajectory):
    """Return whether a cluster of the disks of a run spans the square."""
    return bool(clusters(trajectory, kind='percolation', radius=1.0).spanning)


def _spanning_shares(side):
    """Return the share of seeds with a spanning cluster at every filling factor, for a side of the square."""
    bounds = {'side': [side], 'filling': FILLINGS, 'random_state': SEEDS}
    result = sweep(_disks, bounds, scoring={'spanning': _spans}, horizon=1.0)
    return result['score_spanning'].astype(float).reshape(len(FILLINGS), len(SEEDS)).mean(axis=1)


check_system(ContinuumPercolationSystem())
small, large = _spanning_shares(20.0), _spanning_shares(60.0)
assert large[1] < small[1]
assert large[2] > small[2]
disks = ContinuumPercolationSystem(filling=1.2, side=60.0, radius=1.0, random_state=0).prepare().system_.elements[0]
assert abs(disks.n_members * np.pi / 60.0**2 - 1.2) < 1e-3
