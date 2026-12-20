"""
# Olami-Feder-Christensen earthquakes

The fault is loaded slowly and every site that reaches the threshold slips, passing a fraction of its force to its
neighbours. From random forces the fault organizes into patches of similar force, and earthquakes of all sizes follow
a power law, like the Gutenberg-Richter law of real faults.
"""

# %%
# The example builds `EarthquakesSystem` on a 50 by 50 grid with open edges and `alpha = 0.2`, so that every
# slip loses a fifth of its force, and runs for 50,000 earthquakes. The default blueprint shows the forces on the grid.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.avalanches import TopplingInteraction
from skcomplex.core.analysis import distribution, fit_law
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import BaseObserver
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

THRESHOLD = 1.0


class FaultElement(Element):
    """Blocks of the Olami-Feder-Christensen earthquake system, the forces on them.

    The cascade of `EarthquakesSystem` loads every block uniformly until one reaches the threshold force, and a slipping
    block passes a fraction of its force to each of its four neighbours and drops to zero.

    Args:
        label:
            The label of the blocks.

        force:
            The initial force, one value or one per block.

        space:
            The lattice of the blocks, or `None` for one block.
    """

    def __init__(
        self,
        label: str,
        *,
        force: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.force = force


class EarthquakesSystem(BaseSystem):
    """The Olami-Feder-Christensen earthquake system with open edges.

    The system starts from random forces.

    The fault is a cascade that resets a slipping block to zero and passes the fraction `alpha` of its force to each of
    its four neighbours. With `alpha` below 1/4 the system is dissipative and its earthquake sizes still follow a power
    law. Its earthquakes are recorded as `earthquake` events with their sizes, the number of slips, their durations, and
    their areas. The system has the forces `fault.force`.

    Args:
        shape:
            The number of rows and columns.

        alpha:
            The fraction of force passed to each neighbour.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial forces.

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
        - Olami, Feder, and Christensen 1992
        - Jensen 2023
    """

    _topics = ('lattice', 'earthquakes', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        alpha: float = 0.2,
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
        self.alpha = alpha

    @staticmethod
    def _load(force: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
        """Return the forces after the uniform loading.

        The loading brings the most loaded block to the threshold.
        """
        following = force + (THRESHOLD - force.max())
        following[np.unravel_index(np.argmax(force), force.shape)] = THRESHOLD
        return following

    def _build_system(self) -> System:
        """Return the system of the Olami-Feder-Christensen earthquakes with open edges, from random forces."""
        forces = check_random_state(self.random_state).random(tuple(self.shape))
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        return System(
            self.label,
            elements=[FaultElement('fault', force=forces.ravel(), space=space)],
            interactions=[
                TopplingInteraction(
                    'earthquake',
                    target='fault',
                    state='force',
                    threshold=THRESHOLD,
                    share=self.alpha,
                    relaxation='reset',
                    drive=self._load,
                    neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True}),
                ),
            ],
        )


SYSTEM = 'earthquakes'

system = EarthquakesSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 250.0)

# %%
# Gutenberg-Richter law
# ---------------------
# After a transient in which the fault organizes, the sizes of the earthquakes should follow a power law over two
# decades, so their complementary cumulative distribution should follow a straight line on logarithmic axes up to
# sizes of a few hundred slips, and fall off beyond them, where earthquakes reach the size of the grid.

sizes = np.array([event.size for event in trajectory.events if event.time > 20000], dtype=float)
fit = fit_law(sizes, kind_params={'maximum': 300, 'discrete': True, 'n_resamples': 0}, random_state=0)
ccdf = distribution(sizes, kind='ccdf')
values, survival = ccdf.support, ccdf.survival
tail = (values >= fit.minimum) & (values <= 300)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.loglog(values, survival, '.', markersize=3, label=f'{len(sizes)} earthquakes')
ax.loglog(
    values[tail],
    survival[tail][0] * (values[tail] / fit.minimum) ** (1 - fit.exponent),
    color='black',
    label=f'power law, exponent {fit.exponent:.2f}',
)
ax.set_xlabel('earthquake size (slips)')
ax.set_ylabel('P(size >= s)')
ax.set_title('Earthquake sizes follow a power law')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its earthquakes have sizes that span two decades.


class _EventsObserver(BaseObserver):
    """Observer that keeps the events of every frame."""

    def _prepare(self, problem):
        """Start with no events."""
        self.events_ = []

    def _apply(self, frame=None):
        """Keep the frame's events."""
        if frame is not None:
            self.events_ += list(frame.events)


check_system(EarthquakesSystem(random_state=0))
events = _EventsObserver()
EarthquakesSystem(shape=(30, 30), random_state=0).prepare().simulate(observers=[events], horizon=np.arange(51) * 100)
sizes = np.asarray([event.size for event in events.events_])
assert sizes.min() == 1
assert sizes.max() > 100
