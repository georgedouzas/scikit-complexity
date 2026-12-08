"""Seismology systems.

The module covers earthquakes on loaded faults.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state
from ..common.avalanches import TopplingInteraction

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

    Examples:
        >>> from skcomplex.systems.physics.seismology import FaultElement
        >>> FaultElement('block').force
        0.0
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

    `simulate()` runs to time 5000 in frames 100 apart by default.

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

    Examples:
        >>> from skcomplex.systems.physics.seismology import EarthquakesSystem
        >>> EarthquakesSystem(shape=(10, 10), alpha=0.15).prepare().system_.interactions[0].share
        0.15
    """

    _horizon = np.arange(51) * 100.0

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
