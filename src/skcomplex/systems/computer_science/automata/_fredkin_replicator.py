"""Fredkin's replicator: a planar parity automaton that replicates patterns.

Its local law copies any pattern into translated replicas.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from ....core.components.spaces import LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ._binary_cell import BinaryCellElement
from ._life_rule import LifeRuleInteraction

HALF_CELL = 0.5


class FredkinReplicatorSystem(BaseSystem):
    """Fredkin's parity automaton.

    Its local law copies any initial pattern into translated replicas.

    Every cell takes the sum modulo 2 of its four nearest neighbours, `x(i, j, n + 1) = x(i - 1, j, n) + x(i + 1, j, n)
    + x(i, j - 1, n) + x(i, j + 1, n) (mod 2)`. The law is linear over the integers modulo 2, and raising it to the
    power `2^k` gives the sum of the pattern translated by `2^k` cells in each of the four directions, so at the times
    `2^k` the initial pattern reappears four times, far enough apart not to overlap once `2^k` exceeds its width, and at
    other times the copies multiply in more complex arrangements. By default the pattern is a circumference, as in
    Dilão's example. The system has the cells `cells.alive`.

    `simulate()` runs to time 32 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns of the torus.

        initial:
            The initial cells, an array of the shape, or `None` for a circumference of the radius in the middle.

        radius:
            The radius of the default circumference.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Fredkin 1990
        - Dilão 1993
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import FredkinReplicatorSystem
        >>> int(FredkinReplicatorSystem(shape=(32, 32)).prepare().system_.elements[0].alive.sum())
        32
    """

    _horizon = np.arange(33.0)

    _topics = ('lattice', 'replicator', 'linear', 'parity')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128, 128),
        initial: npt.ArrayLike | None = None,
        radius: float = 4.0,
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
        self.initial = initial
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the cells, a circumference by default, and their parity rule."""
        if self.initial is None:
            rows, columns = np.indices(tuple(self.shape))
            distance = np.hypot(rows - self.shape[0] // 2, columns - self.shape[1] // 2)
            values = (np.abs(distance - self.radius) < HALF_CELL).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        parity = LifeRuleInteraction(
            'rule',
            target='cells',
            born=(1, 3),
            survive=(1, 3),
            neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}),
        )
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=values.ravel(), space=LatticeSpace(tuple(self.shape)))],
            interactions=[parity],
        )
