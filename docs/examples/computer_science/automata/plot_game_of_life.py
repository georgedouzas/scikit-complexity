"""
# Game of Life

From a random soup of live cells, most cells die within a few generations and the survivors settle into still lifes,
blinkers, and gliders scattered over a mostly empty board.
"""

# %%
# The board is a 100 by 100 lattice with three cells in ten alive at the start. The image shows live cells in yellow.

import time
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system
from shared.computer_science.automata import BinaryCellElement, LifeRuleInteraction
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state


class GameOfLifeSystem(BaseSystem):
    """Conway's Game of Life, or another life-like rule, on a torus.

    The system has the cells `cells.alive`.

    Args:
        shape:
            The number of rows and columns.

        density:
            The probability that a cell starts alive, when no initial cells are given.

        initial:
            The initial cells, an array of the shape, or `None` for random cells.

        born:
            The numbers of live neighbours that bring a dead cell to life.

        survive:
            The numbers of live neighbours that keep a live cell alive.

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
        - Gardner 1970
        - Downey 2018
    """

    _topics = ('lattice', 'life', 'emergence')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        density: float = 0.3,
        initial: npt.ArrayLike | None = None,
        born: Sequence[int] = (3,),
        survive: Sequence[int] = (2, 3),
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
        self.initial = initial
        self.born = born
        self.survive = survive

    def _get_cells(self) -> Array:
        """Return the initial cells, given or alive with the probability `density`."""
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float)
        random = check_random_state(self.random_state).random(tuple(self.shape))
        return (random < self.density).astype(float)

    def _build_system(self) -> System:
        """Return the system of the cells of a torus and their life-like rule."""
        cells = BinaryCellElement('cells', alive=self._get_cells().ravel(), space=LatticeSpace(tuple(self.shape)))
        rule = LifeRuleInteraction('rule', target='cells', born=self.born, survive=self.survive)
        return System(self.label, elements=[cells], interactions=[rule])


SYSTEM = 'game_of_life'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    GameOfLifeSystem(shape=(100, 100), density=0.3, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=200)
)

# %%
# Live cells over time
# --------------------
# The density of live cells should fall quickly from its initial 0.3 and level off near a few percent, once the
# board holds only still lifes, oscillators, and gliders.

alive = trajectory.get_lattice('cells.alive')
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, alive.mean(axis=(1, 2)))
ax.set_xlabel('generation')
ax.set_ylabel('density of live cells')
ax.set_title('The soup decays and settles')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a large board runs in real time as one fused lookup, and the
# shared life rule names itself in the equations and keeps its counts.

check_system(GameOfLifeSystem(shape=(100, 100), density=0.3, random_state=0))

board = GameOfLifeSystem(shape=(1000, 1000), random_state=0).prepare()
board.simulate(horizon=np.arange(3.0))
start = time.perf_counter()
board.simulate(horizon=np.arange(91.0))
assert 90 / (time.perf_counter() - start) >= 10.0
(lookup,) = board.system_._problem.lattice
assert (lookup.lookup.kind, lookup.fused) == ('outer', True)

equations = GameOfLifeSystem(shape=(10, 10), random_state=0).prepare().equations_
assert equations == {'cells.alive[i]': "rule(neighbors(cells.alive, kind='each'))"}

rule = LifeRuleInteraction('rule', born=(3, 6), survive=(2, 3))
assert (rule.born, rule.survive) == ((3, 6), (2, 3))
