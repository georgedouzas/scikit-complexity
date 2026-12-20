"""
# HighLife

HighLife, `B36/S23`, differs from the Game of Life only by also giving birth to cells with six live neighbours. From a
random soup it behaves much like Life: the soup burns out into a sparser board of still lifes, blinkers, and gliders.
The extra birth rule shows on special patterns, such as the replicator, which copies itself without end.
"""

# %%
# The torus has 100 by 100 cells, three in ten alive at the start, and the run lasts 200 generations. The image shows
# live cells in yellow.

import re
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from shared.computer_science.automata import BinaryCellElement, LifeRuleInteraction
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

LIFE_RULE = re.compile(r'^B(?P<born>[0-8]*)/S(?P<survive>[0-8]*)$')


class HighlifeSystem(BaseSystem):
    """HighLife, `B36/S23`, or any other life-like automaton of the planar zoo.

    The automaton is given by its rule. It runs on a torus. HighLife adds birth on six neighbours to Conway's rule,
    which gives it a small self-replicating pattern. Other members of the zoo are Seeds, `B2/S`, Day and Night,
    `B3678/S34678`, and Life without death, `B3/S012345678`. The system has the cells `cells.alive`.

    Args:
        shape:
            The number of rows and columns.

        rule:
            The rule in the notation `B<births>/S<survivals>`.

        density:
            The probability that a cell starts alive, when no initial cells are given.

        initial:
            The initial cells, an array of the shape, or `None` for random cells.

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

    Raises:
        ParameterError:
            The rule is not in the notation `B<births>/S<survivals>`.

    References:
        - Bell 1994
        - Charbonneau 2017
        - Downey 2018
    """

    _topics = ('lattice', 'life', 'replicator')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        rule: str = 'B36/S23',
        density: float = 0.3,
        initial: npt.ArrayLike | None = None,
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
        self.rule = rule
        self.density = density
        self.initial = initial

    def _parse_life_rule(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the birth and survival counts of the rule in the notation `B36/S23`."""
        match = LIFE_RULE.match(self.rule.upper())
        if match is None:
            error_msg = f'A life-like rule reads like `B36/S23`, with digits 0 to 8, but it is {self.rule!r}.'
            raise ParameterError(error_msg)
        return tuple(int(digit) for digit in match['born']), tuple(int(digit) for digit in match['survive'])

    def _get_cells(self) -> Array:
        """Return the initial cells, given or alive with the probability `density`."""
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float)
        random = check_random_state(self.random_state).random(tuple(self.shape))
        return (random < self.density).astype(float)

    def _build_system(self) -> System:
        """Return the system of the cells of a torus and their life-like rule."""
        born, survive = self._parse_life_rule()
        cells = BinaryCellElement('cells', alive=self._get_cells().ravel(), space=LatticeSpace(tuple(self.shape)))
        rule = LifeRuleInteraction('rule', target='cells', born=born, survive=survive)
        return System(self.label, elements=[cells], interactions=[rule])


SYSTEM = 'highlife'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    HighlifeSystem(shape=(100, 100), density=0.3, random_state=0).prepare().simulate(observers=[observer], horizon=200)
)

# %%
# Soup decay and the replicator
# -----------------------------
# The density of the soup should fall from 0.3 and level off within 200 generations, near 0.1, a little above
# Life's decay from the same start. The replicator, a pattern of 12 cells, should copy itself along a diagonal, its
# live cells rising in bursts as the copies multiply on the small torus, while the same pattern under Life's rule
# `B3/S23` should settle into a few still lifes within about 25 generations.

life = HighlifeSystem(shape=(100, 100), rule='B3/S23', density=0.3, random_state=0).prepare().simulate(horizon=200)
replicator = np.zeros((64, 64))
replicator[30:35, 30:35] = [[0, 0, 1, 1, 1], [0, 1, 0, 0, 1], [1, 0, 0, 0, 1], [1, 0, 0, 1, 0], [1, 1, 1, 0, 0]]
grown = {
    rule: HighlifeSystem(shape=(64, 64), rule=rule, initial=replicator, random_state=0)
    .prepare()
    .simulate(horizon=90)
    .get_lattice('cells.alive')
    .sum(axis=(1, 2))
    for rule in ('B36/S23', 'B3/S23')
}
fig, (soup, copies) = plt.subplots(1, 2, figsize=(11, 4))
times = trajectory.times
soup.plot(times, trajectory.get_lattice('cells.alive').mean(axis=(1, 2)), label='HighLife B36/S23')
soup.plot(times, life.get_lattice('cells.alive').mean(axis=(1, 2)), label='Life B3/S23')
soup.set_xlabel('generation')
soup.set_ylabel('density of live cells')
soup.set_title('Random soups decay alike')
soup.legend()
for rule, counts in grown.items():
    copies.plot(np.arange(len(counts)), counts, label=rule)
copies.set_xlabel('generation')
copies.set_ylabel('live cells')
copies.set_title('The replicator grows only in HighLife')
copies.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, HighLife unlike Life brings a dead cell with six live
# neighbours to life, and a malformed rule is rejected.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _life(cells, until):
    """Return the run of Conway's Life from given cells, built from the shared cells and life rule."""
    board = BinaryCellElement('cells', alive=np.asarray(cells, dtype=float).ravel(), space=LatticeSpace(cells.shape))
    rule = LifeRuleInteraction('rule', target='cells', born=(3,), survive=(2, 3))
    return System(elements=[board], interactions=[rule]).prepare().simulate(horizon=np.arange(until + 1.0))


check_system(HighlifeSystem(shape=(100, 100), density=0.3, random_state=0))

cells = np.zeros((7, 7))
cells[2, 2:5] = cells[4, 2:5] = 1
life = _life(cells, 1).get_lattice('cells.alive')[-1]
high = _run(HighlifeSystem(shape=(7, 7), initial=cells, random_state=0), 1).get_lattice('cells.alive')[-1]
assert life[3, 3] == 0
assert high[3, 3] == 1

with expect_error(ParameterError, 'B36/S23'):
    HighlifeSystem(shape=(5, 5), rule='36/23', random_state=0).prepare()
