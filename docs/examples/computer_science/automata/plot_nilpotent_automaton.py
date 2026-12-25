"""
# Nilpotent automaton of class n

The cells sit on a ring of 80 cells and hold 0 or 1. A cell reads the window from its left neighbour to the `n - 1`
cells on its right, and becomes 0 when the whole window holds ones or when it is the left end of a run of ones,
keeping its value otherwise. After one step every run of ones is shorter than `n`, and every further step removes the
left end of each run, so `n` steps send every configuration to 0.
"""

# %%
# The space-time image shows the ring at every step for the class `n = 4`, the oldest at the top.

import itertools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from shared.computer_science.automata import BinaryCellElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

MIN_NILPOTENT_CLASS = 2


class NilpotentRuleInteraction(Interaction):
    """Rule of a binary line that reaches 0 from every configuration in `n` steps.

    Every cell reads the window of offsets `-1, 0, ..., n - 1`. It becomes 0 when the whole window holds ones or when
    it is the left end of a run of ones, and keeps its value otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        n:
            The nilpotency class.
    """

    def __init__(self, label: str, *, target: Role = 'cells', n: int = 4) -> None:
        super().__init__(label)
        self.target = target
        self.n = n

    @staticmethod
    def _get_next(*values: Array, **kwargs: object) -> Array:
        """Return 0 on a window of ones or at the left end of a run of ones, and the cell otherwise.

        The values are those of the offsets `-1, 0, ..., n - 1`, so the cell itself is the second.
        """
        window = np.stack(values)
        left, center = window[0], window[1]
        killed = np.all(window == 1, axis=0) | ((left == 0) & (center == 1))
        return np.where(killed, 0.0, center)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on the window of offsets `-1, 0, ..., n - 1` as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(-1, self.n))})
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=alive, update=self._get_next, update_params={'neighborhood': window}, label=self.label),
        ]


class NilpotentAutomatonSystem(BaseSystem):
    """A binary automaton on a ring that is nilpotent of class `n`.

    Every configuration reaches 0 in `n` steps. The memory set is `{-1, 0, ..., n - 1}`, and a cell becomes 0 when the
    whole window holds ones or when it is the left end of a run of ones, `p(-1) = 0` and `p(0) = 1`, and keeps its value
    otherwise (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.15). After one step every run of ones is shorter
    than `n`, and every further step removes the left end of each run, so `n` steps reach 0 and the run of `n + 1` ones
    needs all of them. The exercise prints the memory set `{-1, ..., n - 2}`, whose class is `n - 1`, while its solution
    relies on `{-1, ..., n - 1}`, which this system takes. The system has the cells `cells.alive`.

    Args:
        n:
            The nilpotency class, at least 2.

        n_cells:
            The number of cells of the ring.

        density:
            The probability that a cell starts at 1, when no initial cells are given.

        initial:
            The initial cells, or `None` for random ones.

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
            The class is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('lattice', 'cellular automaton', 'nilpotent')

    def __init__(
        self,
        *,
        n: int = 4,
        n_cells: int = 80,
        density: float = 0.7,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('density', group='cells', variable='alive'),),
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
        self.n = n
        self.n_cells = n_cells
        self.density = density
        self.initial = initial

    def _get_cells(self) -> Array:
        """Return the initial cells, given or 1 with the probability `density`."""
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float)
        return (check_random_state(self.random_state).random(self.n_cells) < self.density).astype(float)

    def _build_system(self) -> System:
        """Return the system of a ring of cells and their nilpotent rule."""
        if self.n < MIN_NILPOTENT_CLASS:
            error_msg = f'The nilpotency class of the automaton is at least 2, but it is {self.n}.'
            raise ParameterError(error_msg)
        cells = self._get_cells()
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=LatticeSpace(cells.size))],
            interactions=[NilpotentRuleInteraction('rule', target='cells', n=self.n)],
        )


SYSTEM = 'nilpotent_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    NilpotentAutomatonSystem(n=4, n_cells=80, density=0.7, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(7), observers=[observer])
)

# %%
# Nilpotency class
# ----------------
# Over a sample of the rings of 12 cells, the largest number of steps before the zero configuration should be exactly
# `n`, the nilpotency class, reached by a run of `n + 1` ones.

classes = range(2, 7)
configurations = np.asarray(list(itertools.product((0, 1), repeat=12)), dtype=float)
largest = []
for n in classes:
    steps = []
    for configuration in configurations[::41]:
        values = NilpotentAutomatonSystem(n=n, initial=configuration, random_state=0).prepare().simulate(horizon=n)
        alive = values.get_values('cells.alive').any(axis=1)
        steps.append(int(np.argmin(alive)) if not alive[-1] else n + 1)
    largest.append(max(steps))
fig, (image, check) = plt.subplots(1, 2, figsize=(10, 4))
image.imshow(trajectory.get_values('cells.alive'), aspect='auto', cmap='Greys', interpolation='nearest')
image.set_xlabel('cell n')
image.set_ylabel('step')
image.set_title('Runs of ones lose their left ends')
check.plot(list(classes), largest, 'o', label='largest number of steps to 0')
check.plot(list(classes), list(classes), '--', color='black', label='class n')
check.set_xlabel('n')
check.legend()
check.set_title('Every ring reaches 0 in n steps')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, `n` steps send every ring of ten cells to 0 while `n - 1`
# steps leave a run of `n + 1` ones, and a class below 2 is rejected.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(NilpotentAutomatonSystem(n=4, n_cells=80, density=0.7, random_state=0))

for n in (2, 3, 4):
    configurations = np.asarray(list(itertools.product((0, 1), repeat=10)), dtype=float)[::7]
    for configuration in configurations:
        values = _run(NilpotentAutomatonSystem(n=n, initial=configuration, random_state=0), n).get_values('cells.alive')
        assert not values[-1].any()
    witness = np.zeros(12)
    witness[2 : n + 3] = 1
    values = _run(NilpotentAutomatonSystem(n=n, initial=witness, random_state=0), n).get_values('cells.alive')
    assert values[-2].any()
    assert not values[-1].any()

with expect_error(ParameterError, 'at least 2'):
    NilpotentAutomatonSystem(n=1, random_state=0).prepare()
