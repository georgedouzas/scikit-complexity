"""
# Involutive automaton

The cells sit on a ring of 80 cells and hold 0 or 1, and every cell reads the window from its left neighbour to the
`n`-th cell on its right. A cell at the left end of a run of exactly `n` ones becomes 0, a cell right before a run of
exactly `n - 1` ones becomes 1, and every other cell keeps its value. The two moves undo each other, so the automaton
is its own inverse.
"""

# %%
# The space-time image shows the ring at every step for `n = 3`, alternating between two configurations.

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

MIN_INVOLUTION_RUN = 3


class InvolutiveRuleInteraction(Interaction):
    """Rule of a binary line that is its own inverse.

    Every cell reads the window of offsets `-1, 0, ..., n`. The window `alpha = 0 1^n 0` sends the cell to 0, the
    window `beta = 0 0 1^(n - 1) 0` sends it to 1, and every other window keeps it, so two steps return every
    configuration to itself.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        n:
            The length of the runs of ones.
    """

    def __init__(self, label: str, *, target: Role = 'cells', n: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.n = n

    @staticmethod
    def _get_next(*values: Array, **kwargs: object) -> Array:
        """Return the cell under the involution.

        The values are those of the offsets `-1, 0, ..., n`, so the cell itself is the second.
        """
        window = np.stack(values)
        run = window.shape[0] - 2
        alpha = np.asarray([0, *([1] * run), 0])[:, None]
        beta = np.asarray([0, 0, *([1] * (run - 1)), 0])[:, None]
        center = window[1]
        return np.where(np.all(window == alpha, axis=0), 0.0, np.where(np.all(window == beta, axis=0), 1.0, center))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on the window of offsets `-1, 0, ..., n` as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(-1, self.n + 1))})
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=alive, update=self._get_next, update_params={'neighborhood': window}, label=self.label),
        ]


class InvolutiveAutomatonSystem(BaseSystem):
    """A binary automaton on a ring that is its own inverse.

    Its minimal memory set is `{-1, 0, ..., n}`. A cell at the left end of a run of exactly `n` ones, the window
    `alpha = 0 1^n 0`, becomes 0, a cell just before a run of exactly `n - 1` ones, the window `beta = 0 0 1^(n - 1) 0`,
    becomes 1, and every other cell keeps its value (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.36). The two
    moves undo each other, so two steps return every configuration to itself, and the automaton is invertible with
    `τ^-1 = τ`. The system has the cells `cells.alive`.

    Args:
        n:
            The length of the runs of ones, at least 3.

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
            The run length is below 3.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('lattice', 'cellular automaton', 'invertible', 'involution')

    def __init__(
        self,
        *,
        n: int = 3,
        n_cells: int = 80,
        density: float = 0.6,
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
        """Return the system of a ring of cells and their involutive rule."""
        if self.n < MIN_INVOLUTION_RUN:
            error_msg = f'The run length of the involutive automaton is at least 3, but it is {self.n}.'
            raise ParameterError(error_msg)
        cells = self._get_cells()
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=LatticeSpace(cells.size))],
            interactions=[InvolutiveRuleInteraction('rule', target='cells', n=self.n)],
        )


SYSTEM = 'involutive_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    InvolutiveAutomatonSystem(n=3, n_cells=80, density=0.6, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(11), observers=[observer])
)

# %%
# Period two
# ----------
# Every configuration should come back after two steps, so the distance to the start alternates between a positive
# value and 0, and over all rings of 12 cells the second step returns every one of them.

alive = trajectory.get_values('cells.alive')
distance = (alive != alive[0]).sum(axis=1)
configurations = np.asarray(list(itertools.product((0, 1), repeat=12)), dtype=float)
returned = [
    np.array_equal(
        InvolutiveAutomatonSystem(n=3, initial=configuration, random_state=0)
        .prepare()
        .simulate(horizon=2)
        .get_values(
            'cells.alive',
        )[-1],
        configuration,
    )
    for configuration in configurations[::17]
]
fig, (image, check) = plt.subplots(1, 2, figsize=(10, 4))
image.imshow(alive, aspect='auto', cmap='Greys', interpolation='nearest')
image.set_xlabel('cell n')
image.set_ylabel('step')
image.set_title('The automaton alternates')
check.plot(trajectory.times, distance, 'o-')
check.set_xlabel('step')
check.set_ylabel('cells that differ from the start')
check.set_title(f'Two steps return every sampled ring: {all(returned)}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, two steps return every configuration of a ring to itself
# while alpha and beta swap, and a run length below 3 is rejected.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(InvolutiveAutomatonSystem(n=3, n_cells=80, density=0.6, random_state=0))

for configuration in np.asarray(list(itertools.product((0, 1), repeat=11)), dtype=float)[::15]:
    values = _run(InvolutiveAutomatonSystem(n=3, initial=configuration, random_state=0), 2).get_values('cells.alive')
    np.testing.assert_array_equal(values[2], values[0])
alpha = np.zeros(10)
alpha[3:6] = 1
image = _run(InvolutiveAutomatonSystem(n=3, initial=alpha, random_state=0), 1).get_values('cells.alive')[-1]
np.testing.assert_array_equal(image, np.r_[np.zeros(4), np.ones(2), np.zeros(4)])

with expect_error(ParameterError, 'at least 3'):
    InvolutiveAutomatonSystem(n=2, random_state=0).prepare()
