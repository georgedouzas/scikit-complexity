"""
# Golden mean shift

The cells sit on a ring, the cyclic group of order 200, and start empty. Every step visits them in a random order,
and each proposes to flip, which it does unless a one would sit next to another one. The chain samples the golden mean
shift, the configurations without two adjacent ones, whose number grows as the power of the golden ratio.
"""

# %%
# The space-time image shows the ring at every step, the oldest at the top, with ones never side by side.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.analysis import automaton
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, LatticeSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, Subshift

GOLDEN_MEAN = Subshift(Neighborhood('lattice', {'offsets': ((0,), (1,))}), ((1, 1),))
FLIP_PROBABILITY = 0.5
THREE_CELLS = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


class GoldenCellElement(Element):
    """Cell of the golden mean shift, whose state `alive` is 0 or 1.

    Its configurations hold no two adjacent ones. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        alive:
            The initial value, 0 or 1, or one value per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        alive: Annotated[float | Array, GOLDEN_MEAN] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.alive = alive


class GoldenMeanMoveInteraction(Interaction):
    """Random flips of binary cells that never put two ones side by side.

    Every step proposes to flip every cell, in a random order, with probability one half, and rejects the flips that
    would put a one next to another one.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the flips change.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _get_move(left: Array, center: Array, right: Array, *, random: Array, **kwargs: object) -> Array:
        """Return the cell flipped with probability one half, unless a 1 would sit next to another 1."""
        flipped = np.where(random < FLIP_PROBABILITY, 1.0 - center, center)
        blocked = (flipped == 1) & ((left == 1) | (right == 1))
        return np.where(blocked, center, flipped)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flips, one cell after the other, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=self._get_move,
                update_params={'neighborhood': THREE_CELLS, 'stochastic': True},
                label=self.label,
            ),
        ]


class SubshiftsSystem(BaseSystem):
    """A Markov chain on the golden mean shift.

    The shift holds the configurations of a ring that never hold two adjacent ones.

    The ring is the cyclic group of order `n_cells`, a periodic lattice. It starts empty, and every step proposes to
    flip every cell in a random order, rejecting the flips that would put two ones side by side. The chain samples the
    admissible configurations, whose number grows as the power of the golden ratio. The system has the cells
    `cells.alive`.

    Args:
        n_cells:
            The number of cells of the ring, the order of the cyclic group.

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
        - Ceccherini-Silberstein and Coornaert 2023
        - Lind and Marcus 1995
    """

    _topics = ('group', 'subshift', 'golden mean', 'Markov chain')

    def __init__(
        self,
        *,
        n_cells: int = 200,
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
        self.n_cells = n_cells

    def _build_system(self) -> System:
        """Return the system of an empty ring of the golden mean shift and its random flips."""
        return System(
            self.label,
            elements=[GoldenCellElement('cells', space=LatticeSpace(self.n_cells))],
            interactions=[GoldenMeanMoveInteraction('flips', target='cells')],
            solver=LatticeSolver(schedules={'flips': 'random-sequential'}),
        )


SYSTEM = 'subshifts'

system = SubshiftsSystem(n_cells=200)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(51), observers=[observer])

# %%
# Density and entropy
# -------------------
# The chain proposes symmetric moves and rejects the forbidden ones, so it samples every admissible configuration with
# the same probability. The density of ones should approach `(5 - sqrt 5) / 10`, about 0.276, the frequency of ones
# of the measure of maximal entropy, and no configuration should ever hold a forbidden pattern. The entropy of the
# words of length `n` approaches the logarithm of the golden ratio.

alive = trajectory.get_values('cells.alive')
admissible = all(
    automaton(
        system,
        kind='admissible',
        kind_params={'configuration': row.astype(int)},
    ).admissible
    for row in alive
)
lengths = np.arange(2, 31, 4)
windows = [LatticeSpace(int(length), boundary='fixed') for length in lengths]
entropies = automaton(system, kind='entropy', kind_params={'windows': windows}).entropy
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(trajectory.times, alive.mean(axis=1), label='density of ones')
left.axhline((5 - np.sqrt(5)) / 10, linestyle='--', color='gray', label='maximal entropy')
left.set_xlabel('step')
left.set_ylabel('density of ones')
left.set_title(f'Every frame admissible: {admissible}')
left.legend()
right.plot(lengths, entropies, 'o-', label='$\\log_2 |X_n| / n$')
right.axhline(np.log2((1 + np.sqrt(5)) / 2), linestyle='--', color='gray', label='$\\log_2 \\varphi$')
right.set_xlabel('word length $n$')
right.set_ylabel('entropy per cell (bits)')
right.set_title('Entropy of the golden mean shift')
right.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Markov chain on the golden mean shift never puts two
# ones side by side and fills about a fifth of the cells.


def _run(system, until):
    """Return the system of the components of a ready-made system and its trajectory, seeded with 0 when unset."""
    prepared = system.prepare()
    if prepared.get_params(deep=False).get('random_state', 0) is None:
        prepared = prepared.set_params(random_state=0)
    return prepared.system_, prepared.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(SubshiftsSystem(n_cells=200))
composite, trajectory = _run(SubshiftsSystem(n_cells=100), 30)
alive = trajectory.get_values('cells.alive')
configurations = ({'configuration': row.astype(int)} for row in alive)
analyses = (automaton(composite, kind='admissible', kind_params=params) for params in configurations)
assert all(analysis.admissible for analysis in analyses)
assert 0.1 < alive[-10:].mean() < 0.4
