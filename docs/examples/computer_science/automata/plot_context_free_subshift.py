"""
# Context-free subshift

The cells sit on a ring of 60 cells and hold 0, 1, or 2, in a configuration where every block `0 1^h 2^k 0` between
consecutive zeros has `h = k`. The subshift is not sofic, since no finite graph can match the counts of ones and twos.
Every step proposes to change every cell, in a random order, to one of the two other symbols, and rejects the changes
that would break a block, so the chain samples the admissible rings uniformly.
"""

# %%
# The space-time image shows the ring at every step, starting from balanced blocks `0 1^h 2^h`.

import itertools
import re
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, LatticeSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

SYMBOLS = 3
BALANCED_BLOCK = 0.5


class TernaryCellElement(Element):
    """Cell of a subshift over the alphabet `{0, 1, 2}`.

    An example is the context-free subshift. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        symbol:
            The initial symbol, 0, 1, or 2, or one symbol per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        symbol: Annotated[float | Array, {0, 1, 2}] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.symbol = symbol


class ContextFreeMoveInteraction(Interaction):
    """Random moves of a ring of symbols that stay in the context-free subshift.

    Every step proposes to change every cell, in a random order, to one of the two other symbols, and rejects the
    changes that would leave a block `0 1^h 2^k 0` with `h != k`. The moves sample the admissible rings uniformly.

    Args:
        label:
            The label of the interaction.

        target:
            The cells of the ring, whose state `symbol` the moves change.

        n_cells:
            The number of cells of the ring.
    """

    def __init__(self, label: str, *, target: Role = 'cells', n_cells: int = 60) -> None:
        super().__init__(label)
        self.target = target
        self.n_cells = n_cells

    @staticmethod
    def _is_balanced(word: Array) -> bool:
        """Return whether a word over `{1, 2}` between two zeros is no block `1^h 2^k` with `h != k`."""
        if np.any(np.diff(word) < 0):
            return True
        ones = int(np.sum(word == 1))
        return ones == word.size - ones

    @staticmethod
    def _is_context_free(ring: Array) -> bool:
        """Return whether a ring of symbols holds no block `0 1^h 2^k 0` with `h != k` between consecutive zeros."""
        zeros = np.flatnonzero(ring == 0)
        if zeros.size == 0:
            return True
        rolled = np.roll(ring, -int(zeros[0]))
        bounds = [*(zeros - zeros[0]).tolist(), ring.size]
        return all(
            ContextFreeMoveInteraction._is_balanced(rolled[start + 1 : end])
            for start, end in itertools.pairwise(bounds)
        )

    @staticmethod
    def _get_move(*values: Array, random: Array, **kwargs: object) -> Array:
        """Return the cell changed to another random symbol, unless the ring would leave the subshift."""
        window = np.stack(values)
        size = (window.shape[0] + 1) // 2
        center = window[size - 1]
        proposals = (center + 1 + np.floor(2 * random)) % SYMBOLS
        following = center.copy()
        for row in range(window.shape[1]):
            ring = window[size - 1 :, row].copy()
            ring[0] = proposals[row]
            if ContextFreeMoveInteraction._is_context_free(ring):
                following[row] = proposals[row]
        return following

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the moves, which read every cell of the ring from both sides, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        ring = Neighborhood(
            'lattice',
            {'offsets': tuple((offset,) for offset in range(1 - self.n_cells, self.n_cells))},
        )
        symbol = context.target.symbol
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=symbol,
                update=self._get_move,
                update_params={'neighborhood': ring, 'stochastic': True},
                label=self.label,
            ),
        ]


class ContextFreeSubshiftSystem(BaseSystem):
    """A Markov chain on the context-free subshift.

    The subshift holds the ternary rings where every block `0 1^h 2^k 0` has `h = k`.

    The subshift is not sofic, since a finite graph cannot match the counts of ones and twos (Ceccherini-Silberstein and
    Coornaert 2023, Exercise 6.80). Every step proposes to change every cell of the ring, in a random order, to one of
    the two other symbols, and rejects the changes that would leave the subshift, so the chain samples its admissible
    rings uniformly. It starts from blocks `0 1^h 2^h`, with `h` drawn from a geometric law. The system has the symbols
    `cells.symbol`.

    Args:
        n_cells:
            The number of cells of the ring.

        initial:
            The initial symbols, an admissible ring, or `None` for random balanced blocks.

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
            The initial ring is not admissible.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('subshift', 'context-free', 'Monte Carlo', 'not sofic')

    def __init__(
        self,
        *,
        n_cells: int = 60,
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
        self.n_cells = n_cells
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of balanced blocks and its random moves."""
        if self.initial is None:
            generator = check_random_state(self.random_state)
            blocks: list[float] = []
            while len(blocks) < self.n_cells:
                height = int(generator.geometric(BALANCED_BLOCK))
                blocks += [0.0] + [1.0] * height + [2.0] * height
            symbols = np.zeros(self.n_cells)
            cut = max(index for index in range(self.n_cells + 1) if index == len(blocks) or blocks[index] == 0)
            symbols[:cut] = blocks[:cut]
        else:
            symbols = np.asarray(self.initial, dtype=float)
        if not ContextFreeMoveInteraction._is_context_free(symbols):
            error_msg = f'The initial ring {symbols.tolist()} holds a block 0 1^h 2^k 0 with h != k.'
            raise ParameterError(error_msg)
        return System(
            self.label,
            elements=[TernaryCellElement('cells', symbol=symbols, space=LatticeSpace(self.n_cells))],
            interactions=[ContextFreeMoveInteraction('moves', target='cells', n_cells=self.n_cells)],
            solver=LatticeSolver(schedules={'moves': 'random-sequential'}),
        )


SYSTEM = 'context_free_subshift'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    ContextFreeSubshiftSystem(n_cells=60, random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(51), observers=[observer])
)

# %%
# Blocks and symbols
# ------------------
# No visited ring should hold an unbalanced block `0 1^h 2^k 0`. Blocks between zeros that hold the factor `21` escape
# the constraint, so they spread as the chain mixes, and the frequencies of the three symbols move away from those of
# the balanced start.

symbols = trajectory.get_values('cells.symbol').astype(int)
pattern = re.compile('1*2*')


def unbalanced(ring):
    zeros = np.flatnonzero(ring == 0)
    if zeros.size == 0:
        return 0
    blocks = ''.join(map(str, np.roll(ring, -zeros[0])))[1:].split('0')
    return sum(1 for block in blocks if pattern.fullmatch(block) and block.count('1') != block.count('2'))


fig, (image, check) = plt.subplots(1, 2, figsize=(10, 4))
image.imshow(symbols, aspect='auto', cmap='viridis', interpolation='nearest')
image.set_xlabel('cell n')
image.set_ylabel('step')
image.set_title('Rings of the context-free subshift')
for symbol in range(3):
    check.plot(trajectory.times, (symbols == symbol).mean(axis=1), label=f'symbol {symbol}')
check.set_xlabel('step')
check.set_ylabel('frequency')
check.set_title(f'Unbalanced blocks visited: {sum(unbalanced(ring) for ring in symbols)}')
check.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the chain only visits rings without unbalanced blocks and
# changes them, and an inadmissible initial ring is rejected.

BLOCK = re.compile('1*2*')


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


def _blocks_balanced(ring):
    """Return whether every block between consecutive zeros of a ring is no `1^h 2^k` with `h != k`."""
    zeros = np.flatnonzero(ring == 0)
    if zeros.size == 0:
        return True
    text = ''.join(str(int(symbol)) for symbol in np.roll(ring, -zeros[0]))
    blocks = text[1:].split('0')
    return all(block.count('1') == block.count('2') for block in blocks if BLOCK.fullmatch(block))


check_system(ContextFreeSubshiftSystem(n_cells=60, random_state=0))
values = _run(ContextFreeSubshiftSystem(n_cells=40, random_state=0), 30).get_values('cells.symbol')
assert all(_blocks_balanced(ring) for ring in values)
assert (values[-1] != values[0]).any()
with expect_error(ParameterError, 'h != k'):
    ContextFreeSubshiftSystem(n_cells=5, initial=[0, 1, 0, 0, 0], random_state=0).prepare()
