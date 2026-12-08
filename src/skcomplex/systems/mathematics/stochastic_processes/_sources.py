"""Stochastic process systems of Markov and hidden Markov sources of symbols."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, Expression

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from .types import Matrix

CHAIN = ((0.9, 0.1), (0.4, 0.6))
EMISSION = ((0.7, 0.3), (0.2, 0.8))


class HiddenMarkovSourceElement(Element):
    """Source of symbols emitted from the states of a hidden Markov chain.

    Args:
        label:
            The label of the source.

        hidden:
            The initial hidden state.

        symbol:
            The initial symbol.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import HiddenMarkovSourceElement
        >>> HiddenMarkovSourceElement('source', hidden=1).hidden
        1
    """

    def __init__(self, label: str, *, hidden: Annotated[float, NN] = 0, symbol: Annotated[float, NN] = 0) -> None:
        super().__init__(label)
        self.hidden = hidden
        self.symbol = symbol


class MarkovSourceElement(Element):
    """Source of symbols `0` to `n - 1`.

    Args:
        label:
            The label of the source.

        symbol:
            The initial symbol.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import MarkovSourceElement
        >>> MarkovSourceElement('source', symbol=1).symbol
        1
    """

    def __init__(self, label: str, *, symbol: Annotated[float, NN] = 0) -> None:
        super().__init__(label)
        self.symbol = symbol


class MarkovChainInteraction(Interaction):
    """A Markov chain that draws the next value of a discrete state from the row of a transition matrix.

    The value after `i` is `j` with probability `P_ij`. With an emission matrix `E`, a second state, the symbol, is
    drawn in the same step from the row of `E` that the new value selects, as a hidden Markov chain emits its symbols.

    Args:
        label:
            The label of the interaction.

        target:
            The element that holds the state and, with an emission matrix, the symbol.

        transition:
            The transition matrix `P`, one row and one column per value, with rows that sum to 1.

        emission:
            The emission matrix `E`, one row per value of the state and one column per symbol, or `None` for none.

        state:
            The name of the state the chain moves.

        observed:
            The name of the symbol the emissions draw.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import MarkovChainInteraction
        >>> MarkovChainInteraction('chain', target='source', transition=((0.5, 0.5), (0.1, 0.9))).state
        'symbol'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'source',
        transition: Matrix = CHAIN,
        emission: Matrix | None = None,
        state: str = 'symbol',
        observed: str = 'symbol',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.transition = transition
        self.emission = emission
        self.state = state
        self.observed = observed

    @staticmethod
    def _draw_row(name: str, matrix: Matrix, value: Expression) -> Expression:
        """Return the index drawn from the row of a matrix that a value selects."""
        weights = [
            sum(where(value == row, matrix[row][column], 0) for row in range(len(matrix)))
            for column in range(len(matrix[0]))
        ]
        return draw(name, 'categorical', weights=weights)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of the next value and, with an emission matrix, of the symbol as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        state = getattr(context.target, self.state)
        following = self._draw_row(f'{self.label}_{self.state}', self.transition, state)
        self.laws_: list[BaseLaw] = [UpdateLaw(state, following)]
        if self.emission is not None:
            observed = getattr(context.target, self.observed)
            emitted = self._draw_row(f'{self.label}_{self.observed}', self.emission, following)
            self.laws_.append(UpdateLaw(observed, emitted))


class MarkovSourceSystem(BaseSystem):
    """A Markov source.

    Each symbol of the sequence depends on the one before it.

    The symbol after `i` is `j` with probability `P_ij`. The entropy rate of the source is `h = -Σ_i π_i Σ_j P_ij log2
    P_ij` bits per symbol, where `π` is the stationary distribution of the chain, and the block entropies of the
    sequence approach it from above. The system has the symbols `source.symbol`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        transition:
            The transition matrix `P`, one row and one column per symbol, with rows that sum to 1.

        symbol:
            The initial symbol.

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
        - Lindgren 2024

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import MarkovSourceSystem
        >>> MarkovSourceSystem(random_state=0).prepare().simulate(horizon=5).get_values('source.symbol').tolist()
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    """

    _horizon = np.arange(301.0)

    _topics = ('markov chain', 'information theory', 'entropy rate', 'discrete map')

    def __init__(
        self,
        *,
        transition: Matrix = CHAIN,
        symbol: int = 0,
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
        self.transition = transition
        self.symbol = symbol

    def _build_system(self) -> System:
        """Return the system of the source and its chain."""
        return System(
            self.label,
            elements=[MarkovSourceElement('source', symbol=self.symbol)],
            interactions=[MarkovChainInteraction('chain', target='source', transition=self.transition)],
        )


class HiddenMarkovSourceSystem(BaseSystem):
    """A hidden Markov source.

    Its symbols are emitted at random from the states of a hidden Markov chain.

    The hidden state follows the transition matrix `P`, and in hidden state `i` the source emits symbol `j` with
    probability `E_ij`. The frequency of symbol `j` is `Σ_i π_i E_ij` for the stationary distribution `π` of the hidden
    chain, and the symbols alone are not a Markov chain of any finite order in general. The system has the hidden states
    `source.hidden` and the symbols `source.symbol`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        transition:
            The transition matrix `P` of the hidden chain.

        emission:
            The emission matrix `E`, one row per hidden state and one column per symbol.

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
        - Lindgren 2024

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import HiddenMarkovSourceSystem
        >>> HiddenMarkovSourceSystem().prepare().states_
        ('source.hidden', 'source.symbol')
    """

    _horizon = np.arange(301.0)

    _topics = ('hidden markov system', 'information theory', 'markov chain', 'discrete map')

    def __init__(
        self,
        *,
        transition: Matrix = CHAIN,
        emission: Matrix = EMISSION,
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
        self.transition = transition
        self.emission = emission

    def _build_system(self) -> System:
        """Return the system of the source and its hidden chain."""
        chain = MarkovChainInteraction(
            'chain',
            target='source',
            transition=self.transition,
            emission=self.emission,
            state='hidden',
            observed='symbol',
        )
        return System(self.label, elements=[HiddenMarkovSourceElement('source')], interactions=[chain])
