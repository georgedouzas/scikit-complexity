"""Define the types of the stochastic processes.

The types are the matrices of their sources.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression

from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, where
from skcomplex.core.types import Role

type Matrix = Sequence[Sequence[float]]


CHAIN = ((0.9, 0.1), (0.4, 0.6))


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


__all__: list[str] = [
    'CHAIN',
    'MarkovChainInteraction',
    'Matrix',
]
