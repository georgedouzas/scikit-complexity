"""Drive compiled for a lattice state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable

import numpy as np

from ...types import Array
from ._base import BaseKernel
from ._rule_kernel import _Arguments, _LatticeState
from ._run_state import RunState

NO_ARGUMENTS = _Arguments()


class DriveKernel(BaseKernel):
    """A kernel of a Python function that changes a whole state on a lattice at once.

    The function receives the array of the state in the shape of the lattice, with the components of a member on a last
    axis, and the keywords of every rule of an `UpdateLaw`: the parameters by name, `time`, `space`, `degree`, which is
    `None`, and `random`, the generator for a stochastic drive and `None` otherwise. It runs between the steps of a
    cascade or of a local rule. It drops grains on a sandpile, lights fires in a forest, and plants seeds on a field.

    Read more in the user guide, under Extend the library.

    Args:
        owner:
            The path of the component that declares the drive.

        target:
            The lattice state the drive changes.

        function:
            The function of the state's array in lattice shape.

        arguments:
            The parameters the function receives by keyword.

        stochastic:
            Whether the function draws numbers, so that it receives the random generator as `random`.

        score:
            The function of the array of the state and the keywords that gives the score of every row, or `None`.

    See Also:
        CascadeKernel: Runs a drive, then relaxes the lattice.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.components.laws.utils import relax
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> def drop(h, *, random, **kwargs):
        ...     return h + (np.arange(h.size) == random.integers(h.size))
        >>> def laws(s):
        ...     grain = UpdateLaw(s.target.h, drop, arrays=True, stochastic=True)
        ...     topple = UpdateLaw(s.target.h, lambda h, **kwargs: np.where(h >= 2, h - 2, h), arrays=True)
        ...     cascade = relax(s.target.h, topple, lambda h: bool((h < 2).all()), drive=grain)
        ...     return [UpdateLaw(s.target.h, cascade, label='avalanche')]
        >>> pile = Element('pile', values={'h': [0.0, 1.0, 0.0]}, space=LatticeSpace(3))
        >>> avalanche = Interaction('avalanche', roles={'target': 'pile'}, laws=laws)
        >>> system = System(elements=[pile], interactions=[avalanche])
        >>> kernel = system.prepare().simulate(horizon=0).problem.lattice[0].drive[0]
        >>> type(kernel).__name__, kernel.stochastic
        ('DriveKernel', True)
    """

    values_: None

    def __init__(
        self,
        owner: str,
        target: _LatticeState,
        function: Callable[..., object],
        arguments: _Arguments = NO_ARGUMENTS,
        *,
        stochastic: bool = False,
        score: Callable[..., object] | None = None,
    ) -> None:
        self.owner = owner
        self.target = target
        self.function = function
        self.arguments = arguments
        self.stochastic = stochastic
        self.score = score

    @property
    def targets(self) -> tuple[_LatticeState, ...]:
        """Lattice states the drive changes."""
        return (self.target,)

    def _get_keywords(self, t: float, x: Array, p: Array, random: np.random.Generator | None) -> dict[str, object]:
        """Return the keywords the functions receive."""
        shape = self.target.shape
        parameters = {
            name: np.reshape(value, shape) if np.size(value) == self.target.size and np.ndim(value) else value
            for name, value in self.arguments.get_values(x, p).items()
        }
        return {**parameters, 'time': t, 'space': self.target.space, 'degree': None, 'random': random}

    def read_score(self, t: float, x: Array, p: Array) -> object:
        """Return the score of every row of the state.

        Args:
            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

        Returns:
            scores:
                The value of the score function, or `None` for a drive without one.
        """
        if self.score is None:
            return None
        values = np.reshape(x[self.target.sites].copy(), self.target.shape)
        return self.score(values, **self._get_keywords(t, x, p, None))

    def _apply(self, inputs: RunState | None) -> None:
        """Update the state vector of the state in place by one application of the drive."""
        self.values_ = None
        state = self._get_state_of(inputs)
        x, p = state.x, state.p
        shape = self.target.shape if self.target.components == 1 else (*self.target.shape, self.target.components)
        keywords = self._get_keywords(state.t, x, p, state.random_state if self.stochastic else None)
        values = np.reshape(x[self.target.sites].copy(), shape)
        result = self.function(values, **keywords)
        x[self.target.sites] = np.broadcast_to(np.asarray(result, dtype=float), shape).ravel()
