"""Cyclic cellular automaton of excitable media."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

MIN_LEVELS = 2
VON_NEUMANN = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class CyclicCellElement(Element):
    """Cell of Griffeath's cyclic cellular automaton, with `n_levels` levels.

    The levels follow each other in a cycle.

    A cell moves from level `k` to level `k + 1` modulo `n_levels` when at least `threshold` of its neighbours hold that
    level, by the local rule of `CyclicCellularAutomatonSystem`, so every level eats its predecessor and random initial
    levels organize into spiral waves.

    Args:
        label:
            The label of the cell or the lattice group.

        level:
            The initial level, from 0 to `n_levels - 1`.

        n_levels:
            The number of levels.

        threshold:
            The number of neighbours at the following level that advance a cell.

        space:
            The lattice of the cells, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import CyclicCellElement
        >>> CyclicCellElement('cell').n_levels
        14.0
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[object, NN] = 0,
        n_levels: Annotated[float, RealSet.open(0, oo)] = 14.0,
        threshold: Annotated[float, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.level = level
        self.n_levels = n_levels
        self.threshold = threshold


class CyclicAdvanceInteraction(Interaction):
    """Advance of the cells of Griffeath's cyclic automaton around their cycle of levels.

    A cell moves from level `k` to level `k + 1` modulo `n_levels` when at least `threshold` of its von Neumann
    neighbours hold that level, with `n_levels` and `threshold` the parameters of its cell.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `level` the rule updates.

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import CyclicAdvanceInteraction
        >>> CyclicAdvanceInteraction('advance', target='cells').target
        'cells'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _advance_cyclically(
        level: Array,
        *around: Array,
        n_levels: float | Array,
        threshold: float | Array,
        **kwargs: object,
    ) -> Array:
        """Return the next levels, one step around the cycle.

        A cell steps where enough neighbours hold the following level.
        """
        following = np.mod(level + 1, n_levels)
        successors = sum((item == following).astype(float) for item in around)
        return np.where(successors >= threshold, following, level)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the advance of the levels as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        level = context.target.level
        self.laws_: list[BaseLaw] = [
            UpdateLaw(level, self._advance_cyclically, neighborhood=VON_NEUMANN, label=self.label),
        ]


class CyclicCellularAutomatonSystem(BaseSystem):
    """Griffeath's cyclic cellular automaton.

    Its random levels organize into spiral waves.

    Every cell of a lattice holds one of `n_levels` levels, which follow each other in a cycle, and moves to the
    following level when at least `threshold` of its von Neumann neighbours hold it. The levels are `cells.level`.

    Args:
        shape:
            The number of rows and columns.

        n_levels:
            The number of levels.

        threshold:
            The number of von Neumann neighbours at the following level that advance a cell.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Griffeath 1988
        - Fisch, Gravner, and Griffeath 1991
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import CyclicCellularAutomatonSystem
        >>> CyclicCellularAutomatonSystem(shape=(10, 10), n_levels=8).prepare().system_.elements[0].n_levels
        8
    """

    _topics = ('lattice', 'excitable media', 'spirals', 'cellular automaton')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        n_levels: int = 14,
        threshold: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 200.0,
        dt: float | None = 1.0,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.shape = shape
        self.n_levels = n_levels
        self.threshold = threshold

    def _check(self) -> None:
        """Raise an error for a shape, a number of levels, or a threshold the system cannot take.

        Raises:
            ValidationError:
                The shape is no positive sizes, there are fewer than two levels, or the threshold is not positive,
                named in the message.
        """
        super()._check()
        if not all(isinstance(size, int | np.integer) and size > 0 for size in self.shape):
            error_msg = f'The shape of the system {self.label!r} must be positive sizes, not {self.shape!r}.'
            raise ValidationError(error_msg)
        if not isinstance(self.n_levels, int | np.integer) or self.n_levels < MIN_LEVELS:
            error_msg = (
                f'The n_levels of the system {self.label!r} must be an integer of at least 2, not {self.n_levels!r}.'
            )
            raise ValidationError(error_msg)
        if self.threshold <= 0:
            error_msg = f'The threshold of the system {self.label!r} must be positive, not {self.threshold!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the lattice of cells with random levels and the rule that advances them."""
        super()._prepare(context)
        shape = tuple(self.shape)
        levels = check_random_state(self.random_state).integers(0, self.n_levels, size=shape).astype(float)
        self.system_ = System(
            self.label,
            elements=[
                CyclicCellElement(
                    'cells',
                    level=levels,
                    n_levels=self.n_levels,
                    threshold=self.threshold,
                    space=LatticeSpace(shape),
                ),
            ],
            interactions=[
                CyclicAdvanceInteraction('advance', target='cells'),
            ],
        )
