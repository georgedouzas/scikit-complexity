"""Automata on free groups beyond the Garden of Eden theorem.

They are Muller's automaton, a linear one, and Life in a tree.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.automata import CayleySpace
from ._binary_cell import BinaryCellElement
from ._generator_neighborhood import GeneratorNeighborhood
from ._groups import free_group
from ._life_rule import LifeRuleInteraction

FREE_GENERATORS = GeneratorNeighborhood(('a', 'b'), center=False)
TREE_RANK = 4
MIN_MODULUS = 2


class PairCellElement(Element):
    """Cell of an automaton over the product `H x H` of the integers modulo `n`.

    For a prime `n` the product is `K^2`. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        first:
            The initial first coordinate, an integer from 0 to `n - 1`, or one per cell.

        second:
            The initial second coordinate, an integer from 0 to `n - 1`, or one per cell.

        space:
            The space with one cell on every site, such as a group, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import PairCellElement
        >>> PairCellElement('cell', first=1).first
        1
    """

    def __init__(
        self,
        label: str,
        *,
        first: Annotated[float | Array, ZZ] = 0,
        second: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.first = first
        self.second = second


class MullerRuleInteraction(Interaction):
    """Muller's rule on pairs, `p1(x(ga)) + p2(x(gb)) + p1(x(ga^-1)) + p2(x(gb^-1))`.

    The projections are `p1(h, k) = (h, 0)` and `p2(h, k) = (k, 0)`, and the sum is taken modulo the order of the
    cyclic group, so every image lies in `H x {0}`.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on the free group, whose states `first` and `second` the rule updates.

        modulus:
            The order `n` of the cyclic group `H`.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import MullerRuleInteraction
        >>> MullerRuleInteraction('rule', target='cells', modulus=3).modulus
        3
    """

    def __init__(self, label: str, *, target: Role = 'cells', modulus: int = 2) -> None:
        super().__init__(label)
        self.target = target
        self.modulus = modulus

    def _get_function(self) -> Callable[..., tuple[Array, Array]]:
        """Return the rule on the pairs at `a`, `a^-1`, `b`, and `b^-1`."""
        modulus = self.modulus

        def muller(*values: Array, **kwargs: object) -> tuple[Array, Array]:
            first, second = values[:4], values[4:]
            total = first[0] + first[1] + second[2] + second[3]
            return total % modulus, np.zeros_like(total)

        return muller

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the pairs as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        states = (context.target.first, context.target.second)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(states, self._get_function(), neighborhood=FREE_GENERATORS, label=self.label),
        ]


class SurjectiveLinearRuleInteraction(Interaction):
    """Linear rule on pairs, `q1(x(ga)) + q1(x(ga^-1)) + q2(x(gb)) + q2(x(gb^-1))`.

    The maps are `q1(h, k) = (h, 0)` and `q2(h, k) = (0, h)`, over the field of a prime number of elements.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on the free group, whose states `first` and `second` the rule updates.

        modulus:
            The prime size of the field `K`.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import SurjectiveLinearRuleInteraction
        >>> SurjectiveLinearRuleInteraction('rule', target='cells', modulus=3).modulus
        3
    """

    def __init__(self, label: str, *, target: Role = 'cells', modulus: int = 2) -> None:
        super().__init__(label)
        self.target = target
        self.modulus = modulus

    def _get_function(self) -> Callable[..., tuple[Array, Array]]:
        """Return the rule on the pairs at `a`, `a^-1`, `b`, and `b^-1`."""
        modulus = self.modulus

        def linear(*values: Array, **kwargs: object) -> tuple[Array, Array]:
            first = values[:4]
            return (first[0] + first[1]) % modulus, (first[2] + first[3]) % modulus

        return linear

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the pairs as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        states = (context.target.first, context.target.second)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(states, self._get_function(), neighborhood=FREE_GENERATORS, label=self.label),
        ]


class MullerAutomatonSystem(BaseSystem):
    """Muller's automaton on the free group F2, pre-injective but not surjective.

    The alphabet is `A = H x H` for the cyclic group `H` of order `modulus`, and every cell becomes `p1(x(ga)) +
    p2(x(gb)) + p1(x(ga^-1)) + p2(x(gb^-1))`, where `p1(h, k) = (h, 0)` and `p2(h, k) = (k, 0)` (Ceccherini-Silberstein
    and Coornaert 2023, Section 5.11). The image lies in `H x {0}`, so the automaton is not surjective, yet two
    configurations that differ on a finite set have different images, so it is pre-injective, which the Garden of Eden
    theorem forbids on amenable groups. For a prime modulus it is the linear automaton over `K^2` of Section 8.10. Cells
    on the boundary of the ball read 0 outside it. The system has the coordinates `cells.first` and `cells.second`.

    `simulate()` runs to time 10 in frames 1 apart by default.

    Args:
        radius:
            The radius of the ball of F2.

        modulus:
            The order of `H`, at least 2.

        initial:
            The initial pairs, an array of shape `(sites, 2)`, or `None` for random ones.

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
            The modulus is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import MullerAutomatonSystem
        >>> MullerAutomatonSystem(radius=2, random_state=0).prepare().simulate(horizon=1).get_values(
        ...     'cells.first'
        ... ).shape
        (2, 17)
    """

    _horizon = np.arange(11.0)

    _topics = ('group', 'cellular automaton', 'free group', 'Garden of Eden')

    def __init__(
        self,
        *,
        radius: int = 5,
        modulus: int = 2,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('first_mean', group='cells', variable='first'),
            Observable('second_mean', group='cells', variable='second'),
        ),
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
        self.radius = radius
        self.modulus = modulus
        self.initial = initial

    def _get_pairs(self, space: BaseSpace) -> Array:
        """Return the initial pairs, one row of two coordinates per site, random modulo the modulus by default."""
        if self.modulus < MIN_MODULUS:
            error_msg = f'The order of the cyclic group H is at least 2, but it is {self.modulus}.'
            raise ParameterError(error_msg)
        size = space.prepare().size_
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float).reshape(size, 2)
        return check_random_state(self.random_state).integers(0, self.modulus, (size, 2)).astype(float)

    def _build_system(self) -> System:
        """Return the system of pairs on a ball of the free group of rank 2 and Muller's rule."""
        space = CayleySpace(free_group(2), ball=self.radius)
        pairs = self._get_pairs(space)
        return System(
            self.label,
            elements=[PairCellElement('cells', first=pairs[:, 0], second=pairs[:, 1], space=space)],
            interactions=[MullerRuleInteraction('rule', target='cells', modulus=self.modulus)],
        )


class SurjectiveLinearAutomatonSystem(BaseSystem):
    """A linear automaton over `K^2` on the free group F2.

    It is surjective but not pre-injective. Every cell becomes `q1(x(ga)) + q1(x(ga^-1)) + q2(x(gb)) + q2(x(gb^-1))`,
    where `q1(h, k) = (h, 0)` and `q2(h, k) = (0, h)`, over the field of a prime number `modulus` of elements
    (Ceccherini-Silberstein and Coornaert 2023, Section 8.11). The configuration `(0, 1)` at the identity and 0
    elsewhere maps to 0, so the automaton is not pre-injective, while a preimage of every configuration is built by
    induction on the word length, so it is surjective, which the Garden of Eden theorem forbids on amenable groups.
    Cells on the boundary of the ball read 0 outside it. The system has the coordinates `cells.first` and
    `cells.second`.

    `simulate()` runs to time 10 in frames 1 apart by default.

    Args:
        radius:
            The radius of the ball of F2.

        modulus:
            The prime size of the field `K`.

        initial:
            The initial pairs, an array of shape `(sites, 2)`, or `None` for random ones.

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
            The modulus is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import SurjectiveLinearAutomatonSystem
        >>> SurjectiveLinearAutomatonSystem(
        ...     radius=2, random_state=0).prepare().simulate(horizon=1).get_values('cells.first').shape
        (2, 17)
    """

    _horizon = np.arange(11.0)

    _topics = ('group', 'cellular automaton', 'free group', 'linear', 'Garden of Eden')

    def __init__(
        self,
        *,
        radius: int = 5,
        modulus: int = 2,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('first_mean', group='cells', variable='first'),
            Observable('second_mean', group='cells', variable='second'),
        ),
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
        self.radius = radius
        self.modulus = modulus
        self.initial = initial

    def _get_pairs(self, space: BaseSpace) -> Array:
        """Return the initial pairs, one row of two coordinates per site, random modulo the modulus by default."""
        if self.modulus < MIN_MODULUS:
            error_msg = f'The order of the cyclic group H is at least 2, but it is {self.modulus}.'
            raise ParameterError(error_msg)
        size = space.prepare().size_
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float).reshape(size, 2)
        return check_random_state(self.random_state).integers(0, self.modulus, (size, 2)).astype(float)

    def _build_system(self) -> System:
        """Return the system of pairs on a ball of the free group of rank 2 and the linear rule."""
        space = CayleySpace(free_group(2), ball=self.radius)
        pairs = self._get_pairs(space)
        return System(
            self.label,
            elements=[PairCellElement('cells', first=pairs[:, 0], second=pairs[:, 1], space=space)],
            interactions=[SurjectiveLinearRuleInteraction('rule', target='cells', modulus=self.modulus)],
        )


class LifeInATreeSystem(BaseSystem):
    """The Game of Life on the free group F4, surjective but not pre-injective.

    The free group F4 is a tree of degree 8. The memory set is the identity and the generators `a`, `b`, `c`, `d` with
    their inverses, and a cell is alive after a step when the sum over the memory set is 3, or 4 with the cell alive,
    Conway's rule on the Cayley graph of F4 (Ceccherini-Silberstein and Coornaert 2023, Exercise 5.14). On the tree the
    automaton is surjective but not pre-injective, unlike Life on the plane, which is neither. Cells on the boundary of
    the ball read 0 outside it. The system has the cells `cells.alive`.

    `simulate()` runs to time 20 in frames 1 apart by default.

    Args:
        radius:
            The radius of the ball of F4.

        density:
            The probability that a cell starts alive, when no initial cells are given.

        initial:
            The initial cells, one per site, or `None` for random ones.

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

    Examples:
        >>> from skcomplex.systems.computer_science.automata import LifeInATreeSystem
        >>> LifeInATreeSystem(radius=2, random_state=0).prepare().simulate(horizon=1).get_values('cells.alive').shape
        (2, 65)
    """

    _horizon = np.arange(21.0)

    _topics = ('group', 'cellular automaton', 'life', 'free group', 'Garden of Eden')

    def __init__(
        self,
        *,
        radius: int = 4,
        density: float = 0.3,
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
        self.radius = radius
        self.density = density
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells on a ball of the free group of rank 4 and the rules of life."""
        space = CayleySpace(free_group(TREE_RANK), ball=self.radius)
        size = space.prepare().size_
        if self.initial is None:
            cells = np.asarray(check_random_state(self.random_state).random(size) < self.density, dtype=float)
        else:
            cells = np.asarray(self.initial, dtype=float)
        life = LifeRuleInteraction(
            'life',
            target='cells',
            born=(3,),
            survive=(2, 3),
            neighborhood=GeneratorNeighborhood(space.generators_, center=False),
        )
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=space)],
            interactions=[life],
        )
