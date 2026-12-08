"""Automata over infinite or group alphabets.

They are a self-indexed shift, power series, naturals, reals, and group values.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_gap import SymmetricGroup
from sage.all__sagemath_symbolics import RR, ZZ
from sage.groups.perm_gps.permgroup import PermutationGroup_generic

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PowerSeries, Role, check_random_state
from ..common.automata import CayleySpace, StateTranslationNeighborhood
from ._groups import free_group
from ._pascal_cell import PascalCellElement

RATIONAL_SERIES = PowerSeries()
FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})
NO_ELEMENT = -1


class GroupCellElement(Element):
    """Cell of an automaton whose alphabet is a group.

    It holds a group element by its number. The number is the site of the element in a group space, or its position in
    the list of a finite group, and a negative number names no element, the fill value read outside a ball. With
    `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        value:
            The number of the initial group element, 0 for the identity, or one number per cell.

        space:
            The space with one cell on every site, such as a lattice or a group, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import GroupCellElement
        >>> GroupCellElement('cell', value=2).value
        2
    """

    def __init__(
        self,
        label: str,
        *,
        value: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.value = value


class PowerSeriesCellElement(Element):
    """Cell of an automaton over a ring `K[[t]]` of truncated formal power series.

    The series are truncated at an order. The cell holds the value `value` in the ring it is given, the coefficients
    `a_0, ..., a_{order - 1}` of a series, which a local rule reads as one row per cell.

    Args:
        label:
            The label of the cell or the cells.

        ring:
            The truncated power series ring of the values.

        value:
            The coefficients of the series, one row per cell, or a number for every coefficient.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.

    Examples:
        >>> from skcomplex.core.types import PowerSeries
        >>> from skcomplex.systems.computer_science.automata import PowerSeriesCellElement
        >>> PowerSeriesCellElement('cell', ring=PowerSeries(3)).ring.order
        3
    """

    def __init__(
        self,
        label: str,
        *,
        ring: PowerSeries = RATIONAL_SERIES,
        value: npt.ArrayLike = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.ring = ring
        self.value = value

    def _get_hints(self) -> dict[str, object]:
        """Return the hint of the value, in the ring of the cell.

        The ring describes the value, so it is no value itself.
        """
        return {'value': Annotated[object, self.ring]}


class RealCellElement(Element):
    """Cell of an automaton over the real numbers.

    With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        value:
            The initial value, or one value per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import RealCellElement
        >>> RealCellElement('cell', value=0.5).value
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        value: Annotated[float | Array, RR] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.value = value


class SelfIndexedShiftInteraction(Interaction):
    """Map `τ(x)(g) = x(g · x(g))` of cells whose values are elements of the group of their sites.

    Every cell takes the value of the cell at the product of its site and its own value, so the cell it reads moves
    with the configuration.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on a group space, whose state `value` the map changes.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import SelfIndexedShiftInteraction
        >>> SelfIndexedShiftInteraction('translation', target='cells').target
        'cells'
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _translate(value: Array, **kwargs: object) -> Array:
        """Return the value read at the product of a site and its own value, `x(g · x(g))`."""
        return value

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the read at the product of every site and its value as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseLaw] = [
            UpdateLaw(value, self._translate, neighborhood=StateTranslationNeighborhood(), label=self.label),
        ]


class PowerSeriesDifferenceInteraction(Interaction):
    """Difference `τ(x)(n) = x(n) - t x(n + 1)` of cells holding truncated power series.

    The coefficients of every series sit on the last axis of the state `value`, and the product with `t` shifts them
    by one place in the ring.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.

        ring:
            The truncated power series ring of the values.

    Examples:
        >>> from skcomplex.core.types import PowerSeries
        >>> from skcomplex.systems.computer_science.automata import PowerSeriesDifferenceInteraction
        >>> PowerSeriesDifferenceInteraction('difference', target='cells', ring=PowerSeries(3)).ring.order
        3
    """

    def __init__(self, label: str, *, target: Role = 'cells', ring: PowerSeries = RATIONAL_SERIES) -> None:
        super().__init__(label)
        self.target = target
        self.ring = ring

    def _get_function(self) -> Callable[[Array, Array], Array]:
        """Return `x(n) - t x(n + 1)` in the ring, with the coefficients on the last axis."""
        ring = self.ring
        variable = ring.get_coefficients_of(ring.ring.gen())

        def difference(here: Array, right: Array, **kwargs: object) -> Array:
            return ring.reduce(here - ring.multiply(variable, right))

        return difference

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the difference with the cell to the right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseLaw] = [
            UpdateLaw(value, self._get_function(), neighborhood=FORWARD, label=self.label),
        ]


class SubtractionRuleInteraction(Interaction):
    """Truncated difference `τ(x)(n) = max(0, x(n) - x(n + 1))` of cells holding natural numbers.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import SubtractionRuleInteraction
        >>> SubtractionRuleInteraction('subtraction', target='cells').target
        'cells'
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _subtract(here: Array, right: Array, **kwargs: object) -> Array:
        """Return the truncated difference `max(0, x(n) - x(n + 1))` of the naturals."""
        return np.maximum(0.0, here - right)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the truncated difference with the cell to the right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseLaw] = [UpdateLaw(value, self._subtract, neighborhood=FORWARD, label=self.label)]


class QuadraticRuleInteraction(Interaction):
    """Rule `τ(x)(n) = x(n + 1) - x(n)^2` of cells holding real numbers.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the rule changes.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import QuadraticRuleInteraction
        >>> QuadraticRuleInteraction('quadratic', target='cells').target
        'cells'
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _get_quadratic(here: Array, right: Array, **kwargs: object) -> Array:
        """Return `x(n + 1) - x(n)^2`."""
        return right - here**2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on a cell and the cell to its right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseLaw] = [
            UpdateLaw(value, self._get_quadratic, neighborhood=FORWARD, label=self.label),
        ]


class GroupDifferenceInteraction(Interaction):
    """Difference `τ(x)(n) = x(n)^-1 x(n + 1)` of cells holding elements of a finite group.

    Cells hold group elements by their number in the Cayley table of Sage, the identity first.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.

        group:
            The finite group, a Sage permutation group, or `None` for the symmetric group of degree 3.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import GroupDifferenceInteraction
        >>> GroupDifferenceInteraction('difference', target='cells').group is None
        True
    """

    def __init__(self, label: str, *, target: Role = 'cells', group: PermutationGroup_generic | None = None) -> None:
        super().__init__(label)
        self.target = target
        self.group = group

    def _get_function(self) -> Callable[[Array, Array], Array]:
        """Return the number of `x(n)^-1 x(n + 1)`, read from the Cayley table and the inverses."""
        alphabet = SymmetricGroup(3) if self.group is None else self.group
        product = np.asarray(alphabet.cayley_table().table(), dtype=np.intp)
        inverse = np.argmin(product, axis=1).astype(np.intp)

        def difference(here: Array, right: Array, **kwargs: object) -> Array:
            return product[inverse[here.astype(np.intp)], right.astype(np.intp)].astype(float)

        return difference

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the difference with the cell to the right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseLaw] = [
            UpdateLaw(value, self._get_function(), neighborhood=FORWARD, label=self.label),
        ]


class SelfIndexedShiftSystem(BaseSystem):
    """The map `τ(x)(g) = x(g · x(g))` over the group as alphabet.

    It is continuous and equivariant but no automaton. Every cell holds a group element, the number of its site, and
    takes the value of the cell at the product of its site and its value, so the cell it reads moves with the
    configuration. On an infinite group no finite memory set describes the map, which is continuous and commutes with
    the shifts but is no cellular automaton (Ceccherini-Silberstein and Coornaert 2023, Example 1.8.2). The simulation
    truncates the group: on a ball, a product outside it reads `-1`, a value that names no element and stays, and a
    finite group, without a radius, keeps every product. The system has the group elements `cells.value`.

    `simulate()` runs to time 6 in frames 1 apart by default.

    Args:
        group:
            The group, a Sage or GAP group, or `None` for the free group of rank 2.

        radius:
            The radius of the ball, or `None` for a finite group.

        initial:
            The numbers of the initial elements, one per site, or `None` for random ones.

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
        >>> from skcomplex.systems.computer_science.automata import SelfIndexedShiftSystem
        >>> SelfIndexedShiftSystem(radius=2, random_state=0).prepare().simulate(horizon=1).get_values(
        ...     'cells.value'
        ... ).shape
        (2, 17)
    """

    _horizon = np.arange(7.0)

    _topics = ('group', 'infinite alphabet', 'equivariant', 'free group')

    def __init__(
        self,
        *,
        group: object | None = None,
        radius: int | None = 4,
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
        self.group = group
        self.radius = radius
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells on a ball of the group and the self-indexed shift."""
        space = CayleySpace(free_group(2) if self.group is None else self.group, ball=self.radius, fill=NO_ELEMENT)
        size = space.prepare().size_
        if self.initial is None:
            values = check_random_state(self.random_state).integers(0, size, size).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[GroupCellElement('cells', value=values, space=space)],
            interactions=[SelfIndexedShiftInteraction('translation', target='cells')],
        )


class PowerSeriesAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n) - t x(n + 1)` over the power series `K[[t]]`.

    The power series are formal, on a ring. The alphabet `K[[t]]` has infinite dimension, and the automaton is bijective
    with the inverse `sigma(y)(n) = sum_j t^j y(n + j)`, which is not continuous, so it is no cellular automaton
    (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.37). The cells hold the series truncated at the order, which
    keeps every coefficient below it exact, since the coefficient of `t^i` of the image reads coefficients of `t^i` and
    `t^(i - 1)` alone. From the constant series 1 at one cell, the cells at step `s` hold `C(s, k) (-t)^k` at the `k`-th
    cell to the left, as long as `k` stays below the order. The system has the coefficients `cells.value`.

    `simulate()` runs to time 12 in frames 1 apart by default.

    Args:
        n_cells:
            The number of cells of the periodic lattice.

        order:
            The number of coefficients kept.

        ring:
            The ring of the coefficients, the field `K`, `'QQ'`, `'RR'`, or `'GF(p)'`.

        initial:
            The initial coefficients, an array of shape `(n_cells, order)`, or `None` for the series 1 in the middle
            cell.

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
        >>> from skcomplex.systems.computer_science.automata import PowerSeriesAutomatonSystem
        >>> PowerSeriesAutomatonSystem(n_cells=5, order=3).prepare().system_.elements[0].value.shape
        (5, 3)
    """

    _horizon = np.arange(13.0)

    _topics = ('lattice', 'infinite alphabet', 'power series', 'bijective')

    def __init__(
        self,
        *,
        n_cells: int = 31,
        order: int = 8,
        ring: str = 'QQ',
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
        self.order = order
        self.ring = ring
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells of truncated series and their difference."""
        ring = PowerSeries(self.order, self.ring)
        if self.initial is None:
            values = np.zeros((self.n_cells, self.order))
            values[self.n_cells // 2, 0] = 1.0
        else:
            values = np.asarray(self.initial, dtype=float)
        cells = PowerSeriesCellElement('cells', ring=ring, value=values, space=LatticeSpace(self.n_cells))
        return System(
            self.label,
            elements=[cells],
            interactions=[PowerSeriesDifferenceInteraction('difference', target='cells', ring=ring)],
        )


class SubtractionAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = max(0, x(n) - x(n + 1))` over the naturals.

    Its image is not closed. The image of the configurations `x_M`, equal to `M` left of the origin and to
    `max(0, M - n)` from it, is the block of `M` ones from the origin. These blocks converge to the configuration of
    ones on the half line, which is no image, so the image of the automaton over the infinite alphabet `N` is not closed
    (Ceccherini-Silberstein and Coornaert 2023, Example 3.3.3). The cells sit on a segment with fixed ends that read 0,
    and start at `x_M` with `M = height`, its origin a quarter of the way along. The system has the cells `cells.value`.

    `simulate()` runs to time 10 in frames 1 apart by default.

    Args:
        n_cells:
            The number of cells.

        height:
            The value `M` of the staircase.

        initial:
            The initial values, or `None` for the staircase.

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
            The height is negative.

    References:
        - Ceccherini-Silberstein and Coornaert 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import SubtractionAutomatonSystem
        >>> SubtractionAutomatonSystem(n_cells=12, height=3).prepare().system_.elements[0].value.tolist()
        [3.0, 3.0, 3.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """

    _horizon = np.arange(11.0)

    _topics = ('lattice', 'infinite alphabet', 'naturals', 'non-closed image')

    def __init__(
        self,
        *,
        n_cells: int = 41,
        height: int = 10,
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
        self.height = height
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the staircase on a segment and the truncated difference."""
        if self.height < 0:
            error_msg = f'The height of the staircase is a natural number, but it is {self.height}.'
            raise ParameterError(error_msg)
        if self.initial is None:
            origin = self.n_cells // 4
            steps = np.arange(self.n_cells) - origin
            values = np.where(steps < 0, self.height, np.maximum(0, self.height - steps)).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[PascalCellElement('cells', value=values, space=LatticeSpace(self.n_cells, boundary='fixed'))],
            interactions=[SubtractionRuleInteraction('subtraction', target='cells')],
        )


class RealQuadraticAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n + 1) - x(n)^2` over the reals on a ring.

    It is pre-injective but not injective, since the constant configurations 0 and 1 both map to 0, and its image is
    dense but neither closed nor everything (Ceccherini-Silberstein and Coornaert 2023, Exercise 5.64). The square pulls
    the cells down at every step, and cells far from the origin run off to minus infinity. The system has the cells
    `cells.value`.

    `simulate()` runs to time 6 in frames 1 apart by default.

    Args:
        n_cells:
            The number of cells of the ring.

        amplitude:
            The half width of the uniform initial values.

        initial:
            The initial values, or `None` for random ones.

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
        >>> from skcomplex.systems.computer_science.automata import RealQuadraticAutomatonSystem
        >>> RealQuadraticAutomatonSystem(
        ...     n_cells=8, random_state=0).prepare().simulate(horizon=1).get_values('cells.value').shape
        (2, 8)
    """

    _horizon = np.arange(7.0)

    _topics = ('lattice', 'infinite alphabet', 'reals', 'pre-injective')

    def __init__(
        self,
        *,
        n_cells: int = 64,
        amplitude: float = 0.25,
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
        self.amplitude = amplitude
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of real cells and the quadratic rule."""
        if self.initial is None:
            values = check_random_state(self.random_state).uniform(-self.amplitude, self.amplitude, self.n_cells)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[RealCellElement('cells', value=values, space=LatticeSpace(self.n_cells))],
            interactions=[QuadraticRuleInteraction('quadratic', target='cells')],
        )


class GroupDifferenceAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n)^-1 x(n + 1)` whose alphabet is a finite group.

    It runs on a ring. Over the integers, with the generator `s0 = 1` of infinite order and a nontrivial group alphabet,
    the automaton is surjective but not injective (Ceccherini-Silberstein and Coornaert 2023, Exercise 3.24): every
    constant configuration maps to the identity. The ring is the finite quotient of order `n_cells`, where the product
    of the image around the ring is the identity. Cells hold group elements by their number in the Cayley table of Sage,
    the identity first. The system has the group elements `cells.value`.

    `simulate()` runs to time 30 in frames 1 apart by default.

    Args:
        n_cells:
            The number of cells of the ring.

        group:
            The finite group, a Sage permutation group, or `None` for the symmetric group of degree 3.

        initial:
            The initial numbers of the elements, or `None` for random ones.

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
        >>> from skcomplex.systems.computer_science.automata import GroupDifferenceAutomatonSystem
        >>> GroupDifferenceAutomatonSystem(
        ...     n_cells=10, random_state=0).prepare().simulate(horizon=1).get_values('cells.value').shape
        (2, 10)
    """

    _horizon = np.arange(31.0)

    _topics = ('lattice', 'group alphabet', 'surjective', 'symmetric group')

    def __init__(
        self,
        *,
        n_cells: int = 60,
        group: PermutationGroup_generic | None = None,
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
        self.group = group
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of group elements and their difference."""
        order = int((SymmetricGroup(3) if self.group is None else self.group).order())
        if self.initial is None:
            values = check_random_state(self.random_state).integers(0, order, self.n_cells).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[GroupCellElement('cells', value=values, space=LatticeSpace(self.n_cells))],
            interactions=[GroupDifferenceInteraction('difference', target='cells', group=self.group)],
        )
