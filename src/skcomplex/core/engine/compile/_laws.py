"""Define the laws the compiler lowers to and the groups of law classes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from types import SimpleNamespace
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import GF, QQ, SR, Expression, I, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.rings.ring import Field

from ..._tags import LawTags, Tags
from ...components.laws import BaseLaw, EventLaw, NoiseLaw, ObjectiveLaw, RateLaw, UpdateLaw
from ...components.laws._update import SCHEDULES
from ...components.laws.utils._bilinear import bilinears_in, unpack_bilinear
from ...components.laws.utils._fractional import fractional_of
from ...components.laws.utils._history import derivative
from ...components.laws.utils._reductions import shift_member
from ...components.spaces import BaseNeighborhood, BaseSpace, Neighborhood
from ...components.spaces._lattice import BOUNDARIES
from ...components.types import Target
from ...enums import MoveKind, SamplerKind, ScheduleKind
from ...errors import ValidationError
from ...types import IntArray
from ..problems._lowered_kernels import _BoundaryLaw
from ..problems._monte_carlo_kernel import _Move, _Sampler

INFEASIBLE_POLICIES = ('raise', 'zero', 'hold')
RELATIONS = (operator.eq, operator.le, operator.ge)
SENSES = ('max', 'min')
SWEEPS = (ScheduleKind.CHECKERBOARD, ScheduleKind.RANDOM_SEQUENTIAL, ScheduleKind.COLORED, ScheduleKind.AUTO)
TABLE_AXES = 2
SIGNS = (-1, 1)
SHIFT = 'shift_member'


@dataclass(frozen=True)
class _OrderedNoiseLaw(NoiseLaw):
    """A noise law on a state that keeps the order of the derivative it drives.

    The compiler writes `NoiseLaw(x.diff(t, k), g)` as this law on `x` of the order `k`. A noise of the order `None`
    drives the derivative of the order of its state.

    Args:
        target:
            The symbol of a scalar state, or the column of symbols of a vector state.

        value:
            A symbolic expression, a `Call`, or a callable `f(t, values)`.

        order:
            The order of the derivative the noise drives, or `None` for the order of its state.

        convention:
            The stochastic calculus of the law, `'ito'`, `'stratonovich'`, or `'anti-ito'`.

        process:
            `None` for independent processes, a label, a tuple of labels, or the handle of a Wiener process.

        conserved:
            Whether the noise is the divergence of a random flux on the links of the lattice of a field.

        hurst:
            The Hurst index of a fractional Brownian motion, or `None` for a Wiener process.

        label:
            The name of the law, or the empty string for a law without one.
    """

    order: float | None = None

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'NoiseLaw'

    def _get_order(self) -> float | None:
        """Return the order of the derivative the noise drives."""
        return self.order


@dataclass(frozen=True)
class _OrderedRateLaw(RateLaw):
    """A rate law on a state that keeps the order of the derivative it gives.

    The compiler writes `RateLaw(x.diff(t, k), f)` as this law on `x` of the order `k`, and a rate on a fractional
    derivative as this law of a fractional order. A rate of the order `None` gives the derivative of the order of its
    state.

    Args:
        target:
            The symbol of a scalar state, the column of symbols of a vector state, or the matrix of a tensor state.

        value:
            A symbolic expression, a matrix of the shape of a tensor state, a `Call`, or a callable `f(t, values)`.

        order:
            The order of the derivative the rate gives, or `None` for the order of its state.

        label:
            The name of the rate in messages, or the empty string for none.
    """

    order: float | None = None

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'RateLaw'

    def _get_order(self) -> float | None:
        """Return the order of the derivative the rate gives."""
        return self.order

    @staticmethod
    def _get_ordered(law: RateLaw | NoiseLaw, target: object, order: float | None) -> BaseLaw:
        """Return a rate or noise law on a state that keeps the order of its derivative.

        The new law shares the arguments of the law, such as its value, without copying them.
        """
        ordered = _OrderedNoiseLaw if isinstance(law, NoiseLaw) else _OrderedRateLaw
        return ordered(**{**law._get_fields(), 'target': target, 'order': order})

    @staticmethod
    def _get_normalized_complex(law: RateLaw | NoiseLaw) -> BaseLaw:
        """Return a law on the derivative of a complex state as a law on the state.

        The derivative `z.diff(t, k)` of a complex state is the sum of the derivatives of order `k` of its real and
        imaginary parts, so the law becomes a law on `z` of the order `k`. A target with no derivatives has order 1.
        """
        target = cast('Expression', law.target)
        found = target.find(derivative(SR.wild(0), SR.wild(1)))
        orders = {int(item.operands()[1]) for item in found}
        if len(orders) > 1:
            return law
        state = target.subs({item: item.operands()[0] for item in found})
        return _OrderedRateLaw._get_ordered(law, state, orders.pop() if orders else 1)

    @staticmethod
    def _get_normalized_vector(law: RateLaw | NoiseLaw) -> BaseLaw:
        """Return a law on the derivatives of a vector as a law on the vector.

        The derivatives of order `k` of the components, such as `x.diff(t, 2)`, give the vector the order `k`. A target
        whose components are no derivatives of one order is kept as it is.
        """
        found = [
            item.operands() if isinstance(item, Expression) and item.operator() is derivative else None
            for item in law.target
        ]
        orders = {int(item[1]) for item in found if item is not None}
        if not found or None in found or len(orders) != 1:
            return law
        states = vector(SR, [item[0] for item in found if item is not None])
        return _OrderedRateLaw._get_ordered(law, states, orders.pop())

    @staticmethod
    def _get_normalized(law: BaseLaw) -> BaseLaw:
        """Return a law on a derivative of order `k` as a law on the state of order `k`.

        A rate law on the fractional derivative `fractional(x, alpha)` becomes a rate law on `x` of the order `alpha`,
        and a law on the derivatives of the components of a vector, such as `x.diff(t, 2)` for a position in the
        plane, becomes a law on the vector of the order of its derivatives. A law on a state itself has order 1. Laws
        of other classes, such as the terms of a flow, are kept as they are. A subclass of `RateLaw` or `NoiseLaw` is
        normalized as its base is.

        Args:
            law:
                The law to normalize.

        Returns:
            normalized:
                The law on the state of the order of its derivative, or the law itself.

        Raises:
            ValidationError:
                A fractional derivative is the target of a law other than a rate law, or of no state.
        """
        ordered = isinstance(law, _OrderedRateLaw | _OrderedNoiseLaw)
        if (
            ordered
            or not isinstance(law, RateLaw | NoiseLaw)
            or not isinstance(law.target, Expression | FreeModuleElement)
        ):
            return law
        if isinstance(law.target, FreeModuleElement):
            return _OrderedRateLaw._get_normalized_vector(law)
        found = fractional_of(law.target)
        if found is not None:
            state, order = found
            if not isinstance(law, RateLaw) or not state.is_symbol():
                error_msg = (
                    f'A {law._get_name()} of {law.label!r} targets a fractional derivative, but only a RateLaw of a '
                    'state takes one, such as `RateLaw(fractional(s.target.x, 0.5), -s.k * s.target.x)`.'
                )
                raise ValidationError(error_msg)
            return _OrderedRateLaw._get_ordered(law, state, 1 if order == 1 else order)
        if law.target.has(SR(I)):
            return _OrderedRateLaw._get_normalized_complex(law)
        if law.target.operator() is not derivative:
            return _OrderedRateLaw._get_ordered(law, law.target, 1)
        state, order = law.target.operands()
        return _OrderedRateLaw._get_ordered(law, state, int(order))


@dataclass(frozen=True)
class _FlowTermLaw(_OrderedRateLaw):
    """A law of the rate `sign * f` that a flow adds to one of its stocks.

    The compiler splits a flow into one term per stock and keeps the sign of each, so it knows which stock the flow
    leaves and which it enters without reading the sign of `f`. A flow `RateLaw({s.alive: -1, s.dead: +1}, f,
    label='deaths')` becomes the term `-f` on `alive` with the sign `-1` and the term `f` on `dead` with the sign `+1`,
    and the analysis of feedback loops draws the flow from the living to the dead. In discrete time a flow is an
    increment, such as `UpdateLaw({s.lane: +1}, f, increment=True, label='entry')`, and its terms are increments too.
    Models write the flow itself and never this law. People die out of the living, water drains from a tank into a
    river, and capital wears out of an economy.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of the stock.

        value:
            The rate the flow adds to the stock, `sign * f`.

        order:
            The order of the derivative the term gives, the first.

        label:
            The name of the flow.

        sign:
            The sign of the change of the stock, `-1` for the stock the flow leaves and `+1` for the one it enters.

        increment:
            Whether the term is the increment `sign * f` of the stock in one step of discrete time, not a rate.

        shifted:
            Whether the stock is a member at an offset, such as the next site of `{s.n: -1, shift_member(s.n, 1): +1}`,
            so every member takes the term of the member behind it.

    See Also:
        RateLaw: Writes a flow as a mapping from each stock to the sign of its change.

    """

    order: float | None = 1
    _: KW_ONLY
    sign: int = 1
    increment: bool = False
    shifted: bool = False

    @classmethod
    def _get_terms(cls, law: RateLaw | UpdateLaw, owner: str) -> list[RateLaw | UpdateLaw]:
        """Return the terms of a flow, one per stock, or a law of one state as it is.

        A flow is a rate law, or in discrete time an increment update law, whose target maps stocks to signs.

        Args:
            law:
                The rate or update law.

            owner:
                The label of the interaction that returns the law, for messages.

        Returns:
            terms:
                The term of every stock, in the order of the mapping.

        Raises:
            ValidationError:
                The flow has no label, maps a stock to a sign other than `-1` or `+1`, or names no stock, two stocks it
                leaves, or two stocks it enters. An update law that maps stocks is no increment.
        """
        if not isinstance(law.target, Mapping):
            return [law]
        example = "such as RateLaw({s.alive: -1, s.dead: +1}, f, label='deaths')"
        if not law.label:
            error_msg = f'A flow of {owner!r} has no label. Name it, {example}.'
            raise ValidationError(error_msg)
        increment = isinstance(law, UpdateLaw)
        if isinstance(law, UpdateLaw) and not law.increment:
            error_msg = (
                f'The flow {law.label!r} of {owner!r} is an update law that maps stocks, but not an increment. Write '
                f"it as one, such as UpdateLaw({{s.lane: +1}}, f, increment=True, label={law.label!r})."
            )
            raise ValidationError(error_msg)
        signs = list(law.target.values())
        if not signs or any(sign not in SIGNS for sign in signs) or len(set(signs)) < len(signs):
            error_msg = (
                f'The flow {law.label!r} of {owner!r} maps its stocks to the signs {signs}. A flow leaves at most one '
                f'stock, with the sign -1, and enters at most one, with the sign +1, {example}.'
            )
            raise ValidationError(error_msg)
        presence = cls._get_presence(law.target)
        terms: list[RateLaw | UpdateLaw] = []
        for stock, sign in law.target.items():
            state, value = cls._get_unshifted(stock, int(sign) * SR(law.value), presence)
            shifted = state is not stock
            terms.append(cls(state, value, label=law.label, sign=int(sign), increment=increment, shifted=shifted))
        return terms

    @staticmethod
    def _get_offset(stock: object) -> tuple[Expression, int, str] | None:
        """Return the state, offset, and boundary of a stock at a member offset.

        It is `None` for a stock at no offset.
        """
        if not isinstance(stock, Expression) or getattr(stock.operator(), 'name', lambda: '')() != SHIFT:
            return None
        state, offset, boundary, _ = stock.operands()
        return state, int(offset), BOUNDARIES[int(boundary)].value

    @classmethod
    def _get_presence(cls, stocks: Mapping[object, object]) -> Expression:
        """Return 1 where the member every stock of a flow names exists, and 0 otherwise.

        A member at an offset is missing past the ends of a fixed boundary, so nothing flows out of an open line.
        """
        presence = SR(1)
        for stock in stocks:
            found = cls._get_offset(stock)
            if found is not None and found[2] == 'fixed':
                state, offset, _ = found
                ahead = shift_member(state, offset, boundary='fixed')
                presence *= 1 + ahead - shift_member(state, offset, boundary='fixed', fill=1.0)
        return presence

    @classmethod
    def _get_unshifted(cls, stock: object, value: Expression, presence: Expression) -> tuple[object, Expression]:
        """Return the state of a stock and the term it takes.

        A flow into the member at an offset, such as `{s.n: -1, shift_member(s.n, 1): +1}` from every site to the next,
        gives every member the term of the member behind it. A member flows only where the member at the offset
        exists, which the presence says, and a member at an offset always has a member behind it.
        """
        found = cls._get_offset(stock)
        if found is None:
            return stock, value * presence
        state, offset, boundary = found
        return state, shift_member(value, -offset, boundary=boundary)


@dataclass(frozen=True)
class _RuleLaw(BaseLaw):
    """A law of behaviour written as Python code and run once per step.

    A rule runs for every member of an agent group, or once for a system. A rule of an element receives the agent and
    the system, `function(agent, system)`, and an element whose laws include rules is an agent. A rule of an interaction
    receives the system alone, `function(system)`, unless it names the role whose `members` run it. Every member of that
    role then runs it in its own activation, after the rules of its element, as `function(agent, system)`. A system with
    rules is agent-based and needs discrete time.

    Unlike `UpdateLaw`, which gives the next value as an expression the compiler lowers, it runs arbitrary Python on
    each agent. Choose it when behaviour needs branches, memory, or search that an expression cannot hold.

    It appears in many fields. Sheep and wolves move and eat on a grid, traders follow strategies in a market, and
    households decide where to live in a model of segregation.

    Args:
        function:
            The function that runs the rule.

        phase:
            The name of the phase of the step the rule runs in, or `None` for the default phase.

        members:
            The role of the interaction whose members run the rule, or `None` for a rule of the system or of an element.

        label:
            The name of the law, or the empty string for a law without one.
    """

    function: Callable[..., object]
    phase: str | None = None
    _: KW_ONLY
    members: str | None = None
    label: str = ''

    @staticmethod
    def _is_stated(law: object) -> bool:
        """Check whether a law of an interaction is a rule, an update of a namespace."""
        return isinstance(law, UpdateLaw) and isinstance(law.target, SimpleNamespace)

    @classmethod
    def _get_rule_of(cls, law: object, inputs: SimpleNamespace) -> Self | None:
        """Return the rule an update law of an interaction states, or `None`.

        The interaction gives a rule of the whole system as an update law on the namespace it ran on, and a rule of
        agents as an update law on the namespace of the role whose members run it.
        """
        function = law.value if isinstance(law, UpdateLaw) and cls._is_stated(law) else None
        if not isinstance(law, UpdateLaw) or not callable(function):
            return None
        if law.target is inputs:
            return cls(function, law.phase, label=law.label)
        role = next(name for name, item in vars(inputs).items() if item is law.target)
        return cls(function, law.phase, members=role, label=law.label)

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return no states, since a rule changes the agents it receives in place."""
        return ()

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('update', 'agent', time=frozenset({'discrete'})))

    def _check(self) -> None:
        """Raise an error for an uncallable function, or members that name no role."""
        super()._check()
        if not callable(self.function):
            error_msg = f'The function of a rule must be callable, but it is {self.function!r}.'
            raise ValidationError(error_msg)
        if self.members is not None and not (isinstance(self.members, str) and self.members):
            error_msg = f'The members of a rule are the name of a role, such as `target`, not {self.members!r}.'
            raise ValidationError(error_msg)

    def _get_value(self, inputs: object) -> object:
        """Return the result of the rule on the agent and the system, or the system alone.

        Args:
            inputs:
                The arguments of the function, a sequence such as `(agent, system)`.

        Returns:
            result:
                What the function of the rule returns.
        """
        arguments = tuple(inputs) if isinstance(inputs, Sequence) else (inputs,)
        return self.function(*arguments)


AGENT_LAWS = (_RuleLaw,)


@dataclass(frozen=True)
class TableRule:
    """A table rule, the next value of a cell for every pattern of its neighbours.

    Patterns the mapping leaves out take `default`, and `states` is the number of values of a cell, or `None` for one
    more than the largest value in the patterns. It gives elementary cellular automata, the rules of excitable tissue,
    and the moves of traffic on a ring road.

    Read more in the user guide, under Extend the library.

    Args:
        mapping:
            The next value of a cell for each ordered pattern of the values of its neighbours.

        default:
            The next value of a cell whose pattern the mapping leaves out.

        states:
            The number of values of a cell, or `None` for one more than the largest value in the patterns.

    See Also:
        LocalRuleLaw: Reads its rule at every cell.

    Examples:
        >>> from skcomplex.core.engine.compile import TableRule
        >>> TableRule({(0, 1, 0): 1.0}).n_states
        2
    """

    mapping: Mapping[tuple[int, ...], float]
    default: float = 0.0
    states: int | None = None

    @property
    def n_states(self) -> int:
        """Number of state values.

        It is the given `states` or one more than the largest value in the patterns, at least 2.
        """
        if self.states is not None:
            return self.states
        largest = max((value for pattern in self.mapping for value in pattern), default=0)
        return max(int(largest) + 1, 2)


@dataclass(frozen=True)
class TotalisticRule:
    """A totalistic rule, the next value of a cell from the sum of its neighbours.

    The rule is a mapping from the sum to the next value, whose missing sums take `default`, or a function of the array
    of sums, and the values run from `0` to `states - 1`. It gives the majority votes of opinions, the growth of
    crystals, and the spread of fires.

    Read more in the user guide, under Extend the library.

    Args:
        rule:
            The next value for each sum of the values of the neighbours, or a function of the array of sums.

        default:
            The next value of a cell whose sum the mapping leaves out.

        states:
            The number of values of a cell.

    See Also:
        OuterTotalisticRule: Also reads the value of the cell itself.

    Examples:
        >>> from skcomplex.core.engine.compile import TotalisticRule
        >>> TotalisticRule({3: 1.0}).states
        2
    """

    rule: Mapping[int, float] | Callable[[IntArray], npt.ArrayLike]
    default: float = 0.0
    states: int = 2


@dataclass(frozen=True)
class OuterTotalisticRule:
    """An outer totalistic rule, the next value from a cell and its neighbours.

    The rule is a mapping from the pair `(value, sum)` of the value of a cell and the sum of its neighbours to the next
    value, whose missing pairs take `default`, or a function of the arrays of values and sums, and the values run from
    `0` to `states - 1`. It gives the Game of Life, the waves of excitable media, and the patterns of growing colonies.

    Read more in the user guide, under Extend the library.

    Args:
        rule:
            The next value for each pair of the value of a cell and the sum of its neighbours, or a function of the
            arrays of values and sums.

        default:
            The next value of a cell whose pair the mapping leaves out.

        states:
            The number of values of a cell.

    See Also:
        TotalisticRule: Reads the sum of the neighbours alone.

    Examples:
        >>> from skcomplex.core.engine.compile import OuterTotalisticRule
        >>> OuterTotalisticRule({(0, 3): 1.0, (1, 2): 1.0, (1, 3): 1.0}).states
        2
    """

    rule: Mapping[tuple[int, int], float] | Callable[[IntArray, IntArray], npt.ArrayLike]
    default: float = 0.0
    states: int = 2


@dataclass(frozen=True)
class LinearRule:
    """A linear rule, the next value of a cell as a weighted sum of its neighbours.

    The sum is counted in the field `'GF(p)'` of a prime number `p` of elements or in the rationals `'QQ'`. It gives the
    additive cellular automata of coding theory, the rule 90 of fractal patterns, and the linear feedback of shift
    registers.

    Read more in the user guide, under Extend the library.

    Args:
        coefficients:
            The weight of each neighbour, in neighbourhood order.

        field:
            The field the sum is counted in, `'GF(p)'` for a prime `p` or `'QQ'`.

    See Also:
        TableRule: Gives the next value of every pattern.

    Examples:
        >>> from skcomplex.core.engine.compile import LinearRule
        >>> LinearRule((1, 0, 1)).characteristic
        2
    """

    coefficients: Sequence[float]
    field: str = 'GF(2)'

    @property
    def sage_field(self) -> Field:
        """Sage field of the coefficients."""
        text = self.field.replace(' ', '')
        return QQ if text == 'QQ' else GF(int(text[3:-1]))

    @property
    def characteristic(self) -> int:
        """Characteristic of the field, 0 for the rationals."""
        return int(self.sage_field.characteristic())


@dataclass(frozen=True)
class LocalRuleLaw(BaseLaw):
    """A local rule law, which sets the next value of cells from their neighbours.

    A function rule receives one array per neighbour of every read state, in neighbourhood order, with one value per
    site, and the keywords of every rule of an `UpdateLaw`: the parameters of the element, `time`, `space`, `degree`,
    the number of neighbours of every site, and `random`, a uniform number per site when the rule is stochastic and
    `None` otherwise. It returns the next values of the target, or one array per target, and a table, a totalistic, or a
    linear rule may stand in its place. Sites outside a lattice with fixed edges read the fill value of the space.
    Conway's Game of Life, elementary cellular automata, models of excitable tissue, and models of traffic on a ring
    road follow local rules.

    Read more in the user guide, under Extend the library.

    Args:
        targets:
            The symbol of a lattice state, or a tuple of them that the rule updates together.

        over:
            The neighbourhood whose values the rule reads: a lattice neighbourhood of offsets, an adjacency on a
            network, or a neighbourhood of a space outside the core, such as a memory of group elements on a group
            space, which may move with the group element that the first read state holds at every site.

        rule:
            A function, a table, a totalistic, an outer totalistic, or a linear rule, or an object whose `get_table()`
            returns the mapping of a table, such as a rule code.

        reads:
            The lattice states whose neighbourhoods a function rule reads, or `None` for the targets.

        schedule:
            `'synchronous'` to update every site from the previous configuration, `'random-sequential'` to update the
            sites one at a time in a random order, `'random-site'` to update as many randomly chosen sites,
            `'checkerboard'` to update the two sublattices of a square lattice in turn, or `'colored'` to update the
            classes of a proper coloring of the neighbour graph in turn.

        stochastic:
            Whether a function rule draws numbers, so that it receives the uniform random array `random`.

        label:
            The name of the law, or the empty string for a law without one.

        activity:
            The symbolic expression of the values of a cell whose positive values mark it active, which a run records
            as events under the label of the law, or `None`.

    Raises:
        ValidationError:
            The schedule is invalid, or a run lacks the space or a read state.

    See Also:
        UpdateLaw: Gives the next value by an expression of one member.

    Examples:
        >>> from sage.all__sagemath_symbolics import SR
        >>> from skcomplex.core.components.spaces import Neighborhood
        >>> from skcomplex.core.engine.compile import LocalRuleLaw, TotalisticRule
        >>> lattice = Neighborhood('lattice', {'offsets': ((-1,), (1,))})
        >>> LocalRuleLaw(SR.var('alive'), lattice, TotalisticRule({1: 1.0})).schedule
        'synchronous'
    """

    targets: Expression | tuple[Expression, ...]
    over: BaseNeighborhood
    rule: object
    _: KW_ONLY
    reads: tuple[Expression, ...] | None = None
    schedule: str = 'synchronous'
    stochastic: bool = False
    label: str = ''
    activity: object = None

    @staticmethod
    def _get_rule_of(law: UpdateLaw) -> object:
        """Return the record of the rule of an update law, or its value without one."""
        params: dict[str, Any] = dict(law.rule_params or {})
        value: Any = law.value
        if law.rule == 'table':
            return TableRule(value, **params)
        if law.rule == 'totalistic':
            return TotalisticRule(value, **params)
        if law.rule == 'outer-totalistic':
            return OuterTotalisticRule(value, **params)
        if law.rule == 'linear':
            return LinearRule(value, **params)
        return law.value

    @classmethod
    def _get_local_rule_of(cls, law: UpdateLaw) -> Self:
        """Return the local rule the engine runs for an update law.

        A stochastic law gives a function value a uniform number per cell as `random`.

        Args:
            law:
                The update law.

        Returns:
            rule:
                The local rule of the law.

        Raises:
            ValidationError:
                The law has no neighbourhood.
        """
        if law.neighborhood is None:
            error_msg = f'The update law {law.label!r} has no neighbourhood, so it is no local rule.'
            raise ValidationError(error_msg)
        return cls(
            law.target,
            law.neighborhood,
            cls._get_rule_of(law),
            reads=None if law.reads is None else tuple(law.reads),
            schedule=law.schedule or 'synchronous',
            stochastic=law.stochastic,
            label=law.label,
            activity=law.activity,
        )

    @classmethod
    def _get_lowered(cls, law: BaseLaw) -> BaseLaw:
        """Return the local rule of an update law with a neighbourhood, or the law itself.

        An update law with a neighbourhood, such as `UpdateLaw(s.target.alive, rule, neighborhood=MOORE)`, runs as a
        local rule of the cells, with its lookup tables and fused lattice kernels.
        """
        if isinstance(law, UpdateLaw) and law.neighborhood is not None:
            law._check()
            return cls._get_local_rule_of(law)
        return law

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice states the rule updates."""
        return self.targets if isinstance(self.targets, tuple) else (self.targets,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'lattice',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
                sites=True,
            ),
        )

    def _check(self) -> None:
        """Raise an error for an unknown schedule."""
        super()._check()
        if self.schedule not in SCHEDULES:
            error_msg = f'Unknown schedule {self.schedule!r}. Use one of {", ".join(SCHEDULES)}.'
            raise ValidationError(error_msg)

    def _get_rule(self) -> object:
        """Return a rule code as its table, and any other rule unchanged.

        The mapping of the table comes from its `get_table()` method.
        """
        convert = getattr(self.rule, 'get_table', None)
        return TableRule(convert()) if not callable(self.rule) and callable(convert) else self.rule

    def _get_neighborhood(self, space: BaseSpace) -> BaseNeighborhood:
        """Return the neighbourhood the rule reads on a prepared space.

        A neighbourhood with lattice offsets becomes the list of its offsets on the space. For an outer totalistic
        rule, the site itself comes first, where the neighbourhood puts it or else as the zero offset.
        """
        outer = isinstance(self._get_rule(), OuterTotalisticRule)
        centered = self.over._get_centered() if outer else None
        if centered is not None:
            return centered
        offsets = self.over._get_offsets(space.n_dim_)
        if offsets is None and outer:
            error_msg = (
                f'An outer totalistic rule reads a cell and its neighbours at fixed places, but {self.over!r} gives no '
                "fixed places. Give a neighbourhood of a lattice, such as Neighborhood('radius', {'radius': 1})."
            )
            raise ValidationError(error_msg)
        if offsets is None:
            return self.over
        return Neighborhood('lattice', {'offsets': ((0,) * len(offsets[0]), *offsets) if outer else offsets})

    def _get_table(self, space: BaseSpace, values: npt.NDArray[np.generic]) -> IntArray:
        """Return the neighbour table.

        For a translated memory, it is the table of every configuration at its values.

        Args:
            space:
                The space of the sites.

            values:
                The values of the first read state, one per site on the last axis.

        Returns:
            table:
                One row per site and one column per neighbour, with leading axes of the configurations when translated.
        """
        neighborhood = self._get_neighborhood(space)
        if not neighborhood._is_translated():
            return space._get_index_table(neighborhood)
        translations = space._get_translation_table(neighborhood)
        size = translations.shape[0]
        elements = np.rint(np.asarray(values, dtype=float))
        named = (elements >= 0) & (elements < size)
        table = translations[np.arange(size), np.where(named, elements, 0).astype(np.intp)]
        return np.where(named[..., None], table, size)

    def _get_linear_values(self, *columns: npt.ArrayLike, **kwargs: object) -> npt.NDArray[np.generic]:
        """Return the linear combination of one column of values per neighbour.

        It is reduced modulo the field size.
        """
        rule = self._get_rule()
        if not isinstance(rule, LinearRule) or len(columns) != len(rule.coefficients):
            error_msg = f'The rule {rule!r} is not a linear rule of {len(columns)} neighbours.'
            raise ValidationError(error_msg)
        image = np.stack([np.asarray(column) for column in columns], axis=-1) @ np.asarray(rule.coefficients)
        characteristic = rule.characteristic
        return np.rint(image).astype(np.int64) % characteristic if characteristic else image

    @staticmethod
    def _get_totalistic_values(rule: TotalisticRule, patterns: IntArray) -> npt.NDArray[np.generic]:
        """Return the next value of every row of neighbourhood values from its sum."""
        sums = patterns.sum(axis=1)
        if callable(rule.rule):
            return np.broadcast_to(np.asarray(rule.rule(sums)), sums.shape)
        return np.asarray([rule.rule.get(total, rule.default) for total in sums.tolist()])

    @staticmethod
    def _get_outer_values(rule: OuterTotalisticRule, patterns: IntArray) -> npt.NDArray[np.generic]:
        """Return the next value of every row of neighbourhood values.

        It comes from its first cell and the sum of the others.
        """
        centers, sums = patterns[:, 0], patterns[:, 1:].sum(axis=1)
        if callable(rule.rule):
            return np.broadcast_to(np.asarray(rule.rule(centers, sums)), sums.shape)
        pairs = zip(centers.tolist(), sums.tolist(), strict=True)
        return np.asarray([rule.rule.get(pair, rule.default) for pair in pairs])

    def _get_next_values(self, patterns: IntArray, **keywords: object) -> object:
        """Return the next value of every row of neighbourhood values.

        The cells are in the order the rule reads them.
        """
        rule = self._get_rule()
        if isinstance(rule, LinearRule):
            return self._get_linear_values(*patterns.T)
        if isinstance(rule, TableRule):
            return np.asarray([rule.mapping.get(tuple(row), rule.default) for row in patterns.tolist()])
        if isinstance(rule, TotalisticRule):
            return self._get_totalistic_values(rule, patterns)
        if isinstance(rule, OuterTotalisticRule):
            return self._get_outer_values(rule, patterns)
        if callable(rule):
            return rule(*patterns.T, **keywords)
        error_msg = (
            f'The rule {rule!r} is not a table, a totalistic rule, a linear rule, a rule code with a get_table() '
            'method, or a function.'
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _get_cells(values: object, shape: tuple[int, ...]) -> npt.NDArray[np.generic]:
        """Return next values in the shape of the cells.

        They are integers when every one of them is an integer.
        """
        size = int(np.prod(shape))
        cells = np.broadcast_to(np.asarray(values, dtype=float), (size,)).reshape(shape)
        return cells.astype(np.int64) if np.all(cells == np.rint(cells)) else cells

    def _get_value(self, inputs: object) -> object:
        """Return the next values of the cells.

        A law of several targets returns a tuple of them.

        Args:
            inputs:
                A mapping with `space`, the values of every read state by the name of its symbol, and the keywords a
                function rule receives.

        Returns:
            values:
                The next values of the cells, a tuple of them for several targets.
        """
        keywords = dict(inputs) if isinstance(inputs, Mapping) else {}
        space = keywords.pop('space', None)
        names = [str(symbol) for symbol in (self.reads or self._get_targets())]
        missing = [name for name in names if name not in keywords]
        if not isinstance(space, BaseSpace) or missing:
            error_msg = f'A local rule reads a mapping with `space` and its values {names}, but got {inputs!r}.'
            raise ValidationError(error_msg)
        if not hasattr(space, 'size_'):
            space.prepare()
        states = [np.asarray(keywords.pop(name)) for name in names]
        table = self._get_table(space, states[0])
        columns = []
        for values in states:
            fill = np.full(
                (*values.shape[:-1], 1),
                space.fill,
                dtype=values.dtype,
            )
            padded = np.concatenate([values, fill], axis=-1)
            if table.ndim == TABLE_AXES:
                columns.append(padded[..., table])
            else:
                gathered = np.take_along_axis(padded, table.reshape(*table.shape[:-2], -1), axis=-1)
                columns.append(gathered.reshape(table.shape))
        cells = np.concatenate(columns, axis=-1)
        shape = cells.shape[:-1]
        patterns = cells.reshape(-1, cells.shape[-1])
        if callable(self._get_rule()):
            result = self._get_next_values(patterns, **keywords)
        else:
            rows, inverse = np.unique(patterns.astype(np.int64), axis=0, return_inverse=True)
            result = np.asarray(self._get_next_values(rows))[inverse.ravel()]
        return (
            tuple(self._get_cells(item, shape) for item in result)
            if isinstance(result, tuple)
            else self._get_cells(result, shape)
        )


@dataclass(frozen=True)
class _SiteObjective:
    """The cost of one site of a lattice.

    It is every term of the total cost that reads the value of the site.
    The expression reads the neighbours of `over` with `neighbors`, and the change of a move is the cost at the
    proposed value less the cost at the current value.
    """

    expression: object
    over: object


@dataclass(frozen=True)
class _SampleLaw(BaseLaw):
    """A law of a Monte Carlo sweep that samples states by proposed moves.

    In each unit of time the law makes one sweep. It proposes moves and accepts them by the change of `objective`, so
    the states follow the distribution of a Markov chain Monte Carlo method.

    Unlike `UpdateLaw`, which sets the next value by a rule, it proposes values and accepts or rejects them. Choose it
    when the states follow a Boltzmann distribution of an energy.

    It appears in many fields. Spins of a magnet in the Ising model, cells in the cellular Potts model, and residents in
    a model of segregation are sampled this way.

    Args:
        objective:
            The local objective of a site and its neighbourhood.

        move:
            The move proposed at a site.

        sampler:
            The acceptance of moves, with its intensity and schedule, or `None` for Metropolis acceptance at the
            parameter `intensity` of the element.

        label:
            The name of the law, or the empty string for a law without one.
    """

    objective: _SiteObjective
    move: _Move
    sampler: _Sampler | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ObjectiveLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice state the moves change."""
        return (self.move.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'sampling',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
                draws=True,
            ),
        )

    def _check(self) -> None:
        """Raise an error for a bad move, sampler, or schedule.

        Raises:
            ValidationError:
                The kind of move is unknown, a function move has no callable function, or the kind of sampler or the
                schedule is unknown.
        """
        super()._check()
        self._check_move()
        self._check_sampler()

    def _check_move(self) -> None:
        """Raise an error for an unknown move, or a function move without a function."""
        if self.move.kind not in MoveKind:
            error_msg = f'Unknown move {self.move.kind!r}. Use one of {", ".join(MoveKind)}.'
            raise ValidationError(error_msg)
        if self.move.kind == 'function' and not callable(self.move.function):
            error_msg = f'A function move proposes values by a callable function, but got {self.move.function!r}.'
            raise ValidationError(error_msg)

    def _check_sampler(self) -> None:
        """Raise an error for an unknown kind of sampler or schedule."""
        if self.sampler is None:
            return
        if self.sampler.kind not in SamplerKind:
            error_msg = f'Unknown sampler {self.sampler.kind!r}. Use one of {", ".join(SamplerKind)}.'
            raise ValidationError(error_msg)
        if self.sampler.schedule not in SWEEPS:
            error_msg = f'Unknown Monte Carlo schedule {self.sampler.schedule!r}. Use one of {", ".join(SWEEPS)}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _LinearObjective:
    """The objective of a linear program, to make least or greatest.

    Its expression is linear in the variables of the program.
    The compiler builds it from an `ObjectiveLaw` whose value is linear in its targets, and `sense` is `'max'` or
    `'min'`.
    """

    expression: object
    sense: str = 'max'


@dataclass(frozen=True)
class _LinearProgramLaw(BaseLaw):
    """A law that sets algebraic states to the optimum of a linear program.

    A linear program maximizes or minimizes a linear objective under linear constraints. The law sets its variables,
    which are algebraic states, to the optimum at every time. The laws whose variables overlap, from any component, form
    one program: their variables unite, their constraints add, and at most one of them holds objectives. The objectives
    are solved in order, and each optimum is kept within a relative tolerance of `1e-9` while the next one is solved.

    Unlike `ConstraintLaw`, which fixes states by equations, it fixes them by an optimum under inequalities. Choose it
    when a quantity at each time is the best choice under constraints.

    It appears in many fields. Flux balance analysis finds the fluxes of a metabolic network, an economy dispatches
    power plants at least cost, and a planner allocates production under capacity limits.

    Args:
        variables:
            The algebraic states the program sets.

        constraints:
            Sage relations, `==`, `<=`, or `>=`, linear in the variables. A coefficient of a variable reads no state,
            and the other terms may read states, parameters, and the time. A relation in one variable is a bound of
            that variable.

        objectives:
            The objectives, solved in order, or nothing for any feasible point.

        active:
            A condition, or `None` for always. Where it is false the solve is skipped and the variables are zero.

        infeasible:
            `'raise'` to raise `InfeasibleError`, `'zero'` to set the variables and objective values to zero, or
            `'hold'` to keep the last values.

        duals:
            Whether to record the dual of every constraint of the law.

        label:
            The name of the law, or the empty string for a law without one.

    Raises:
        ValidationError:
            A constraint is not a relation, an objective has an unknown sense, or the policy is unknown, raised by
            `_check`.
    """

    variables: Sequence[Expression]
    constraints: Sequence[Expression]
    objectives: Sequence[_LinearObjective] = ()
    _: KW_ONLY
    active: Expression | None = None
    infeasible: str = 'raise'
    duals: bool = False
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ObjectiveLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the algebraic states the program sets."""
        return tuple(self.variables)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags('constraint', 'linear program', time=frozenset({'continuous', 'discrete', 'static'})),
        )

    def _check(self) -> None:
        """Raise an error for no variables, a bad constraint or objective, or a bad policy.

        Raises:
            ValidationError:
                The program has no variables, a constraint is not a relation, an objective has an unknown
                sense, or the policy is unknown.
        """
        super()._check()
        if not len(self.variables):
            error_msg = 'A linear program law sets at least one variable, but it has none.'
            raise ValidationError(error_msg)
        for constraint in self.constraints:
            if not isinstance(constraint, Expression) or constraint.operator() not in RELATIONS:
                error_msg = (
                    f'A constraint of a linear program is a Sage relation `==`, `<=`, or `>=`, not {constraint}.'
                )
                raise ValidationError(error_msg)
        for objective in self.objectives:
            if objective.sense not in SENSES:
                error_msg = f'Unknown sense {objective.sense!r} of an objective. Use one of {", ".join(SENSES)}.'
                raise ValidationError(error_msg)
        if self.infeasible not in INFEASIBLE_POLICIES:
            error_msg = (
                f'Unknown choice {self.infeasible!r} for constraints that cannot all hold. Use one of '
                f'{", ".join(INFEASIBLE_POLICIES)}.'
            )
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _AlgebraicLaw(_BoundaryLaw):
    """A law that gives an algebraic state its value at every recorded frame.

    An algebraic state is a value that no rate moves and that equations fix at every moment, such as the current through
    a resistor that Ohm's law sets from the voltage. The compiler solves those equations and writes the solution as this
    law. No solver integrates the state, so the law only fills in its value at the frames a run records. It gives the
    currents of a circuit, the torque of a motor, and the flows of a network of pipes.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of the algebraic state.

        value:
            A symbolic expression or a `Call` that gives the value.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        EquationBlocksLowering: Solves the equations that give algebraic states.
    """

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ConstraintLaw'


@dataclass(frozen=True)
class _RenewalLaw(BaseLaw):
    """A law that renews states after waiting times drawn anew at every renewal.

    The compiler runs it for a jump that waits on a clock, such as a walker that rests for a random time and then jumps.
    Every member of a group renews on its own clock. A renewal applies its reset to the states all at once, then draws
    the next waiting time from the states after the reset. Rate and noise laws move the states between renewals. It
    models the jumps of walkers, the failures and repairs of machines, and the firing of neurons.

    Read more in the user guide, under Laws.

    Args:
        waiting:
            The waiting time until the next renewal, usually a draw from a distribution with nonnegative support.

        reset:
            A mapping from state symbol to its new value, which may hold draws, or `None` to keep the states.

        label:
            The name of the renewal in the trajectory, or the empty string for the path of the element.

    See Also:
        JumpLaw: Changes states at random times.
    """

    waiting: object
    reset: Mapping[Expression, object] | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'JumpLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the states the renewal resets."""
        return tuple(self.reset or {})

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('jump', 'renewal', time=frozenset({'continuous'})))

    def _get_value(self, inputs: object) -> object:
        """Return the new values of the states at given values of the symbols of the reset.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The new value of every state the reset names.
        """
        return self._evaluate(dict(self.reset or {}), inputs)


@dataclass(frozen=True)
class _BilinearLaw(BaseLaw):
    """A law where members of two densities meet and change class.

    The engine turns a `RateLaw` whose whole rate is a `bilinear` form into this law, so encounters between two
    densities, such as the meeting of agents of two opinions, run as sparse sums over the pairs of classes instead of
    one expression per class. It changes the density of its target, and for a conserved form it also takes the matching
    loss from the first density. It moves opinions in a population, wealth between traders, and particles between energy
    levels.

    Read more in the user guide, under Extend the library.

    Args:
        target:
            The symbol of the density the law changes.

        first:
            The symbol of the first density.

        second:
            The symbol of the second density, or `None` for a linear redistribution of a conserved form.

        rate:
            The signed rate, a number or a parameter expression, or an array `r[h, k]` of them.

        outcomes:
            The array `B[h, k, i]` of the probabilities of the class in the target, or `None` for the class of the first
            density.

        conserved:
            Whether the law also takes the matching loss from the first density.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        EncounterKernel: Runs the encounters of a bilinear law.
        RateLaw: The law a bilinear rate comes from.
    """

    target: Expression
    first: Expression
    second: Expression | None
    rate: object
    outcomes: object = None
    _: KW_ONLY
    conserved: bool = False
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'RateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the densities the encounter changes, the first density and the target."""
        return (self.first,) if self.target is self.first else (self.first, self.target)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'rate',
                'bilinear',
                time=frozenset({'continuous'}),
                space=frozenset({'lattice', 'phase space'}),
            ),
        )

    def _get_value(self, inputs: object) -> object:
        """Return the rate and the outcome table at given symbol values.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The rate and the outcome table, or `None` for no table.
        """
        outcomes = None if self.outcomes is None else np.asarray(self.outcomes, dtype=object).tolist()
        return self._evaluate((np.asarray(self.rate, dtype=object).tolist(), outcomes), inputs)

    @staticmethod
    def _get_lowered(law: BaseLaw) -> BaseLaw:
        """Return the bilinear law of a rate of a bilinear form, or the law itself.

        Args:
            law:
                A law a component returns.

        Returns:
            law:
                The bilinear law of the form, with the target and the label of the rate law, or the law as it is.

        Raises:
            ValidationError:
                A rate holds a bilinear form next to other terms, or a conserved form changes a target other than its
                first density.
        """
        if not isinstance(law, RateLaw):
            return law
        forms = bilinears_in(law.value)
        if not forms:
            return law
        if not isinstance(law.value, Expression) or len(forms) > 1 or str(forms[0]) != str(law.value):
            error_msg = (
                f'The rate of {law.target} holds a bilinear form next to other terms. Give the form as the whole rate '
                'of its own rate law.'
            )
            raise ValidationError(error_msg)
        first, second, rate, outcomes, conserved = unpack_bilinear(forms[0])
        if conserved and str(first) != str(law.target):
            error_msg = (
                f'The conserved bilinear form of {first} changes {law.target}, but its loss leaves the first density. '
                'Target the first density.'
            )
            raise ValidationError(error_msg)
        target = first if str(first) == str(law.target) else law.target
        return _BilinearLaw(target, first, second, rate, outcomes, conserved=conserved, label=law.label)


@dataclass(frozen=True)
class _FluxLaw(BaseLaw):
    """A flux law the compiler reads from a conservation law of a field.

    A rate `-divergence(flux)` of a state of a finite-volume field becomes this law, which carries the flux of every
    dimension and the scheme of the field, so the finite-volume kernel computes the differences of the flux between
    cells.

    Args:
        target:
            The symbol of the conserved state.

        flux:
            The flux of every dimension.

        limiter:
            The slope limiter of the field.

        riemann:
            The numerical flux of the field.

        speed:
            The wave speed of the Rusanov flux, or `None`.

        label:
            The name of the rate law the flux comes from.
    """

    target: Target
    flux: Sequence[object]
    _: KW_ONLY
    limiter: str | None = 'minmod'
    riemann: str = 'rusanov'
    speed: object = None
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'RateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the conserved state."""
        return (self.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'rate',
                'flux',
                time=frozenset({'continuous'}),
                space=frozenset({'lattice', 'phase space', 'cell complex'}),
            ),
        )

    def _get_value(self, inputs: object) -> object:
        """Return the flux at given values of the symbols it reads.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            flux:
                The components of the flux.
        """
        return [self._evaluate(item, inputs) for item in self.flux]


FORMLESS_LAWS = (_BoundaryLaw, EventLaw, _BilinearLaw, _FluxLaw, _LinearProgramLaw, ObjectiveLaw)


@dataclass(frozen=True)
class _ArrayUpdateLaw(BaseLaw):
    """A law that replaces a whole array state by the output of a function.

    The compiler runs it for an `UpdateLaw` with `arrays=True`, whose value is a NumPy function of the whole array,
    such as `UpdateLaw(s.target.height, drop, arrays=True, stochastic=True)` with
    `def drop(values, *, random, **kwargs): ...`. At every step the function receives the state of every member as one
    array, shaped like the lattice or with one row per member of a group on the edges or hyperedges of a network. A
    state of several values per member has them on a last axis. The function also receives the keywords of every rule
    of an `UpdateLaw`: the parameters of the element, `time`, `space`, `degree`, which is `None`, and `random`, the
    generator when the law is stochastic and `None` otherwise. It topples a sandpile, flips the spins of a lattice, and
    moves the cells of a tissue.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of a lattice state, or the vector of the symbols of its components.

        function:
            The function `f(values, **kwargs)` of the array and the keywords of a rule.

        label:
            The name of the law, or the empty string for a law without one.

        score:
            The function `score(values, **kwargs)` of the array of a state on a `LatticeSpace` and the keywords of a
            rule, with `random` set to `None`, which returns one number per row, and which a run records at every
            frame as `<owner>.score`, or `None` for no record.

        stochastic:
            Whether the function draws numbers, so that it receives the random generator as `random`.

    See Also:
        UpdateLaw: Sets the new value of a state at every step.
    """

    target: Expression | FreeModuleElement
    function: Callable[..., object]
    _: KW_ONLY
    label: str = ''
    score: Callable[..., object] | None = None
    stochastic: bool = False

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice state the update changes, or the symbols of its components."""
        return tuple(self.target) if isinstance(self.target, FreeModuleElement) else (self.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'array',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
            ),
        )

    def _get_law_tags(self) -> LawTags:
        """Return the tags of this array update, a lattice alone with a score."""
        tags = super()._get_law_tags()
        return tags if self.score is None else replace(tags, space=frozenset({'lattice', 'phase space'}))

    def _check(self) -> None:
        """Raise an error for a function that cannot be called."""
        super()._check()
        if not callable(self.function):
            error_msg = f'The function of an array update must be callable, but it is {self.function!r}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class _RelaxationLaw(BaseLaw):
    """A law that drives a lattice once per step and relaxes it until it is stable.

    The compiler runs it for an `UpdateLaw` whose value calls `relax`, such as a sandpile that gets one grain per step
    and then topples until no site holds four grains. The drive laws run once per step, then the relaxing rules run
    again and again until `stable` holds, which makes one cascade. Each cascade that changes the lattice is recorded as
    an event with its size, its duration, and its area. It models avalanches of sand, earthquakes along a fault, and
    forest fires.

    Read more in the user guide, under Laws.

    Args:
        drive:
            The laws applied once per step, local rules or drives.

        relax:
            The laws applied in turn until the lattice is stable.

        stable:
            A function of the arrays of the targets of the laws that relax the lattice, in lattice shape,
            that returns whether the lattice is stable.

        max_iter:
            The largest number of iterations in one step.

        activity:
            A function of the arrays of the targets that returns a boolean array of the active sites of an iteration,
            or `None` to count the sites that change.

        label:
            The name of the cascade events, or the empty string for the path of the element.

    See Also:
        CascadeKernel: Runs the cascades of a lattice.
    """

    drive: Sequence[BaseLaw]
    relax: Sequence[BaseLaw]
    stable: Callable[..., bool]
    max_iter: int = 100000
    activity: Callable[..., object] | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice states the laws that relax the lattice update, each once."""
        return tuple(dict.fromkeys(target for law in self.relax for target in law._get_targets()))

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'relaxation',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
            ),
        )

    def _check(self) -> None:
        """Check every drive law and every law that relaxes the lattice."""
        super()._check()
        for law in (*self.drive, *self.relax):
            law._check()


KERNEL_FREE_LAWS = (
    _BilinearLaw,
    LocalRuleLaw,
    _ArrayUpdateLaw,
    _RelaxationLaw,
    _SampleLaw,
    _FluxLaw,
    _LinearProgramLaw,
    ObjectiveLaw,
)
LATTICE_LAWS = (LocalRuleLaw, _ArrayUpdateLaw, _RelaxationLaw, _SampleLaw)
