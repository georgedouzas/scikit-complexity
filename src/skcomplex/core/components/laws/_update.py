"""Define the law that gives the next value of a state after one discrete step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from types import SimpleNamespace
from typing import Any, ClassVar

from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement

from ...enums import ScheduleKind
from ...errors import ValidationError
from ..spaces import BaseNeighborhood
from ..spaces._discrete_time import _DiscreteTime
from ..types import Target
from ._base import BaseLaw
from ._call_spec import CallSpec
from ._local_rule import SCHEDULES, _LinearRule, _LocalRuleLaw, _OuterTotalisticRule, _TableRule, _TotalisticRule
from ._requirements_result import RequirementsResult
from ._topology_request import _TopologyRequest

RULES = ('table', 'totalistic', 'outer-totalistic', 'linear')
RULE_PARAMS = {
    'table': ('default', 'states'),
    'totalistic': ('default', 'states'),
    'outer-totalistic': ('default', 'states'),
    'linear': ('field',),
}
MEMBER_SCHEDULES = (None, ScheduleKind.SYNCHRONOUS, ScheduleKind.SEQUENTIAL)


@dataclass(frozen=True)
class UpdateLaw(BaseLaw):
    """A law that gives what a value becomes after one step of discrete time.

    It says what a value becomes at the next step, such as `UpdateLaw(s.insects.x, s.insects.r * s.insects.x * (1 -
    s.insects.x))` inside the interaction of a logistic map, where a population of insects grows and crowds itself out
    from year to year. Every update reads the values and the time at the start of the step, so the order of the laws
    does not matter. A value takes one update law, unless each of its laws says how it combines with the others, by
    `increment` or by `source`. With `neighborhood`, the law is a local rule that reads the neighbours of every cell of
    a lattice or node of a network, such as the Game of Life, and with `arrays`, a function of the whole array changes
    every member at once. Its target may also be a group, whose members each run a rule `rule(agent, system)` that may
    add and remove members, and with `request` the law requests a change of a network, such as
    `UpdateLaw(None, 0.1, request='rewire')`, whose value is the chance that the network changes. With
    `activity`, a run records every burst of activity connected in space and time as an event under the label of the
    law, such as a fire of a forest or a jam of cars. A population breeds from year to year, a cellular automaton steps
    its cells, an account earns interest every month, and a player revises a strategy every round.

    Read more in the user guide, under Laws.

    Args:
        target:
            The symbol of a scalar value, the column of symbols of a vector value, the group of a role, whose members
            run a rule, a tuple of values that a local rule sets together, or `None` for a law with a `request`.

        value:
            A symbolic expression, a `CallSpec`, or a function `f(t, values)` that gives the next value, the rule
            `rule(agent, system)` of the members of a group, the rule of the cells of a local rule, with `arrays`
            a NumPy function `f(values, **kwargs)` of the whole array of the value, or with `request` the chance that
            the request fires at every step for the member or edge the law runs for. The function of a local rule or
            of a whole array, and its score, receive the same keywords: every parameter of the element by name,
            `time`, the time of the step, `space`, the space of the value, `degree`, the number of neighbours of every
            cell of a local rule and `None` otherwise, and `random`. They take `**kwargs` for the keywords they ignore.

        label:
            The name of the law, or the empty string for a law without one.

        increment:
            Whether the value is the value plus a change, such as `x + 1`, whose change adds to the changes of the
            other update laws of the same value.

        source:
            The value the law moves members from, such as `0.0` for the healthy people of an epidemic, keeping every
            other value as it is, or `None`. Laws of one value with different sources add their changes.

        phase:
            The name of the phase of the step the law runs in, which the `phases` of the solver order,
            so each phase reads the values the phases before it set, or `None` for the default phase.

        neighborhood:
            The ordered neighbours of every cell that a local rule reads, such as
            `RadiusNeighborhood(1, metric='chebyshev')`, or `None` for a law of one member. Without `rule`, the value
            is then a function `f(*neighbours, **kwargs)`, or an object whose `get_table()` returns the mapping of a
            table, such as a rule code. A function receives one array per neighbour of every value it reads, in the
            order of the neighbourhood, and returns the next values of the target, or one array per value when the
            target is a tuple of values.

        rule:
            The kind of the local rule the value gives, or `None` for a function or a rule code. `'table'` takes a
            mapping from a pattern, a tuple of values in the order of the neighbourhood, to the next value, such as
            rule 30, `{(1, 0, 0): 1, (0, 1, 1): 1, (0, 1, 0): 1, (0, 0, 1): 1}`. `'totalistic'` takes a mapping from
            the sum of the neighbours to the next value, or a function of the array of sums. `'outer-totalistic'`
            takes a mapping from the pair of the value of a cell and the sum of its neighbours to the next value, or a
            function of the arrays of values and sums, such as the Game of Life, `{(0, 3): 1, (1, 2): 1, (1, 3): 1}`
            with `neighborhood=MOORE`. `'linear'` takes the coefficient of every neighbour, in neighbourhood order,
            and adds the neighbours with them, such as `(1, 1)` with the left and right neighbours for rule 90.

        rule_params:
            The settings of the rule, or `None` for the defaults. `'table'`, `'totalistic'`, and `'outer-totalistic'`
            take `default`, the next value of what a mapping leaves out, `0.0` by default, and `states`, the number of
            values of a cell, `2` by default, or `None` in a table for one more than the largest value in the
            patterns. `'linear'` takes `field`, `'GF(p)'` for the field of a prime number `p` of elements or `'QQ'`
            for the rationals, `'GF(2)'` by default.

        reads:
            The values whose neighbours a local rule reads, or `None` for its targets.

        schedule:
            The order in which the members or cells update, a schedule of `ScheduleKind`, or `None` for all at once.
            `'synchronous'` updates every member from the values at the start of the step. A law of one member also
            takes `'sequential'`, members one after the other in the order of `order` of `schedule_params`, each
            reading the values set before it. A local rule also takes `'random-sequential'`, one cell at a time in a
            random order, `'random-site'`, as many cells chosen at random, `'checkerboard'`, the two halves of a
            square lattice in turn, like the squares of a chessboard, and `'colored'`, groups of cells with no
            neighbours in common, in turn.

        schedule_params:
            The settings of the schedule, or `None`. `'sequential'` takes `order`, a symbolic expression of the
            values, parameters, and draws of a member, such as a random number, whose values order the members.

        score:
            A function `score(values, **kwargs)` of the whole array of a lattice value, which returns one number per
            row and which a run records at every frame as `<owner>.score`, or `None`. Only an update of the whole
            array takes it, and it never draws numbers.

        arrays:
            Whether the value is a NumPy function of the whole array of the value, shaped like the lattice or with
            one row per member, which replaces the value of every member at once.

        stochastic:
            Whether the function of a local rule or of a whole array draws numbers. Its keyword `random` is then a
            uniform number per cell of a local rule, or the random generator of the run for a whole array, and `None`
            otherwise.

        activity:
            A symbolic expression of the values of the member the law runs for, such as `where(cover == 2, 1, 0)` for
            a burning site, or `None`. A run reads it at the start and at the end of every step. A positive value marks
            the member as active and adds itself to the size of its event. Active members that are nearest neighbours
            of the space at one step, or the same member or nearest neighbours at consecutive steps, belong to one
            event, so two fires that touch are one fire. A member of no lattice or network connects only to itself. An
            event is recorded under the label of the law once none of its members is active, with its start time, its
            size, its duration in steps, its area, the number of distinct members, and its profile, the activity of
            every step. An event still active when the run ends is left out.

        request:
            The kind of a change of a network that the law requests, whose value is the chance that the request fires,
            or `None` for a law that sets values. The kind is `'add-edge'`, `'remove-edge'`, or `'rewire'` to change the
            edges of its layer, `'add-node'`, `'remove-node'`, or `'replace-node'` to change the nodes,
            `'add-hyperedge'` or `'remove-hyperedge'` to change the hyperedges, `'close-triangle'` to join two
            neighbours of a node, `'contract-edge'` to merge a neighbour into a node, or `'duplicate-node'` to copy a
            node. `'add-edge'` runs for a node, which joins `edges` new ends, or for an edge, whose kept end joins them.
            `'replace-node'` removes the node and adds a new node that joins new ends like `'add-node'`.
            `'add-hyperedge'` runs for a node, which forms a new hyperedge with `hyperedge - 1` other nodes drawn by
            `toward`, and `'remove-hyperedge'` runs for every hyperedge and removes it. `'close-triangle'` joins two
            neighbours of the node that are not yet joined, drawn uniformly, or for a node without such a pair joins it
            to `edges` nodes like `'add-edge'`. `'contract-edge'` draws a neighbour by `toward` and merges it into the
            node, which keeps the links of both on every layer. `'duplicate-node'` adds a copy of the node with its
            values, which joins new ends among the nodes joined to neither like a new node. The requests that fire apply
            after the step, in the order of the members and edges, and new ends are drawn among the nodes present that
            are not yet joined to the node, with weights `toward`.

        request_params:
            The settings of a change of a network, or `None` for the defaults. `edges` is the number of edges a new
            node or a node adding edges joins to other nodes, `1` by default. `toward` is a function of the namespace
            of a candidate node that returns its weight for a new end, such as `lambda node: neighbors(1)` for the
            degree of preferential attachment, or `None` for equal weights, and the namespace holds the node the new
            edge starts from as `node.source`. `keep` is the end of an edge that a rewiring keeps, and that an
            `'add-edge'` request fired for an edge starts its new edges from, `'source'` by default or `'target'`,
            where the source of an undirected edge is its first end in node order. `layer` is the layer whose edges
            the request changes, or `None` for the graph of the network. `values` are the initial values of a new node
            or edge as pairs of a name and a value, or a function of the random generator that draws the value for
            every new node or edge, or nothing for the defaults of its element. `hyperedge` is the size of the
            hyperedge a new node or the node of `'add-hyperedge'` forms with existing nodes, or `None` for no
            hyperedge. A new node with at least one edge to draw and no `independent` ends joins each member by an
            edge in place of `edges`, and its first two existing members are the ends of an edge drawn uniformly.
            Otherwise every other member is drawn by `toward`, and the hyperedge adds no edge. `independent` says
            whether every candidate node becomes a new end on its own with the probability `toward`, clipped to
            `[0, 1]`, in place of `edges` ends drawn by weight. `direction` is the direction of the new edges of a
            node on a directed layer, `'out'` from the node by default, `'in'` into it, or `'both'` for an edge each
            way, drawn apart with `independent` ends. `candidates` is the number of candidate edges an `'add-edge'`
            request draws for every edge it adds, keeping the one of the smallest `score`, and a request without a
            target runs once per step, each of its candidates joining two nodes not yet joined, drawn uniformly.
            `score` is a function of the namespace of a candidate end that returns the score of its edge, which reads
            the other end as `node.source`, or `None` for the first candidate, so a negated score adds the largest.
            `one` says whether the request runs at every step for one member drawn uniformly among the members
            present, in place of every member. `inherit` is the probability that the copy of `'duplicate-node'`
            inherits each link of the node, `1.0` by default, and `parent` the probability that it joins the node,
            `0.0` by default. `further` is the number of further edges a new node of `'add-node'` adds in the same
            step after its first `edges`, one at a time, `0` by default. Each joins a neighbour of a first contact
            drawn uniformly with probability `closing`, `1.0` by default, closing a triangle, and otherwise a node
            drawn by `toward` at the network with the edges added so far. Without a free neighbour of a first contact
            the end is drawn by `toward`. `mark` is the name of a variable of the member or edge the request fires
            for, set to 1 when it fires, such as `'added'` for a link that has added its shortcut, or `None` for no
            mark. A law that reads the mark fires the request only once.

    Raises:
        ValidationError:
            The value is a NumPy array, an increment law has a source, a local rule has a neighbourhood that is no
            neighbourhood, an unknown schedule, or a setting of a law of one member, a law has a score but no function
            of the whole array, `arrays` is given with a value that is no function or a target that is no value, or
            `stochastic` is given with a value that is no function of a local rule or of a whole array. The rule or
            the kind of a request is unknown, a key of `rule_params` or `request_params` is unknown, they are given
            without a rule or a request, the field of a linear rule is unknown, or a setting of a request has a bad
            value.

    See Also:
        RateLaw: Adds a rate to a derivative of a value in continuous time.
        JumpLaw: Fires a change of a network at a rate.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> x, r = var('x r')
        >>> law = UpdateLaw(x, r * x * (1 - x))
        >>> float(law.value.subs(x=0.5, r=3))
        0.75
    """

    law_tag: ClassVar[str] = 'update'

    target: Target | tuple[Target, ...] | SimpleNamespace | None
    value: object
    _: KW_ONLY
    label: str = ''
    increment: bool = False
    source: float | None = None
    phase: str | None = None
    neighborhood: BaseNeighborhood | None = None
    rule: str | None = None
    rule_params: Mapping[str, object] | None = None
    reads: Sequence[Target] | None = None
    schedule: str | None = None
    schedule_params: Mapping[str, object] | None = None
    score: Callable[..., object] | None = None
    arrays: bool = False
    stochastic: bool = False
    activity: object = None
    request: str | None = None
    request_params: Mapping[str, object] | None = None

    def _get_targets(self) -> tuple[object, ...]:
        """Return the state the update sets, the states a local rule sets together, or the kind of a request."""
        if self.request is not None:
            return (self.request,)
        if self.neighborhood is not None and isinstance(self.target, tuple):
            return self.target
        return (self.target,)

    def _get_sequence(self) -> object:
        """Return the expression that orders the members of a sequential schedule, or `None` for all at once."""
        if self.schedule != ScheduleKind.SEQUENTIAL:
            return None
        return (self.schedule_params or {}).get('order')

    @classmethod
    def _get_requirements(cls) -> RequirementsResult:
        """Return what the law requires of a system: discrete time."""
        return RequirementsResult(time=(_DiscreteTime,))

    def _get_local_rule(self) -> _LocalRuleLaw:
        """Return the local rule that the engine runs for a law with a neighbourhood.

        A stochastic law gives a function value a uniform number per cell as `random`.

        Returns:
            rule:
                The local rule of the law.

        Raises:
            ValidationError:
                The law has no neighbourhood.
        """
        if self.neighborhood is None:
            error_msg = f'The update law {self.label!r} has no neighbourhood, so it is no local rule.'
            raise ValidationError(error_msg)
        return _LocalRuleLaw(
            self.target,
            self.neighborhood,
            self._get_rule(),
            reads=None if self.reads is None else tuple(self.reads),
            schedule=self.schedule or 'synchronous',
            stochastic=self.stochastic,
            label=self.label,
            activity=self.activity,
        )

    def _get_rule(self) -> object:
        """Return the record of the rule of a local rule, or its value without a rule."""
        params: dict[str, Any] = dict(self.rule_params or {})
        value: Any = self.value
        if self.rule == 'table':
            return _TableRule(value, **params)
        if self.rule == 'totalistic':
            return _TotalisticRule(value, **params)
        if self.rule == 'outer-totalistic':
            return _OuterTotalisticRule(value, **params)
        if self.rule == 'linear':
            return _LinearRule(value, **params)
        return self.value

    def _get_request(self) -> _TopologyRequest | None:
        """Return the record of the network change the law requests, or `None`."""
        if self.request is None:
            return None
        return self._get_request_of(self.request, self.request_params)

    def _check_rule(self) -> None:
        """Raise an error for a bad rule, a bad setting, or a rule with no neighbourhood."""
        owner = f'The update law {self.label!r}'
        if self.rule is None:
            if self.rule_params is not None:
                error_msg = (
                    f'{owner} has `rule_params` but no rule. Give the rule, such as '
                    "UpdateLaw(s.target.alive, mapping, neighborhood=MOORE, rule='table', rule_params={'default': 0})."
                )
                raise ValidationError(error_msg)
            return
        if self.rule not in RULES:
            error_msg = f'{owner} has the unknown rule {self.rule!r}. Use one of {", ".join(RULES)}.'
            raise ValidationError(error_msg)
        if self.neighborhood is None:
            error_msg = f'{owner} has the rule {self.rule!r} but no neighbourhood, which a local rule reads.'
            raise ValidationError(error_msg)
        if self.rule_params is not None and not isinstance(self.rule_params, Mapping):
            error_msg = f'{owner} has rule_params {self.rule_params!r}. Give a dict of the settings of the rule.'
            raise ValidationError(error_msg)
        allowed = RULE_PARAMS[self.rule]
        unknown = [key for key in self.rule_params or {} if key not in allowed]
        if unknown:
            error_msg = (
                f'{owner} has the unknown key {unknown[0]!r} in rule_params. The rule {self.rule!r} takes '
                f'{", ".join(allowed)}.'
            )
            raise ValidationError(error_msg)
        given = (self.rule_params or {}).get('field', 'GF(2)')
        field = str(given).replace(' ', '')
        if field != 'QQ' and not (field.startswith('GF(') and field.endswith(')') and field[3:-1].isdigit()):
            error_msg = f"{owner} has the unknown field {given!r} in rule_params. Use 'QQ' or 'GF(p)' for a prime p."
            raise ValidationError(error_msg)

    def _check_target(self) -> None:
        """Raise an error for a bad request, a request with a target, or `request_params` without a request."""
        owner = f'The update law {self.label!r}'
        if isinstance(self.target, str):
            error_msg = (
                f'{owner} has the target {self.target!r}, but a target is a symbol, a vector of symbols, a tuple of '
                'them, or the group of a role. Give a change of a network as `request`, such as UpdateLaw(None, 0.1, '
                "request='rewire')."
            )
            raise ValidationError(error_msg)
        if self.request is not None:
            if self.target is not None:
                error_msg = (
                    f'{owner} has the request {self.request!r} and the target {self.target!r}. A request changes the '
                    'network and sets no value, so give the target None, such as '
                    "UpdateLaw(None, 0.1, request='rewire')."
                )
                raise ValidationError(error_msg)
            self._check_request(self.request, self.request_params, owner, 'request_params')
        elif self.request_params is not None:
            error_msg = (
                f'{owner} has `request_params` but no request. Give the kind of the change of a network, such as '
                "UpdateLaw(None, 0.1, request='rewire', request_params={'keep': 'target'})."
            )
            raise ValidationError(error_msg)
        elif self.target is None:
            error_msg = f'{owner} has no target. Give the value it sets, or the change of a network as `request`.'
            raise ValidationError(error_msg)

    def _check_local_rule(self) -> None:
        """Raise an error for a bad neighbourhood or schedule of a local rule.

        A setting of a law of one member, such as `phase`, is an error too.
        """
        if self.neighborhood is None:
            if self.reads is not None:
                error_msg = (
                    f'The update law {self.label!r} has `reads` but no neighbourhood. Only a local rule takes them, '
                    'such as UpdateLaw(s.target.x, rule, neighborhood=MOORE, reads=[s.target.y]).'
                )
                raise ValidationError(error_msg)
            self._check_schedule()
            return
        if not isinstance(self.neighborhood, BaseNeighborhood):
            error_msg = (
                f'The neighbourhood of the update law {self.label!r} is {self.neighborhood!r}. Give a neighbourhood, '
                'such as RadiusNeighborhood(1).'
            )
            raise ValidationError(error_msg)
        if self.schedule is not None and self.schedule not in SCHEDULES:
            error_msg = (
                f'The local rule {self.label!r} has the unknown schedule {self.schedule!r}. Use one of '
                f'{", ".join(SCHEDULES)}.'
            )
            raise ValidationError(error_msg)
        settings = {'increment': self.increment, 'source': self.source, 'schedule_params': self.schedule_params}
        settings['phase'] = self.phase
        given = [name for name, item in settings.items() if item is not None and item is not False]
        if given:
            error_msg = (
                f'The update law {self.label!r} has a neighbourhood and {", ".join(given)}, which only a law of one '
                'member takes. A local rule sets every cell from its neighbours at once or by its schedule.'
            )
            raise ValidationError(error_msg)

    def _check_schedule(self) -> None:
        """Raise an error for a bad schedule of a law of one member, or `schedule_params` it does not take."""
        owner = f'The update law {self.label!r}'
        if self.schedule not in MEMBER_SCHEDULES:
            accepted = ', '.join(str(item) for item in MEMBER_SCHEDULES if item is not None)
            error_msg = (
                f'{owner} has the schedule {self.schedule!r}, which a law of one member does not take. Use one of '
                f'{accepted}, or a neighbourhood for the schedules of a local rule.'
            )
            raise ValidationError(error_msg)
        params = self.schedule_params
        if self.schedule != ScheduleKind.SEQUENTIAL:
            if params is not None:
                error_msg = f"{owner} has `schedule_params`, which only the schedule 'sequential' takes."
                raise ValidationError(error_msg)
            return
        if not isinstance(params, Mapping) or set(params) != {'order'} or params['order'] is None:
            error_msg = (
                f"{owner} has the schedule 'sequential' with schedule_params {params!r}. Give the expression that "
                "orders the members, such as schedule_params={'order': draw('turn', 'uniform')}."
            )
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for an array value, an increment with a source, or a bad rule.

        Raises:
            ValidationError:
                The value is a NumPy array, an increment law has a source, a local rule has a neighbourhood that
                is no neighbourhood, an unknown schedule, an unknown rule, or a setting of a law of one member, or a
                request or one of its settings is bad.
        """
        super()._check()
        self._check_array('value')
        if self.increment and self.source is not None:
            error_msg = (
                f'The update law {self.label!r} is an increment with the source {self.source!r}. An increment changes '
                'every value, so give it no source.'
            )
            raise ValidationError(error_msg)
        self._check_target()
        self._check_rule()
        self._check_local_rule()
        self._check_arrays()
        self._check_activity()

    def _check_activity(self) -> None:
        """Raise an error for an activity that is no expression or that has no label."""
        if self.activity is None:
            return
        if not isinstance(self.activity, Expression | int | float):
            error_msg = (
                f'The update law {self.label!r} has the activity {self.activity!r}, which is no symbolic expression. '
                'Give an expression of the values of its member, such as where(cover == 2, 1, 0).'
            )
            raise ValidationError(error_msg)
        if not self.label:
            error_msg = (
                'An update law with an activity has no label, which its events take. Give one, such as '
                "UpdateLaw(s.target.cover, burn, neighborhood=NEAREST, activity=where(cover == 2, 1, 0), label='fire')."
            )
            raise ValidationError(error_msg)

    def _check_arrays(self) -> None:
        """Raise an error for a score, `arrays`, or `stochastic` on a law of one value."""
        function = callable(self.value) and not isinstance(self.value, Expression | CallSpec)
        if self.stochastic and (not function or (not self.arrays and self.neighborhood is None)):
            error_msg = (
                f'The update law {self.label!r} is stochastic, which only a function of a local rule or of a whole '
                f'array takes, but its value is {self.value!r}. Give one, such as '
                'UpdateLaw(s.target.height, drop, arrays=True, stochastic=True).'
            )
            raise ValidationError(error_msg)
        if self.score is not None and not self.arrays:
            error_msg = (
                f'The update law {self.label!r} has a score, which only an update of a whole array by a function '
                'takes, such as UpdateLaw(s.target.s, accept, arrays=True, score=energy).'
            )
            raise ValidationError(error_msg)
        if not self.arrays:
            return
        state = isinstance(self.target, Expression | FreeModuleElement)
        if not state or not function or self.neighborhood is not None:
            error_msg = (
                f'The update law {self.label!r} has `arrays=True`, which takes a function of the whole array of a '
                f'value and no neighbourhood, but its target is {self.target!r} and its value {self.value!r}. Give '
                'one, such as UpdateLaw(s.target.height, drop, arrays=True) with def drop(values, **kwargs): ...'
            )
            raise ValidationError(error_msg)

    def _get_value(self, inputs: object) -> object:
        """Return the next value at given values of the symbols it reads.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value, and for a local rule `space`, the
                space of the cells.

        Returns:
            value:
                The next value.
        """
        if self.neighborhood is not None:
            rule = self._get_local_rule()
            rule._check()
            return rule._get_value(inputs)
        return self._evaluate(self.value, inputs)
