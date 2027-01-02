"""Define the law that states how values change over time."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections.abc import Mapping
from typing import Any

from ...errors import ValidationError
from ._base import BaseTerm
from ._dissipator import DissipatorTerm
from ._event import EventTerm
from ._generator import GeneratorTerm
from ._jump import JumpTerm
from ._law import BaseLaw
from ._noise import NoiseTerm
from ._rate import RateTerm
from ._update import UpdateTerm
from .utils import draw, has_operator
from .utils._network import _NetworkJump
from .utils._objectives import _RunObjective

NOISE_KEYS = frozenset({'convention', 'process', 'conserved', 'hurst'})
UPDATE_KEYS = frozenset(
    {'source', 'neighborhood', 'reads', 'rule', 'rule_params', 'arrays', 'score', 'stochastic', 'activity', 'order'},
)
JUMP_KEYS = frozenset(
    {
        'frequency',
        'probability',
        'waiting',
        'change',
        'reset',
        'weight',
        'fire',
        'draw',
        'candidates',
        'score',
        'otherwise',
    },
)
CLOCKS = ('frequency', 'probability', 'waiting')
EVENT_KEYS = frozenset({'when', 'reset', 'direction', 'stop'})
CONTINUOUS = ('rate', 'noise')
DISCRETE = ('update', 'increment')


class DynamicLaw(BaseLaw):
    """A law that states how values change over time.

    It holds every term of a change of its `target`: a rate of change in continuous time, a random kick added to it, the
    next value or the change of a step in discrete time, jumps at random times or after a waiting time, and events that
    reset values when a condition crosses zero. A ball falls by `DynamicLaw(target=x.diff(t, 2), rate=-g)`, a population
    follows the logistic map by `DynamicLaw(target=n, update=r * n * (1 - n))`, and an infection moves one person at a
    time by `DynamicLaw(jumps={'infection': {'frequency': b * S * I, 'change': {S: -1, I: +1}}})`, where each name is a
    value the law reads by path, such as `x = system.get_value('ball.x')`. Laws on the same value add up, so each cause
    of a change writes its own law.

    Read more in the user guide, under Laws.

    Args:
        target:
            The value that changes: a symbol, a derivative of it such as `x.diff(t, 2)`, the column of symbols of a
            vector value, a mapping from the symbol of each stock of a flow to the sign of its change, or the role of a
            group whose members run a rule. `None` for a law whose jumps or events name their own values.

        rate:
            The rate of change of `target` in continuous time, a symbolic expression, a `Call`, or a function
            `f(t, values)`.

        noise:
            The size of a random kick added to the change of `target` in continuous time.

        noise_params:
            The settings of the noise, `convention`, `process`, `conserved`, and `hurst`, or `None` for their defaults.

        update:
            The next value of `target` after one step of discrete time.

        increment:
            The change added to `target` at each step of discrete time, which adds to the changes of other laws.

        update_params:
            The settings of the update, `source`, `neighborhood`, `reads`, `rule`, `rule_params`, `arrays`, `score`,
            `stochastic`, `activity`, an expression whose positive values mark a member as active, and `order`, an
            expression whose values order the members of a `'sequential'` schedule, or `None` for their defaults.

        jumps:
            The jumps of the law keyed by name. Each is a dict of `frequency` in continuous time, `probability` in
            discrete time, or `waiting`, with `change` and `reset`.

        events:
            The events of the law keyed by name. Each is a dict of `when`, `reset`, `direction`, and `stop`.

        label:
            The name that solvers and trajectories give the law, or the empty string for none.

    See Also:
        StaticLaw: States which values are allowed or chosen.
        Interaction: Returns the laws that read and change values by path.

    Examples:
        >>> from sage.all__sagemath_symbolics import function, var
        >>> from skcomplex.components.laws import DynamicLaw
        >>> t, g = var('t g')
        >>> x = function('x')(t)
        >>> DynamicLaw(target=x.diff(t, 2), rate=-g).rate
        -g
    """

    def __init__(
        self,
        *,
        target: object = None,
        rate: object = None,
        noise: object = None,
        noise_params: Mapping[str, Any] | None = None,
        update: object = None,
        increment: object = None,
        update_params: Mapping[str, Any] | None = None,
        jumps: Mapping[str, Mapping[str, Any]] | None = None,
        events: Mapping[str, Mapping[str, Any]] | None = None,
        label: str = '',
    ) -> None:
        self.target = target
        self.rate = rate
        self.noise = noise
        self.noise_params = noise_params
        self.update = update
        self.increment = increment
        self.update_params = update_params
        self.jumps = jumps
        self.events = events
        self.label = label

    def _check_jump(self, name: str, jump: Mapping[str, Any]) -> None:
        """Raise an error for a jump without one clock that fits the time of the law."""
        self._check_keys(f'jumps[{name!r}]', jump, JUMP_KEYS)
        if self._is_collapse(jump):
            self._check_collapse(name, jump)
            return
        clocks = [key for key in CLOCKS if jump.get(key) is not None]
        if len(clocks) != 1:
            error_msg = (
                f'The jump {name!r} needs one clock, `frequency` in continuous time, `probability` in discrete time, '
                f'or `waiting`, not {clocks or "none"}.'
            )
            raise self._get_error(error_msg)
        params = self.get_params(deep=False)
        continuous = [key for key in CONTINUOUS if params[key] is not None]
        discrete = [key for key in DISCRETE if params[key] is not None]
        if clocks[0] == 'probability' and continuous:
            error_msg = (
                f'The jump {name!r} has a `probability`, which needs discrete time, but the law has `{continuous[0]}` '
                'of continuous time. Give the jump a `frequency`.'
            )
            raise self._get_error(error_msg)
        if clocks[0] == 'frequency' and discrete:
            error_msg = (
                f'The jump {name!r} has a `frequency`, which needs continuous time, but the law has `{discrete[0]}` '
                'of discrete time. Give the jump a `probability`.'
            )
            raise self._get_error(error_msg)
        if clocks[0] == 'waiting' and jump.get('change') is not None:
            error_msg = f'The jump {name!r} has a `waiting` time, which excludes `change`. Set its values in `reset`.'
            raise self._get_error(error_msg)
        self._get_network_request(name, jump)

    @staticmethod
    def _is_collapse(jump: Mapping[str, Any]) -> bool:
        """Return whether a jump is a Lindblad term, whose change is a collapse operator."""
        change = jump.get('change')
        return change is not None and not isinstance(change, Mapping) and has_operator(change)

    def _check_collapse(self, name: str, jump: Mapping[str, Any]) -> None:
        """Raise an error for a Lindblad jump without a frequency or with other keys."""
        others = sorted(key for key in jump if key not in {'frequency', 'change'})
        if jump.get('frequency') is None or others:
            error_msg = (
                f'The jump {name!r} has a collapse operator as its `change`, a Lindblad term of a state of a Hilbert '
                f'space, so it takes only its rate as `frequency`, not {others or ["no frequency"]}.'
            )
            raise self._get_error(error_msg)

    def _get_network_request(self, name: str, jump: Mapping[str, Any]) -> tuple[str, dict] | None:
        """Return the request of a jump that changes a network, or `None`."""
        try:
            return _NetworkJump._get_request(name, jump, getattr(self, 'roles_', None))
        except ValidationError as error:
            raise self._get_error(str(error)) from error

    def _get_draw_name(self, jump: str) -> str:
        """Return the name of the draw that fires a jump of discrete time."""
        return re.sub(r'\W', '_', f'jump_{self.label}_{jump}' if self.label else f'jump_{jump}')

    def _get_further(self) -> dict[str, object]:
        """Return the further edges that close triangles of a created node, from a jump."""
        requests = {
            name: self._get_network_request(name, jump)
            for name, jump in (self.jumps or {}).items()
            if not self._is_collapse(jump)
        }
        further = [name for name, request in requests.items() if request is not None and request[0] == 'further']
        if not further:
            return {}
        name, jump = further[0], dict(self.jumps or {})[further[0]]
        created = [found for found in requests.values() if found is not None and found[0] == 'add-node']
        closing = jump.get('probability')
        if len(further) > 1 or len(created) != 1 or not dict(created[0][1]).get('edges'):
            error_msg = (
                f'The jump {name!r} closes triangles with the first contacts of a created node, so its law needs one '
                'more jump that creates the node and joins it to its first contacts by `weight`.'
            )
            raise self._get_error(error_msg)
        if not isinstance(closing, int | float) or not 0.0 <= closing <= 1.0:
            error_msg = (
                f'The jump {name!r} closes a triangle with each further edge with its `probability`, a number between '
                f'0 and 1, not {closing!r}.'
            )
            raise self._get_error(error_msg)
        found = requests[name]
        return {**(found[1] if found is not None else {}), 'closing': float(closing)}

    def _get_jump_terms(self, name: str, jump: Mapping[str, Any]) -> list[BaseTerm]:
        """Return the terms of one jump, a jump law or increments drawn each step."""
        change = jump.get('change')
        reset = jump.get('reset')
        request = self._get_network_request(name, jump)
        if request is not None and request[0] == 'further':
            return []
        if request is not None:
            kind, params = request
            if kind == 'add-node':
                params = {**params, **self._get_further()}
            if jump.get('frequency') is not None:
                return [JumpTerm(jump['frequency'], request=kind, request_params=params or None, label=name)]
            return [UpdateTerm(None, jump['probability'], request=kind, request_params=params or None, label=name)]
        if jump.get('waiting') is not None:
            return [JumpTerm(waiting=jump['waiting'], reset=reset, label=name)]
        if jump.get('frequency') is not None:
            if reset is not None:
                error_msg = f'The jump {name!r} has a `frequency` and a `reset`. Give its changes in `change`.'
                raise self._get_error(error_msg)
            return [JumpTerm(jump['frequency'], change, label=name)]
        fires = draw(self._get_draw_name(name), 'bernoulli', p=jump['probability'])
        terms: list[BaseTerm] = [
            UpdateTerm(value, amount * fires, increment=True, label=name)
            for value, amount in dict(change or {}).items()
        ]
        terms += [
            UpdateTerm(value, fires * new + (1 - fires) * value, label=name) for value, new in dict(reset or {}).items()
        ]
        return terms

    def _get_terms(self) -> list[BaseTerm]:
        """Return the terms the law holds, one or more per field it uses."""
        terms: list[BaseTerm] = []
        if self.rate is not None and has_operator(self.rate):
            terms.append(GeneratorTerm(self.rate, label=self.label))
        elif self.rate is not None:
            terms.append(RateTerm(self.target, self.rate, label=self.label))
        if self.noise is not None:
            terms.append(NoiseTerm(self.target, self.noise, label=self.label, **dict(self.noise_params or {})))
        settings = dict(self.update_params or {})
        if 'order' in settings:
            settings['schedule_params'] = {'order': settings.pop('order')}
        if self.update is not None:
            terms.append(UpdateTerm(self.target, self.update, label=self.label, **settings))
        if self.increment is not None:
            terms.append(UpdateTerm(self.target, self.increment, increment=True, label=self.label, **settings))
        for name, jump in (self.jumps or {}).items():
            collapse = self._is_collapse(jump)
            terms += [DissipatorTerm(jump['change'], jump['frequency'], label=name)] if collapse else []
            terms += [] if collapse else self._get_jump_terms(name, jump)
        for name, event in (self.events or {}).items():
            terms.append(
                EventTerm(
                    event['when'],
                    event.get('reset'),
                    direction=event.get('direction', 0),
                    terminal=event.get('stop', False),
                    label=name,
                ),
            )
        return terms

    def _check_groups(self) -> None:
        """Raise an error for invalid jumps or events."""
        for name, group in (('jumps', self.jumps), ('events', self.events)):
            if group is not None and (not isinstance(group, Mapping) or not all(isinstance(key, str) for key in group)):
                error_msg = f'`{name}` must be a dict keyed by the name of each of its {name}, not {group!r}.'
                raise self._get_error(error_msg)
        for name, jump in (self.jumps or {}).items():
            if not isinstance(jump, Mapping):
                error_msg = f'The jump {name!r} must be a dict of its clock, `change`, and `reset`, not {jump!r}.'
                raise self._get_error(error_msg)
            self._check_jump(name, jump)
        for name, event in (self.events or {}).items():
            self._check_keys(f'events[{name!r}]', event, EVENT_KEYS, required=('when',))

    def _check(self) -> None:
        """Raise an error for a field the law cannot take.

        A step of discrete time excludes a rate or a noise of continuous time, each jump has one clock that fits the
        time of the law, and the settings dicts take only their own keys.

        Raises:
            ValidationError:
                A field is invalid, named in the message.
        """
        super()._check()
        params = self.get_params(deep=False)
        if all(params[name] is None for name in (*CONTINUOUS, *DISCRETE, 'jumps', 'events')):
            error_msg = (
                'The law states no change. Give it a `rate`, `noise`, `update`, `increment`, `jumps`, or `events`.'
            )
            raise self._get_error(error_msg)
        self._check_exclusive('update', 'increment', 'Give the next value in `update` or the change in `increment`.')
        for step in DISCRETE:
            for change in CONTINUOUS:
                self._check_exclusive(step, change, f'State the step and the `{change}` in two laws.')
        for name in (*CONTINUOUS, *DISCRETE):
            operator = name == 'rate' and has_operator(params[name])
            if params[name] is not None and self.target is None and not operator:
                error_msg = f'`{name}` needs a `target`, the value it changes.'
                raise self._get_error(error_msg)
        for name, value in params.items():
            if _RunObjective._holds_helpers(value):
                error_msg = f'`{name}` holds `integral` or `final`, which belong to the objective of a `StaticLaw`.'
                raise self._get_error(error_msg)
        self._check_keys('noise_params', self.noise_params, NOISE_KEYS)
        self._check_keys('update_params', self.update_params, UPDATE_KEYS)
        self._check_groups()
        self._get_further()
