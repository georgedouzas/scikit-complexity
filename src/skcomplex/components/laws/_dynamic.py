"""Define the law that states how values change over time."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections.abc import Mapping
from typing import Any

from ._base import BaseTerm
from ._event import EventLaw
from ._jump import JumpLaw
from ._law import BaseLaw
from ._noise import NoiseLaw
from ._rate import RateLaw
from ._update import UpdateLaw
from .utils import draw
from .utils._counts import COUNT_REQUESTS, _Count

NOISE_KEYS = frozenset({'convention', 'process', 'conserved', 'hurst'})
UPDATE_KEYS = frozenset(
    {'source', 'neighborhood', 'reads', 'rule', 'rule_params', 'arrays', 'score', 'stochastic', 'activity', 'order'},
)
JUMP_KEYS = frozenset({'frequency', 'probability', 'waiting', 'change', 'reset'})
CLOCKS = ('frequency', 'probability', 'waiting')
EVENT_KEYS = frozenset({'when', 'reset', 'direction', 'stop'})
CONTINUOUS = ('rate', 'noise')
DISCRETE = ('update', 'increment')


class DynamicLaw(BaseLaw):
    """A law that states how values change over time.

    It holds every term of a change of its `target`: a rate of change in continuous time, a random kick added to it,
    the next value or the change of a step in discrete time, jumps at random times or after a waiting time, and events
    that reset values when a condition crosses zero. A ball falls by `DynamicLaw(target=s.x.diff(s.t, 2), rate=-s.g)`,
    a population follows the logistic map by `DynamicLaw(target=s.n, update=s.r * s.n * (1 - s.n))`, and an infection
    moves one person at a time by `DynamicLaw(jumps={'infection': {'frequency': s.b * s.S * s.I, 'change': {s.S: -1,
    s.I: +1}}})`. Laws on the same value add up, so each cause of a change writes its own law.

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
        Interaction: Returns the laws of the elements its roles bind.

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
        self._check_count_jump(name, jump)

    def _check_count_jump(self, name: str, jump: Mapping[str, Any]) -> None:
        """Raise an error for a jump that changes a count with other values, or not by -1."""
        change = dict(jump.get('change') or {})
        counts = [key for key in change if isinstance(key, _Count)]
        if not counts:
            return
        if len(change) > 1 or jump.get('reset') is not None:
            error_msg = (
                f'The jump {name!r} changes the count of a {counts[0].kind} and other values. Give the change of a '
                'count a jump of its own.'
            )
            raise self._get_error(error_msg)
        if change[counts[0]] != -1:
            error_msg = (
                f'The jump {name!r} changes the count of a {counts[0].kind} by {change[counts[0]]!r}. A change of -1 '
                f'removes the {counts[0].kind}, and a jump adds members through the role `created` or edges through '
                "`along='pairs'`."
            )
            raise self._get_error(error_msg)

    def _get_draw_name(self, jump: str) -> str:
        """Return the name of the draw that fires a jump of discrete time."""
        return re.sub(r'\W', '_', f'jump_{self.label}_{jump}' if self.label else f'jump_{jump}')

    def _get_jump_terms(self, name: str, jump: Mapping[str, Any]) -> list[BaseTerm]:
        """Return the terms of one jump, a jump law or increments drawn each step."""
        change = jump.get('change')
        reset = jump.get('reset')
        counts = [key for key in dict(change or {}) if isinstance(key, _Count)]
        if counts:
            request = COUNT_REQUESTS[counts[0].kind]
            if jump.get('frequency') is not None:
                return [JumpLaw(jump['frequency'], request=request, label=name)]
            return [UpdateLaw(None, jump['probability'], request=request, label=name)]
        if jump.get('waiting') is not None:
            return [JumpLaw(waiting=jump['waiting'], reset=reset, label=name)]
        if jump.get('frequency') is not None:
            if reset is not None:
                error_msg = f'The jump {name!r} has a `frequency` and a `reset`. Give its changes in `change`.'
                raise self._get_error(error_msg)
            return [JumpLaw(jump['frequency'], change, label=name)]
        fires = draw(self._get_draw_name(name), 'bernoulli', p=jump['probability'])
        terms: list[BaseTerm] = [
            UpdateLaw(value, amount * fires, increment=True, label=name) for value, amount in dict(change or {}).items()
        ]
        terms += [
            UpdateLaw(value, fires * new + (1 - fires) * value, label=name) for value, new in dict(reset or {}).items()
        ]
        return terms

    def _get_terms(self) -> list[BaseTerm]:
        """Return the terms the law holds, one or more per field it uses."""
        terms: list[BaseTerm] = []
        if self.rate is not None:
            terms.append(RateLaw(self.target, self.rate, label=self.label))
        if self.noise is not None:
            terms.append(NoiseLaw(self.target, self.noise, label=self.label, **dict(self.noise_params or {})))
        settings = dict(self.update_params or {})
        if 'order' in settings:
            settings['schedule_params'] = {'order': settings.pop('order')}
        if self.update is not None:
            terms.append(UpdateLaw(self.target, self.update, label=self.label, **settings))
        if self.increment is not None:
            terms.append(UpdateLaw(self.target, self.increment, increment=True, label=self.label, **settings))
        for name, jump in (self.jumps or {}).items():
            terms += self._get_jump_terms(name, jump)
        for name, event in (self.events or {}).items():
            terms.append(
                EventLaw(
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
            if params[name] is not None and self.target is None:
                error_msg = f'`{name}` needs a `target`, the value it changes.'
                raise self._get_error(error_msg)
        self._check_keys('noise_params', self.noise_params, NOISE_KEYS)
        self._check_keys('update_params', self.update_params, UPDATE_KEYS)
        self._check_groups()
