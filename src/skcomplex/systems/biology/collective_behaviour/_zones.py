"""Define zone coupling.

Agents couple to the other agents within priority zones around them, as fish and birds in a school or a flock.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt

from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.errors import ValidationError
from ....core.types import Array, Role

REDUCTIONS = ('sum', 'mean')
RADIUS_DEFAULTS: tuple[str, int] = ('sum', 0)
RADIUS_SIZES = (2, 3, 4)


type AgentCombination = Callable[[AgentViewProtocol, SystemViewProtocol, Array | None, int | None], npt.ArrayLike]
type Radius = (
    tuple[float | str, Callable[..., object]]
    | tuple[float | str, Callable[..., object], str]
    | tuple[float | str, Callable[..., object], str, int]
)
type Bound = float | str | None


class ZoneCouplingInteraction(Interaction):
    """Coupling of every agent of a group to the other agents within priority zones.

    Every agent runs the coupling in its own activation in the phase `phase`. Every tuple
    `(radius, function, reduce, priority)` of `radii` gives the vector `function(agent, other, system)` of every other
    agent of the source group, or of the target group, within its radius, reduced by its sum or mean. Only the radii of
    the highest priority that hold another agent count, and their reductions add up. The states `write` of the agent
    form a vector `v`, which becomes `combine(agent, system, reduction, priority)`, or `v` plus the reduction by
    default, where `reduction` and `priority` are `None` when no radius holds another agent. The vector then turns from
    its current direction toward its new one by at most `max_angle`, keeping the new norm, and its norm is clipped
    between `min_norm` and `max_norm`. A zero vector stays zero.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of the agents.

        source:
            The path of the group of the other agents, or `None` for the agents of the target.

        write:
            The names of the components of the vector of the agent, primed for a derivative, such as `"x'"`.

        combine:
            The next vector, a callable of the agent, the system view, the reduction, and its priority, or `None` for
            the vector plus the reduction.

        radii:
            The terms over the radii around an agent, tuples `(radius, function, reduce, priority)`. The radius is a
            number or the name of a parameter of the agent, the function of the agent, the other agent, and the system
            view returns a vector, `reduce` is `'sum'`, the default, or `'mean'`, and the priority, `0` by default,
            ranks the radii, higher first.

        max_angle:
            The largest angle in radians the vector turns, a number, the name of a parameter of the agent, or `None`
            for no bound.

        min_norm:
            The smallest norm of the vector, a number, the name of a parameter, or `None`.

        max_norm:
            The largest norm of the vector, a number, the name of a parameter, or `None`.

        phase:
            The phase of the step the agents run in, or `None` for the default phase.

    Raises:
        ValidationError:
            The target is not one group, there is no radius, a radius is invalid, or a bound is negative, raised by
            `prepare`.

    Examples:
        >>> from skcomplex.systems.biology.collective_behaviour import ZoneCouplingInteraction
        >>> term = (1.0, lambda agent, other, system: (0, 0), 'mean')
        >>> zones = ZoneCouplingInteraction('zones', target='fish', write=('vx', 'vy'), radii=[term], max_norm=2.0)
        >>> zones.prepare().max_norm
        2.0
    """

    law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: str | None = None,
        write: str | Sequence[str] = 'x',
        combine: AgentCombination | None = None,
        radii: Sequence[Radius] = (),
        max_angle: Bound = None,
        min_norm: Bound = None,
        max_norm: Bound = None,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.write = write
        self.combine = combine
        self.radii = radii
        self.max_angle = max_angle
        self.min_norm = min_norm
        self.max_norm = max_norm
        self.phase = phase

    def _check_arguments(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The target is not one group, there is no radius, a radius is invalid, or a bound is negative.
        """
        super()._check_arguments()
        if not self.radii or not isinstance(self.target, str):
            error_msg = f'The zone coupling {self.label!r} needs one group of agents and at least one radius.'
            raise ValidationError(error_msg)
        for index, item in enumerate(self.radii):
            self._check_radius(index, item)
        for name, value in (('max_angle', self.max_angle), ('min_norm', self.min_norm), ('max_norm', self.max_norm)):
            if value is not None and not isinstance(value, str) and not value >= 0:
                error_msg = (
                    f'The {name} of the zone coupling {self.label!r} is {value!r}. Give a nonnegative number, the name '
                    'of a parameter, or None.'
                )
                raise ValidationError(error_msg)

    def _check_radius(self, index: int, item: object) -> None:
        """Raise an error for a radius tuple of a bad length, reduction, function, or radius.

        Args:
            index:
                The position of the tuple in `radii`.

            item:
                The tuple of the radius.

        Raises:
            ValidationError:
                The tuple has not two to four items, the reduction is unknown, the function is not callable, or the
                radius is negative.
        """
        where = f'The item {index} of the radii of the zone coupling {self.label!r}'
        if not isinstance(item, tuple) or len(item) not in RADIUS_SIZES:
            error_msg = f'{where} is {item!r}. Give a tuple (radius, function, reduce, priority).'
            raise ValidationError(error_msg)
        radius, function, reduce, _ = self._get_radius(cast(Radius, item))
        if reduce not in REDUCTIONS:
            error_msg = f'{where} has the reduction {reduce!r}. Use one of {", ".join(REDUCTIONS)}.'
            raise ValidationError(error_msg)
        if not callable(function):
            error_msg = f'{where} has a function that is not callable, {function!r}.'
            raise ValidationError(error_msg)
        if not isinstance(radius, str) and not radius >= 0:
            error_msg = f'{where} has the radius {radius!r}. Give a nonnegative number or the name of a parameter.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_radius(item: Radius) -> tuple[float | str, Callable[..., object], str, int]:
        """Return a radius tuple with the default reduction `'sum'` and priority `0` filled in."""
        given: tuple[object, ...] = tuple(item)
        values = given + RADIUS_DEFAULTS[len(given) - 2 :]
        return cast(float | str, item[0]), item[1], cast(str, values[2]), cast(int, values[3])

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule that updates every agent.

        Args:
            context:
                The namespace of the group of agents.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._update_member, phase=self.phase)]

    @staticmethod
    def _get_bound(agent: AgentViewProtocol, bound: float | str) -> float:
        """Return a bound given as a number or as the name of a parameter of the agent."""
        return float(cast(float, getattr(agent, bound))) if isinstance(bound, str) else float(bound)

    def _get_agent_reduction(
        self,
        agent: AgentViewProtocol,
        system: SystemViewProtocol,
    ) -> tuple[Array | None, int | None]:
        """Return the sum of the reduced terms of the top-priority radii holding an agent.

        The radii are those of the highest priority that hold another agent.
        """
        groups = set(system.get_groups(self.source if self.source is not None else 'target'))
        found: dict[float, list[AgentViewProtocol]] = {}
        levels: dict[int, list[Array]] = {}
        for item in self.radii:
            bound, function, reduce, rank = self._get_radius(item)
            radius = self._get_bound(agent, bound)
            if radius not in found:
                found[radius] = [other for other in agent.get_neighbors(radius=radius) if other.group in groups]
            others = found[radius]
            if not others:
                continue
            terms = np.array([np.asarray(function(agent, other, system), dtype=float) for other in others])
            levels.setdefault(rank, []).append(terms.mean(axis=0) if reduce == 'mean' else terms.sum(axis=0))
        if not levels:
            return None, None
        priority = max(levels)
        return np.sum(levels[priority], axis=0), priority

    @staticmethod
    def _turn(current: Array, value: Array, max_angle: float) -> Array:
        """Return a vector turned from the current direction toward its own by an angle.

        The turn is at most the angle and keeps the norm.
        """
        norm, size = float(np.linalg.norm(value)), float(np.linalg.norm(current))
        if norm == 0 or size == 0:
            return value
        direction, facing = value / norm, current / size
        angle = float(np.arccos(np.clip(facing @ direction, -1.0, 1.0)))
        if angle <= max_angle:
            return value
        if angle == np.pi:
            direction = np.eye(len(facing))[int(np.argmin(np.abs(facing)))]
        normal = direction - (facing @ direction) * facing
        normal = normal / np.linalg.norm(normal)
        return norm * (np.cos(max_angle) * facing + np.sin(max_angle) * normal)

    def _get_clamped(self, agent: AgentViewProtocol, current: Array, value: Array) -> Array:
        """Return a new vector with its turn and its norm clamped."""
        if self.max_angle is not None:
            value = self._turn(current, value, self._get_bound(agent, self.max_angle))
        norm = float(np.linalg.norm(value))
        if norm == 0:
            return value
        low = 0.0 if self.min_norm is None else self._get_bound(agent, self.min_norm)
        high = np.inf if self.max_norm is None else self._get_bound(agent, self.max_norm)
        return value * min(max(norm, low), high) / norm

    def _update_member(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Set the written states of one agent to the clamped combination of the reduction.

        The reduction is over its radii.
        """
        if not agent.alive:
            return
        names = [self.write] if isinstance(self.write, str) else list(self.write)
        current = np.array([float(cast(float, agent.get_value(name))) for name in names])
        reduction, priority = self._get_agent_reduction(agent, system)
        if self.combine is not None:
            combine = cast(AgentCombination, self.combine)
            value = np.asarray(combine(agent, system, reduction, priority), dtype=float)
        else:
            value = current if reduction is None else current + reduction
        for name, item in zip(names, self._get_clamped(agent, current, value), strict=True):
            agent.set_value(name, float(item))
