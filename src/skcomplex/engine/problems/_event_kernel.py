"""Define the kernel of an event and the record of an event of a run."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import dataclass

from ...types import Array
from ._base import BaseKernel, BaseRecord
from ._run_state import RunState


class EventKernel(BaseKernel):
    """A kernel of an event: a condition whose crossing of zero changes the state.

    A guard function of the time and the state crosses zero when the event happens, such as the height of a ball that
    reaches the floor, and a reset function returns the state after it, such as the ball with its speed reversed. An
    event may also end the run, or happen for each member of a group on its own. It bounces a ball, fires a neuron, and
    triggers a margin call.

    Read more in the user guide, under Extend the library.

    Args:
        label:
            The name of the event.

        guard:
            The function `g(t, x, p)` whose crossing of zero triggers the event, or for an event of the members of a
            group, whose value for every member triggers the event of that member.

        reset:
            The function `r(t, x, p)` that returns the state vector after the event, or for an event of the members of a
            group, `r(t, x, p, member)` that returns it after the event of one member, or `None` to keep it.

        direction:
            `1`, `-1`, or `0` for crossings upwards, downwards, or both.

        terminal:
            Whether the event ends the run.

        hidden:
            Whether the event only marks a switch of a law at a condition on states, so integrators restart at the
            crossing, without a reset and without a record in the trajectory.

        members:
            The number of members of the group whose members each have the event, or 0 for one event.

    Attributes:
        values_:
            The state vector after the event at the state of the last run.

    See Also:
        RenewalKernel: Events that happen at random waiting times.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> gravity = Interaction('gravity', roles={'target': 'ball'}, laws=lambda s: [DynamicLaw(
        ...     target=s.target.h.diff(s.t, 2), rate=-9.81)])
        >>> def bounce(s):
        ...     v = s.target.h.diff(s.t)
        ...     return [DynamicLaw(events={'event': {'when': s.target.h, 'reset': {v: -0.8 * v}, 'direction': -1}})]
        >>> impact = Interaction('impact', roles={'target': 'ball'}, laws=bounce)
        >>> system = System(elements=[Element('ball', values={'h': 1.0, "h'": 0.0})], interactions=[gravity, impact])
        >>> kernel = system.prepare().simulate(horizon=0).problem.events[0]
        >>> kernel.label, kernel.direction
        ('impact', -1)
    """

    values_: Array

    def __init__(
        self,
        label: str,
        guard: Callable[[float, Array, Array], float | Array],
        reset: Callable[..., Array] | None,
        direction: int,
        terminal: bool,
        *,
        hidden: bool = False,
        members: int = 0,
    ) -> None:
        self.label = label
        self.guard = guard
        self.reset = reset
        self.direction = direction
        self.terminal = terminal
        self.hidden = hidden
        self.members = members

    def _apply(self, inputs: RunState | None) -> None:
        """Set the state vector after the event at the state, a copy of it without a reset."""
        state = self._get_state_of(inputs)
        self.values_ = state.x.copy() if self.reset is None else self.reset(state.t, state.x, state.p)


@dataclass(frozen=True)
class EventRecord(BaseRecord):
    """A record of an event of a run, with the state before and after its reset.

    A run keeps one in `TrajectoryResult.events` each time the guard of an event crosses zero, such as a ball that
    reaches the floor, a neuron that fires, or a price that crosses a threshold.

    Read more in the user guide, under Analyse.

    Args:
        label:
            The name of the event.

        time:
            The time of the crossing.

        before:
            The state vector at the crossing, before the reset.

        after:
            The state vector after the reset.

        member:
            The member of the group whose event it is, or `None` for an event of single elements.

    See Also:
        EventKernel: Fires the event a record keeps.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.engine.problems import EventRecord
        >>> EventRecord('bounce', 1.5, np.zeros(2), np.ones(2)).label
        'bounce'
    """

    label: str
    time: float
    before: Array
    after: Array
    member: int | None = None
