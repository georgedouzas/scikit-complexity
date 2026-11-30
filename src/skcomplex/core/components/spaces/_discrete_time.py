"""Define discrete time, in which states change once per step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ..._tags import SystemTags, Tags
from ...enums import ScheduleKind
from ...errors import ValidationError
from ._base import _BaseTime

SCHEDULES = (ScheduleKind.SYNCHRONOUS, ScheduleKind.RANDOM_SEQUENTIAL)


class _DiscreteTime(_BaseTime):
    """A time that advances in steps, in which updates and rules change the states.

    The laws it accepts are updates, agent rules, local rules, rewrites, and Monte Carlo samples. A `schedule` orders
    the updates of one step.

    Unlike `_ContinuousTime`, which flows, it advances by whole steps. Choose it when the model is a map, a cellular
    automaton, or an agent-based model.

    It appears in many fields. A population grows by generations, a cellular automaton steps its cells, agents trade in
    rounds, and an account compounds interest monthly.

    Args:
        schedule:
            `'synchronous'`, every update reads the states of the start of the step, `'random-sequential'`, members
            update one after another in a new random order.

        label:
            The label of the time in its system.
    """

    def _get_tags(self) -> Tags:
        """Return the tags of discrete time, which holds no laws."""
        return Tags('time', system_tags=SystemTags(time=frozenset({'discrete'})))

    def __init__(self, schedule: str = 'synchronous', *, label: str = 'time') -> None:
        super().__init__(label)
        self.schedule = schedule

    def _check(self) -> None:
        """Raise an error for an unknown schedule.

        Raises:
            ValidationError:
                The schedule is unknown.
        """
        super()._check()
        if self.schedule not in SCHEDULES:
            error_msg = f'The schedule of {self._get_owner()} is {self.schedule!r}. Use one of {", ".join(SCHEDULES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: None = None) -> None:
        """Set the schedule.

        Args:
            context:
                Nothing, since a time is prepared alone.
        """
        super()._prepare(context)
        self.schedule_ = self.schedule
