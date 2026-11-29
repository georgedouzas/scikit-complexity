"""Define the record of a named phase of a step, built from the phases of a solver."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...enums import ScheduleKind
from ...errors import ValidationError

DEFAULT_PHASE = 'default'
PHASE_SETTINGS = ('activation', 'repeat', 'groups', 'visits', 'period', 'offset')
ACTIVATIONS = (
    ScheduleKind.RANDOM_SEQUENTIAL,
    ScheduleKind.SEQUENTIAL,
    ScheduleKind.SYNCHRONOUS,
    ScheduleKind.BY_TYPE,
    ScheduleKind.VISITS,
)


@dataclass(frozen=True)
class _Phase:
    """A named phase of a step, in which agents or update laws run some of their rules.

    The agents run their rules in the order of `activation`, one of `ACTIVATIONS`. The phase repeats `repeat` times per
    step and runs in the steps `k` for which `k - offset` is a multiple of `period`. `groups` are the paths of the agent
    groups of `'by-type'` or `'visits'`, or `None` for every group, and `visits` is the number of visits of `'visits'`
    per agent.
    """

    name: str
    activation: str = 'random-sequential'
    repeat: int = 1
    groups: Sequence[str] | None = None
    visits: float = 1.0
    period: int = 1
    offset: int = 0

    @staticmethod
    def _get_phases_of(owner: str, phases: Mapping[str, Mapping[str, object]] | None) -> list['_Phase']:
        """Return the phases of a solver in order, from their settings by name.

        Args:
            owner:
                The name of the solver in messages.

            phases:
                The settings of every phase by name, such as `{'trade': {'repeat': 3}}`, or `None` for none.

        Returns:
            phases:
                The phases in the order of the dict.

        Raises:
            ValidationError:
                The phases are no dict, a name is no string, the settings of a phase are no dict or have an unknown
                key, or a phase has an unknown activation, runs no round, a negative number of visits, or a period
                below one.
        """
        if phases is None:
            return []
        if not isinstance(phases, Mapping):
            error_msg = (
                f"{owner} has `phases` {phases!r}. Give a dict of the settings of every phase by name, such as "
                "{'trade': {'repeat': 3}}."
            )
            raise ValidationError(error_msg)
        built: list[_Phase] = []
        for name, settings in phases.items():
            if not isinstance(name, str) or not isinstance(settings, Mapping):
                error_msg = f'{owner} has the phase {name!r} in `phases` with the settings {settings!r}. Give a dict.'
                raise ValidationError(error_msg)
            unknown = [key for key in settings if key not in PHASE_SETTINGS]
            if unknown:
                error_msg = (
                    f'{owner} has the unknown key {unknown[0]!r} in the phase {name!r} of `phases`. A phase takes '
                    f'{", ".join(PHASE_SETTINGS)}.'
                )
                raise ValidationError(error_msg)
            given: dict[str, Any] = dict(settings)
            phase = _Phase(name, **given)
            if phase.activation not in ACTIVATIONS:
                accepted = tuple(map(str, ACTIVATIONS))
                error_msg = (
                    f'{owner} has the unknown activation {phase.activation!r} in the phase {name!r} of `phases`. '
                    f'Use one of {accepted}.'
                )
                raise ValidationError(error_msg)
            if phase.visits < 0:
                error_msg = (
                    f'{owner} has the phase {name!r} in `phases`, which visits {phase.visits} times per agent. Give a '
                    'number at least 0.'
                )
                raise ValidationError(error_msg)
            if phase.period < 1:
                error_msg = (
                    f'{owner} has the phase {name!r} in `phases`, which runs every {phase.period} steps. Give a '
                    'period of at least one step.'
                )
                raise ValidationError(error_msg)
            if phase.repeat < 1:
                error_msg = (
                    f'{owner} has the phase {name!r} in `phases`, which repeats {phase.repeat} times. Use at least one '
                    'round.'
                )
                raise ValidationError(error_msg)
            built.append(phase)
        return built
