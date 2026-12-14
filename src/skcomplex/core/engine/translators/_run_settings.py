"""Define the run settings that the control section of a model file gives."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass


@dataclass(frozen=True)
class _RunSettings:
    """Run settings of a model file: its start, length, and steps.

    Args:
        start:
            The time of the file at the start of a run.

        until:
            The length of a run, the end time of the file minus `start`.

        dt:
            The time step.

        save_every:
            The time between saved values.
    """

    start: float
    until: float
    dt: float
    save_every: float
