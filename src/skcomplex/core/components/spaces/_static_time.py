"""Define static time, in which a run solves constraints and objectives once."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ..._tags import SystemTags, Tags
from ._base import _BaseTime


class _StaticTime(_BaseTime):
    """A time with no change, in which a run solves constraints and objectives once.

    The system holds only algebraic equations, constraints, and objectives, and a run solves them once, with no frames.

    Unlike `_ContinuousTime` and `_DiscreteTime`, it has no dynamics. Choose it when the answer is a balance or an
    optimum, not a path.

    It appears in many fields. Flux balance analysis finds the steady fluxes of a metabolic network, an economy finds
    the least cost dispatch of power plants, and a circuit finds its operating point.

    Args:
        label:
            The label of the time in its system.
    """

    def _get_tags(self) -> Tags:
        """Return the tags of static time, which holds no laws."""
        return Tags('time', system_tags=SystemTags(time=frozenset({'static'})))

    def __init__(self, *, label: str = 'time') -> None:
        super().__init__(label)

    def _prepare(self, context: None = None) -> None:
        """Set no schedule."""
        super()._prepare(context)
        self.schedule_ = None
