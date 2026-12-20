"""Cascade compiled for a lattice, with its drive and the laws that relax it."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ...errors import SolverError
from ...types import Array
from ._base import BaseKernel, BaseRecord
from ._drive_kernel import DriveKernel
from ._rule_kernel import RuleKernel, _LatticeState
from ._run_state import RunState


@dataclass(frozen=True)
class CascadeRecord(BaseRecord):
    """A record of a cascade of a lattice within one step, with its size.

    A run keeps one in `TrajectoryResult.events` for every cascade, with its size, its duration, its area, and the
    activity of every iteration, such as the avalanches of a sandpile, the bursts of neurons, and the failures of a
    power grid.

    Read more in the user guide, under Analyse.

    Args:
        label:
            The label of the cascade.

        time:
            The time of the step.

        size:
            The number of site updates, or the total activity of an event of activity.

        duration:
            The number of iterations of the cascade.

        area:
            The number of distinct sites that changed.

        profile:
            The number of active sites of every iteration, or the activity of every step of an event of activity, in
            order, which sums to the size.

    See Also:
        BaseRecord: The base of the records of a run.

    Examples:
        >>> from skcomplex.core.engine.problems import CascadeRecord
        >>> CascadeRecord('avalanche', 1.0, 5.0, 2, 4, (3.0, 2.0)).area
        4
    """

    label: str
    time: float
    size: float
    duration: int
    area: int
    profile: tuple[float, ...]


class CascadeKernel(BaseKernel):
    """A kernel of a cascade on a lattice: a drive, then relaxing until stable.

    At every step it applies the drive laws once, such as dropping one grain of sand on a random site, then applies the
    relax laws again and again until the stability condition holds everywhere, such as no site holding four grains or
    more. It records the size, the length, and the profile of the cascade, the active sites of every iteration, as an
    event. It runs the avalanches of a sandpile, the fires of
    a forest, and the failures of a power grid.

    Read more in the user guide, under Extend the library.

    Args:
        label:
            The label of its events.

        drive:
            The laws applied once per step.

        relax:
            The laws applied until the lattice is stable.

        targets:
            The states the stability condition reads.

        stable:
            The stability condition on the targets' arrays in lattice shape.

        max_iter:
            The largest number of iterations in one step.

        activity:
            The function that marks the active sites of an iteration, or `None` to count the sites that change.

    Attributes:
        values_:
            The record of the cascade of the last run, or `None` when the lattice did not change.

    See Also:
        DriveKernel: Runs one drive of a lattice state.
        RuleKernel: Runs a local rule of a lattice.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.components.laws.utils import relax
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> def drop(h, *, random, **kwargs):
        ...     return h + (np.arange(h.size) == random.integers(h.size))
        >>> def laws(s):
        ...     grain = UpdateLaw(s.target.h, drop, arrays=True, stochastic=True)
        ...     topple = UpdateLaw(s.target.h, lambda h, **kwargs: np.where(h >= 2, h - 2, h), arrays=True)
        ...     cascade = relax(s.target.h, topple, lambda h: bool((h < 2).all()), drive=grain)
        ...     return [UpdateLaw(s.target.h, cascade, label='avalanche')]
        >>> pile = Element('pile', values={'h': [0.0, 1.0, 0.0]}, space=LatticeSpace(3))
        >>> avalanche = Interaction('avalanche', roles={'target': 'pile'}, laws=laws)
        >>> system = System(elements=[pile], interactions=[avalanche])
        >>> kernel = system.prepare().simulate(horizon=0).problem.lattice[0]
        >>> type(kernel).__name__, kernel.label
        ('CascadeKernel', 'avalanche')
    """

    values_: CascadeRecord | None

    def __init__(
        self,
        label: str,
        drive: tuple[RuleKernel | DriveKernel, ...],
        relax: tuple[RuleKernel | DriveKernel, ...],
        targets: tuple[_LatticeState, ...],
        stable: Callable[..., bool],
        *,
        max_iter: int,
        activity: Callable[..., object] | None = None,
    ) -> None:
        self.label = label
        self.drive = drive
        self.relax = relax
        self.targets = targets
        self.stable = stable
        self.max_iter = max_iter
        self.activity = activity

    def _get_arrays(self, x: Array) -> list[Array]:
        """Return the targets' arrays in lattice shape."""
        return [np.reshape(x[state.sites], state.shape) for state in self.targets]

    def _is_stable(self, x: Array) -> bool:
        """Check the stability condition on the current state."""
        return bool(self.stable(*self._get_arrays(x)))

    def _apply(self, inputs: RunState | None) -> None:
        """Apply the drive, then relax until stable, and set the record of a cascade.

        A record is set only for a cascade that changed the lattice. The state vector of the state is updated in place,
        and the record holds the time of the state.

        Args:
            inputs:
                The state.
        """
        self.values_ = self._relax(self._get_state_of(inputs))

    def _relax(self, state: RunState) -> CascadeRecord | None:
        """Apply the drive, then relax until stable, and return the record of a cascade."""
        x, time = state.x, state.t
        for law in self.drive:
            law.apply(state)
        profile: list[int] = []
        changed: npt.NDArray[np.bool_] | None = None
        sites = np.concatenate([np.arange(state.start, state.start + state.size) for state in self.targets])
        while not self._is_stable(x):
            if len(profile) >= self.max_iter:
                error_msg = (
                    f'The cascade {self.label} is not stable after {self.max_iter} iterations. Check its '
                    'stability condition or raise max_iter.'
                )
                raise SolverError(error_msg)
            before = x[sites].copy()
            active = (
                np.ravel(np.asarray(self.activity(*self._get_arrays(x)), dtype=bool))
                if self.activity is not None
                else None
            )
            for law in self.relax:
                if active is not None and isinstance(law, RuleKernel) and law.schedule == 'synchronous':
                    law._run_near(state, active)
                else:
                    law.apply(state)
            updated = (x[sites] != before).reshape(len(self.targets), -1).any(axis=0) if active is None else active
            profile.append(int(updated.sum()))
            changed = updated if changed is None else changed | updated
        if not profile:
            return None
        area = int(changed.sum()) if changed is not None else 0
        return CascadeRecord(self.label, time, sum(profile), len(profile), area, tuple(profile))
