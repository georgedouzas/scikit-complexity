"""Check that observables stay constant during a run."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping

import numpy as np

from ...errors import ConservationError, ValidationError
from ..problems import BaseProblem, Frame
from ._base import BaseObserver


class InvariantObserver(BaseObserver):
    """An observer that checks that each named observable stays near its first value.

    At every frame each observable must stay within its tolerance of its value at the first frame, such as the energy of
    a star within `1e-6` of its starting energy, and the observer raises an error that names the observable and the
    frame otherwise. A run adds one when `simulate` is given `invariants`. It checks the energy of a pendulum, the total
    of a closed population, and the probability of a quantum state.

    Read more in the user guide, under Observe.

    Args:
        invariants:
            The tolerance of every invariant, by the path of its observable.

    Attributes:
        initial_:
            The value of every invariant at the first frame.

    See Also:
        ConservationObserver: Checks that conserved quantities hold.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.components.laws.utils import reduction
        >>> from skcomplex.core.engine.runtime import InvariantObserver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Observable
        >>> mixing = Interaction('mixing', roles={'target': 'tanks'},
        ...     laws=lambda s: [RateLaw(s.target.x, reduction(s.target.x, 'mean') - s.target.x)])
        >>> tanks = Element('tanks', values={'x': [1.0, 3.0]}, n_members=2)
        >>> total = Observable('total', group='tanks', variable='x', kind='sum')
        >>> system = System(elements=[tanks], interactions=[mixing], observables=[total])
        >>> observer = InvariantObserver({'total': 1e-6})
        >>> _ = system.prepare().simulate(1.0, observers=[observer])
        >>> observer.initial_['total']
        4.0
    """

    def __init__(self, invariants: Mapping[str, float]) -> None:
        self.invariants = invariants

    def _check(self) -> None:
        """Raise an error for an invariant without a path or with a negative tolerance."""
        super()._check()
        if not isinstance(self.invariants, Mapping):
            error_msg = (
                f'The invariants of InvariantObserver are {self.invariants!r}. Map the path of every observable to its '
                'tolerance.'
            )
            raise ValidationError(error_msg)
        for path, tolerance in self.invariants.items():
            if not isinstance(path, str) or isinstance(tolerance, bool) or not isinstance(tolerance, int | float):
                error_msg = (
                    f'The invariant {path!r} in `invariants` of InvariantObserver needs a string path and a numeric '
                    f'tolerance, not {tolerance!r}.'
                )
                raise ValidationError(error_msg)
            if not tolerance >= 0:
                error_msg = (
                    f'The tolerance {tolerance!r} of the invariant {path} in `invariants` of InvariantObserver must be '
                    'nonnegative.'
                )
                raise ValidationError(error_msg)

    def _prepare(self, context: BaseProblem | None) -> None:
        """Forget the values of the invariants of an earlier run."""
        del context
        self.initial_: dict[str, float] = {}

    def _apply(self, frame: Frame | None = None) -> None:
        """Check the invariants of a frame against the first frame.

        Args:
            frame:
                The recorded frame, or `None` at the last run, which checks nothing.

        Raises:
            ValidationError:
                An invariant names no observable of the run.

            ConservationError:
                An invariant changed by more than its tolerance.
        """
        if frame is None:
            return
        for path, tolerance in self.invariants.items():
            if path not in frame.observables:
                error_msg = (
                    f'The invariant {path} names no observable of the run. Pass an observable labelled {path!r} '
                    'in `observables`.'
                )
                raise ValidationError(error_msg)
            value = float(np.sum(np.asarray(frame.observables[path], dtype=float)))
            initial = self.initial_.setdefault(path, value)
            if abs(value - initial) > tolerance:
                error_msg = (
                    f'The invariant {path} changed from {initial:.6g} to {value:.6g} at frame {frame.step}, time '
                    f'{frame.time:.6g}, beyond its tolerance {tolerance:g}.'
                )
                raise ConservationError(error_msg)
