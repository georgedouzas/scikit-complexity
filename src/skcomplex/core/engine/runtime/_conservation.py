"""Monitor the totals of conserved quantities during a run."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np

from ...errors import ConservationError, SimulationError, ValidationError
from ..problems import BaseProblem, Frame
from ..problems._transfer_network import TransferNetwork
from ._base import BaseObserver


class ConservationObserver(BaseObserver):
    """An observer that checks at every frame that each conserved quantity holds.

    The total of a quantity is the sum of the values that hold it, such as the water in the tanks of a plant, and it may
    change only by its flows to and from the outside. The observer compares the change of each total since the first
    frame with the net inflow from the outside, and raises an error when they differ by more than the tolerance, such as
    after a law clips a value. It checks the money of an economy, the people of an epidemic, and the water of a bathtub.

    Read more in the user guide, under Observe.

    Args:
        rtol:
            The relative tolerance, a fraction of the largest absolute total seen.

        atol:
            The absolute tolerance.

    Attributes:
        problem_:
            The compiled problem of the run.

        transfer_network_:
            The quantities of the problem, with the values that hold them and their flows to and from the outside.

        totals_:
            The total of every quantity at the latest frame.

        initial_:
            The total of every quantity minus its inflow from the outside at the first frame, or `None`.

        scale_:
            The largest absolute total of every quantity seen so far.

    See Also:
        Quantity: Marks a value that holds a conserved quantity.
        InvariantObserver: Checks that observables stay near their first value.

    Examples:
        >>> from typing import Annotated
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.engine.runtime import ConservationObserver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Quantity
        >>> class Tub(Element):
        ...     def __init__(self, label, *, water: Annotated[float, Quantity('water')] = 50.0):
        ...         super().__init__(label)
        ...         self.water = water
        >>> flows = Interaction('flows', roles={'target': 'tub'}, laws=lambda s: [
        ...     RateLaw({s.target.water: 1}, 2.5, label='faucet'), RateLaw({s.target.water: -1}, 5.0, label='drain')])
        >>> observer = ConservationObserver()
        >>> system = System(elements=[Tub('tub')], interactions=[flows]).prepare()
        >>> _ = system.simulate(list(range(11)), observers=[observer])
        >>> round(observer.totals_['water'], 6)
        25.0
    """

    def __init__(self, *, rtol: float = 1e-6, atol: float = 1e-9) -> None:
        self.rtol = rtol
        self.atol = atol

    def _check(self) -> None:
        """Raise an error unless both tolerances are nonnegative numbers."""
        super()._check()
        for name, value in (('rtol', self.rtol), ('atol', self.atol)):
            if isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0:
                error_msg = f'The {name} of ConservationObserver is {value!r}. Give a nonnegative number.'
                raise ValidationError(error_msg)

    def _prepare(self, context: BaseProblem | None) -> None:
        """Keep the quantities of the problem."""
        if context is None:
            error_msg = 'The conservation monitor prepares on a compiled problem. Pass the problem to `prepare`.'
            raise SimulationError(error_msg)
        problem = context
        transfer_network = problem.transfer_network
        if transfer_network is None:
            error_msg = 'The conservation monitor needs a problem compiled as one partition with its transfer network.'
            raise SimulationError(error_msg)
        self.problem_ = problem
        self.transfer_network_: TransferNetwork = transfer_network
        self.totals_: dict[str, float] = {}
        self.initial_: dict[str, float] | None = None
        self.scale_: dict[str, float] = {}

    def _apply(self, frame: Frame | None = None) -> None:
        """Check the totals of a frame against the first frame.

        Args:
            frame:
                The recorded frame, or `None` at the last run, which checks nothing.

        Raises:
            ConservationError:
                A total changed by more than its inflow from the environment.
        """
        if frame is None:
            return
        layout = self.problem_.states
        balances = {}
        for quantity, names in self.transfer_network_.quantities.items():
            total = sum(float(np.sum(layout.read(frame.state, name))) for name in names)
            self.totals_[quantity] = total
            boundary = self.transfer_network_.boundary.get(quantity)
            inflow = float(np.sum(layout.read(frame.state, boundary))) if boundary is not None else 0.0
            balances[quantity] = total - inflow
        if self.initial_ is None:
            self.initial_ = balances
        for quantity, balance in balances.items():
            scale = max(self.scale_.get(quantity, 0.0), abs(self.totals_[quantity]))
            self.scale_[quantity] = scale
            drift = balance - self.initial_[quantity]
            if abs(drift) > self.atol + self.rtol * scale:
                error_msg = (
                    f'The total of {quantity!r} drifted by {drift:.6g} at time {frame.time:g} beyond its flows with '
                    'the environment. Change the states that hold it only with flows.'
                )
                raise ConservationError(error_msg)
