"""Neural network systems: the echo state network.

It is a reservoir of leaky tanh units driven by an input.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import scipy.sparse
from reservoirpy import mat_gen
from sage.all__sagemath_symbolics import Expression, oo, sin, tanh
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state


class ReservoirUnitElement(Element):
    """Leaky tanh unit of an echo state network.

    It holds its activity and the weight, leak, and sine of its input.

    The map of `EchoStateNetworkSystem` sets `r(t + 1) = (1 - a) r + a tanh(sum_j W_ij r_j + w u(t))` with the input
    `u(t) = A sin(f t)`.

    Args:
        label:
            The label of the unit or the group.

        r:
            The initial activity.

        w_in:
            The weight `w` of the input.

        leak:
            The leak rate `a`, 1 for units without memory of their own.

        amplitude:
            The amplitude `A` of the input.

        frequency:
            The angular frequency `f` of the input, per step.

        n_members:
            The number of units, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import ReservoirUnitElement
        >>> ReservoirUnitElement('unit').leak
        0.3
    """

    def __init__(
        self,
        label: str,
        *,
        r: object = 0.0,
        w_in: object = 1.0,
        leak: Annotated[float, RealSet.open(0, oo)] = 0.3,
        amplitude: float = 1.0,
        frequency: float = 0.2,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.r = r
        self.w_in = w_in
        self.leak = leak
        self.amplitude = amplitude
        self.frequency = frequency


class EchoStateNetworkSystem(BaseSystem):
    """An echo state network, a reservoir of leaky tanh units driven by a sine.

    The recurrent weights are sparse and Gaussian, scaled to a spectral radius below 1, so the reservoir has the echo
    state property: its activities forget their initial values and become a function of the input history alone. A
    readout trained on these activities, as `skcomplex.core.analysis.reservoir` does, turns the reservoir into a
    forecaster. The system has the group `units` of activities `r`, one per unit.

    Args:
        n_units:
            The number of units.

        spectral_radius:
            The largest modulus of the eigenvalues of the recurrent weights.

        leak:
            The leak rate of every unit, 1 for units without memory of their own.

        connectivity:
            The share of the recurrent weights that are not zero.

        input_scaling:
            The scale of the input weights, drawn uniformly from `[-input_scaling, input_scaling]`.

        amplitude:
            The amplitude of the sine input.

        frequency:
            The angular frequency of the sine input, per step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Jaeger 2001
        - Cestnik and Martens 2025

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import EchoStateNetworkSystem
        >>> EchoStateNetworkSystem(n_units=50, random_state=0).prepare().system_.elements[0].n_members
        50
    """

    _topics = ('neural network', 'reservoir computing', 'echo state', 'discrete map')

    def __init__(
        self,
        *,
        n_units: int = 200,
        spectral_radius: float = 0.9,
        leak: float = 0.3,
        connectivity: float = 0.1,
        input_scaling: float = 1.0,
        amplitude: float = 1.0,
        frequency: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 200,
        dt: float | None = 1,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.n_units = n_units
        self.spectral_radius = spectral_radius
        self.leak = leak
        self.connectivity = connectivity
        self.input_scaling = input_scaling
        self.amplitude = amplitude
        self.frequency = frequency

    @staticmethod
    def _get_recurrent_weights(
        n_units: int,
        connectivity: float,
        spectral_radius: float,
        rng: np.random.Generator,
    ) -> scipy.sparse.csr_array:
        """Return sparse Gaussian recurrent weights scaled to a spectral radius."""
        weights = mat_gen.normal(n_units, n_units, connectivity=connectivity, sr=spectral_radius, seed=rng)
        return scipy.sparse.csr_array(weights)

    @staticmethod
    def _get_leaky_tanh(s: SimpleNamespace, *, weights: scipy.sparse.csr_array) -> Expression:
        """Return the next activity of a unit.

        It is `(1 - a) r + a tanh(sum_j W_ij r_j + w A sin(f t))`.
        """
        unit = s.target
        drive = reduction(unit.r, weights=weights) + unit.w_in * unit.amplitude * sin(unit.frequency * s.t)
        return (1 - unit.leak) * unit.r + unit.leak * tanh(drive)

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components of the system built from its model parameters."""
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        weights = self._get_recurrent_weights(self.n_units, self.connectivity, self.spectral_radius, rng)
        units = ReservoirUnitElement(
            'units',
            r=rng.uniform(-1.0, 1.0, self.n_units),
            w_in=rng.uniform(-self.input_scaling, self.input_scaling, self.n_units),
            leak=self.leak,
            amplitude=self.amplitude,
            frequency=self.frequency,
            n_members=self.n_units,
        )
        reservoir = Interaction(
            'reservoir',
            roles={'target': 'units'},
            laws=lambda s: [UpdateLaw(s.target.r, self._get_leaky_tanh(s, weights=weights))],
        )
        self.system_ = System(self.label, elements=[units], interactions=[reservoir])
