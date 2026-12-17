"""Neural network systems: the echo state network.

It is a reservoir of leaky tanh units driven by an input.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import sin, tanh
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ..._extras import import_extra


class ReservoirUnitElement(Element):
    """Leaky tanh unit of an echo state network.

    It holds its activity.

    The `ReservoirInteraction` of `EchoStateNetworkSystem` sets `r(t + 1) = (1 - a) r + a tanh(sum_j W_ij r_j + w u(t))`
    with the input `u(t) = A sin(f t)`, and holds the leak `a`, the amplitude `A`, the frequency `f`, and the input
    weight `w` of every unit.

    Args:
        label:
            The label of the unit or the group.

        r:
            The initial activity.

        n_members:
            The number of units, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import ReservoirUnitElement
        >>> ReservoirUnitElement('unit', r=0.5).r
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        r: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.r = r


class ReservoirInteraction(Interaction):
    """Leaky tanh map of the units of an echo state network, driven by a sine input.

    Every unit takes `r(t + 1) = (1 - a) r + a tanh(sum_j W_ij r_j + w u(t))` with the input `u(t) = A sin(f t)`. The
    recurrent weights `W` are a fixed matrix of the reservoir, and the input weight `w` is a parameter of every unit.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of units.

        weights:
            The recurrent weights `W`, one row per unit, a NumPy array or a SciPy sparse matrix, or `None` for none.

        leak:
            The leak rate `a`.

        amplitude:
            The amplitude `A` of the input.

        frequency:
            The angular frequency `f` of the input.

        w_in:
            The input weight `w` of every unit.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import ReservoirInteraction
        >>> ReservoirInteraction('reservoir', target='units', w_in=[0.5, -0.5]).w_in
        [0.5, -0.5]
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        weights: scipy.sparse.csr_array | npt.ArrayLike | None = None,
        leak: Annotated[float, RealSet.closed(0, 1)] = 0.3,
        amplitude: float = 1.0,
        frequency: float = 0.2,
        w_in: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.weights = weights
        self.leak = leak
        self.amplitude = amplitude
        self.frequency = frequency
        self.w_in = w_in

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the leaky tanh map of every unit as its law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        unit, s = context.target, context
        recurrent = 0 if self.weights is None else reduction(unit.r, weights=self.weights)
        drive = recurrent + s.w_in * s.amplitude * sin(s.frequency * s.t)
        self.laws_: list[BaseLaw] = [UpdateLaw(unit.r, (1 - s.leak) * unit.r + s.leak * tanh(drive))]


class EchoStateNetworkSystem(BaseSystem):
    """An echo state network, a reservoir of leaky tanh units driven by a sine.

    The recurrent weights are sparse and Gaussian, drawn with ReservoirPy of the extra `learning` and scaled to a
    spectral radius below 1, so the reservoir has the echo state property: its activities forget their initial values
    and become a function of the input history alone. A readout trained on these activities, as
    `skcomplex.core.analysis.reservoir` does, turns the reservoir into a forecaster. The system has the group `units` of
    activities `r`, one per unit.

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

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Jaeger 2001
        - Cestnik and Martens 2025

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import EchoStateNetworkSystem
        >>> EchoStateNetworkSystem(n_units=50, random_state=0).prepare().system_.elements[0].n_members
        50
    """

    _topics = ('neural network', 'reservoir computing', 'echo state', 'discrete map')
    _extras = ('learning',)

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
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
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
        mat_gen = import_extra('reservoirpy.mat_gen', 'EchoStateNetworkSystem', 'learning')
        weights = mat_gen.normal(n_units, n_units, connectivity=connectivity, sr=spectral_radius, seed=rng)
        return scipy.sparse.csr_array(weights)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        weights = self._get_recurrent_weights(self.n_units, self.connectivity, self.spectral_radius, rng)
        units = ReservoirUnitElement('units', r=rng.uniform(-1.0, 1.0, self.n_units), n_members=self.n_units)
        reservoir = ReservoirInteraction(
            'reservoir',
            target='units',
            weights=weights,
            leak=self.leak,
            amplitude=self.amplitude,
            frequency=self.frequency,
            w_in=rng.uniform(-self.input_scaling, self.input_scaling, self.n_units),
        )
        return System(self.label, elements=[units], interactions=[reservoir])
