"""Memristive mixed-mode oscillator.

It is a slow-fast circuit with a cubic flux-controlled memristor.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

MEMRISTIVE_MIXED_MODE_OSCILLATOR_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


class MemristiveCircuitElement(Element):
    """Slow-fast circuit with a cubic flux-controlled memristor.

    Its oscillations mix small and large amplitudes. The memristor has the charge `q = a w + b w^3` of its flux `w`, so
    its memductance is `a + 3 b w^2`, and the circuit follows `epsilon x' = -y - (a + 3 b w^2) x`,
    `y' = alpha (x - R y - z + e)`, `z' = -β y`, and `w' = x`.

    Args:
        label:
            The label of the circuit.

        x:
            The initial voltage of the memristor.

        y:
            The initial current of the inductor.

        z:
            The initial voltage of the second capacitor.

        w:
            The initial flux of the memristor.

    Examples:
        >>> from skcomplex.systems.engineering.circuits import MemristiveCircuitElement
        >>> MemristiveCircuitElement('circuit', w=0.1).w
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        w: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z
        self.w = w


class MemristiveDynamicsInteraction(Interaction):
    """Dynamics of a memristive circuit, with its constants.

    It sets `epsilon x' = -y - (a + 3 b w^2) x`, `y' = alpha (x - R y - z + e)`, `z' = -beta y`, and `w' = x`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the circuit.

        epsilon:
            The first capacitance, which sets the fast time scale.

        R:
            The resistance.

        alpha:
            The inverse inductance.

        beta:
            The gain of the controlled source over the second capacitance.

        e:
            The voltage of the source.

        a:
            The linear coefficient of the memristor characteristic.

        b:
            The cubic coefficient of the memristor characteristic.

    Examples:
        >>> from skcomplex.systems.engineering.circuits import MemristiveDynamicsInteraction
        >>> MemristiveDynamicsInteraction('dynamics', target='circuit').a
        -0.34
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.01,
        R: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 1.55,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.15,
        e: float = -0.04,
        a: float = -0.34,
        b: float = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.R = R
        self.alpha = alpha
        self.beta = beta
        self.e = e
        self.a = a
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the voltages, the current, and the flux of the circuit.

        Args:
            context:
                The namespace of the circuit.
        """
        super()._prepare(context)
        c, t = context.target, context.t
        self.laws_: list[BaseLaw] = [
            RateLaw(c.x.diff(t), -(c.y + (context.a + 3 * context.b * c.w**2) * c.x) / context.epsilon),
            RateLaw(c.y.diff(t), context.alpha * (c.x - context.R * c.y - c.z + context.e)),
            RateLaw(c.z.diff(t), -context.beta * c.y),
            RateLaw(c.w.diff(t), c.x),
        ]


class MemristiveMixedModeOscillatorSystem(BaseSystem):
    """A slow-fast circuit with a cubic flux-controlled memristor.

    Its oscillations mix two amplitudes. The memristor has the charge `q = a w + b w^3` of its flux `w`, and with the
    voltage `x` of the memristor, the current `y` of the inductor, and the voltage `z` of the second capacitor, the
    circuit follows `epsilon x' = -y - (a + 3 b w^2) x`, `y' = alpha (x - R y - z + e)`, `z' = -β y`, and `w' = x`.
    Trzaska prints the memductance as `a + 3 b w`, but only the derivative `a + 3 b w^2` of the characteristic gives the
    response he reports: for the defaults, from rest, the voltage settles on the mixed-mode oscillation `2^11`, two
    large spikes and eleven small oscillations in a period of about 7.9, against the 7.816 he reports. The spikes last
    about a hundredth of the period, so the tuned solver runs at the relative tolerance `1e-8`, below which looser runs
    drift to an irregular pattern of shorter periods.

    The system has the states `circuit.x`, `circuit.y`, `circuit.z`, and `circuit.w`.

    `simulate()` runs to time 150 in frames 0.02 apart by default.

    Args:
        x:
            The initial voltage of the memristor.

        y:
            The initial current of the inductor.

        z:
            The initial voltage of the second capacitor.

        w:
            The initial flux of the memristor.

        epsilon:
            The first capacitance, which sets the fast time scale.

        R:
            The resistance.

        alpha:
            The inverse inductance.

        beta:
            The gain of the controlled source over the second capacitance.

        e:
            The voltage of the source.

        a:
            The linear coefficient of the memristor characteristic.

        b:
            The cubic coefficient of the memristor characteristic.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import MemristiveMixedModeOscillatorSystem
        >>> MemristiveMixedModeOscillatorSystem(a=-0.5).prepare().system_.get_params()['dynamics__a']
        -0.5
    """

    _horizon = np.arange(7501) * 0.02

    _topics = ('circuit', 'memristor', 'mixed-mode oscillations', 'slow-fast', 'ode')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        w: float = 0.0,
        epsilon: float = 0.01,
        R: float = 2.0,
        alpha: float = 1.55,
        beta: float = 0.15,
        e: float = -0.04,
        a: float = -0.34,
        b: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = MEMRISTIVE_MIXED_MODE_OSCILLATOR_SOLVER,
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
        self.x = x
        self.y = y
        self.z = z
        self.w = w
        self.epsilon = epsilon
        self.R = R
        self.alpha = alpha
        self.beta = beta
        self.e = e
        self.a = a
        self.b = b

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        circuit = MemristiveCircuitElement('circuit', x=self.x, y=self.y, z=self.z, w=self.w)
        dynamics = MemristiveDynamicsInteraction(
            'dynamics',
            target='circuit',
            epsilon=self.epsilon,
            R=self.R,
            alpha=self.alpha,
            beta=self.beta,
            e=self.e,
            a=self.a,
            b=self.b,
        )
        return System(self.label, elements=[circuit], interactions=[dynamics])
