"""Electric circuits."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo, pi, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, ConstraintLaw, RateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations
from ..common.signals import PulseInteraction

MIXED_MODE_CHUA_SOLVER = ScipyODESolver(method='Radau')
CHUA_NONLINEARITIES = ('piecewise-linear', 'sine')


class KirchhoffVoltageInteraction(Interaction):
    """Kirchhoff's voltage law of a series RLC loop driven by a sinusoidal source.

    The charge `q` of the loop follows `L q'' + R q' + q / C = V cos(omega t)`, with the inductance `L`, the resistance
    `R`, and the capacitance `C` of the loop. The same equation rings down a loop without a source, `V = 0`, and holds
    for a mass on a damped spring, with the mass, the damping, and the compliance in place of `L`, `R`, and `C`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the loop, which holds the charge.

        state:
            The name of the charge of the loop.

        L:
            The inductance of the loop.

        R:
            The resistance of the loop.

        C:
            The capacitance of the loop.

        V:
            The amplitude of the source voltage.

        omega:
            The angular frequency of the source.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.engineering.circuits import KirchhoffVoltageInteraction
        >>> loop = Element('loop', values={'q': 1.0})
        >>> kvl = KirchhoffVoltageInteraction('kvl', target='loop', R=0.1)
        >>> System(elements=[loop], interactions=[kvl]).prepare().states_
        ('loop.q', "loop.q'")
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'q',
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        R: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.open(0, oo)] = 1.0,
        V: float = 0.0,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.L = L
        self.R = R
        self.C = C
        self.V = V
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the voltage law of the loop.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        loop, t = context.target, context.t
        q = getattr(loop, self.state)
        law = ConstraintLaw(
            context.L * q.diff(t, 2) + context.R * q.diff(t) + q / context.C == context.V * cos(context.omega * t),
        )
        self.laws_: list[BaseLaw] = [law]


class ChuaCircuitElement(Element):
    """Chua circuit, with the voltages `x` and `y` of its capacitors and the current `z` of its inductor.

    The interactions of `ChuaSystem` and `MixedModeChuaSystem` change the three states.

    Args:
        label:
            The label of the circuit.

        x:
            The initial voltage of the first capacitor.

        y:
            The initial voltage of the second capacitor.

        z:
            The initial current of the inductor.

    Examples:
        >>> from skcomplex.systems.engineering.circuits._circuits import ChuaCircuitElement
        >>> ChuaCircuitElement('circuit', x=1.0).x
        1.0
    """

    def __init__(self, label: str, *, x: float = 0.1, y: float = 0.0, z: float = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class ChuaInteraction(Interaction):
    """Chua circuit with the piecewise-linear current of its diode, which gives the double scroll.

    The states follow `x' = alpha (y - x - m1 x - (m0 - m1) (|x + 1| - |x - 1|) / 2)`, `y' = x - y + z`, and
    `z' = -beta y`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the circuit.

        alpha:
            The ratio of the capacitances.

        beta:
            The ratio of the inductance to the second capacitance.

        m0:
            The inner slope of the diode.

        m1:
            The outer slope of the diode.

    Examples:
        >>> from skcomplex.systems.engineering.circuits._circuits import ChuaInteraction
        >>> ChuaInteraction('chua', target='circuit').alpha
        15.6
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 15.6,
        beta: Annotated[float, RealSet.open(0, oo)] = 28.0,
        m0: float = -8 / 7,
        m1: float = -5 / 7,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.m0 = m0
        self.m1 = m1

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the states of the circuit.

        Args:
            context:
                The namespace of the circuit.
        """
        super()._prepare(context)
        s, x, y, z = context, context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseLaw] = [
            RateLaw(x.diff(s.t), s.alpha * (y - x - s.m1 * x - (s.m0 - s.m1) * (abs(x + 1) - abs(x - 1)) / 2)),
            RateLaw(y.diff(s.t), x - y + z),
            RateLaw(z.diff(s.t), -s.beta * y),
        ]


class MultiscrollChuaInteraction(Interaction):
    """Chua circuit with a sine diode, which gives attractors of many scrolls.

    The states follow `x' = alpha (y - f(x))`, `y' = x - y + z`, and `z' = -beta y`, with
    `f(x) = -b sin(pi x / (2 a))`, continued linearly beyond `|x| = 2 a c`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the circuit.

        alpha:
            The ratio of the capacitances.

        beta:
            The ratio of the inductance to the second capacitance.

        a:
            The half period of the sine in `x`.

        b:
            The amplitude of the sine.

        c:
            The number of half periods on each side, beyond which the diode is linear.

    Examples:
        >>> from skcomplex.systems.engineering.circuits._circuits import MultiscrollChuaInteraction
        >>> MultiscrollChuaInteraction('chua', target='circuit').alpha
        10.82
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 10.82,
        beta: Annotated[float, RealSet.open(0, oo)] = 14.286,
        a: Annotated[float, RealSet.open(0, oo)] = 1.3,
        b: Annotated[float, RealSet.open(0, oo)] = 0.11,
        c: Annotated[float, RealSet.open(0, oo)] = 3.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.a = a
        self.b = b
        self.c = c

    @staticmethod
    def _scroll_nonlinearity(x: Expression, a: Expression, b: Expression, c: Expression) -> Expression:
        """Return the sine characteristic of the multiscroll Chua circuit.

        It is continued linearly beyond `|x| = 2 a c`.
        """
        edge = 2 * a * c
        slope = b * pi / (2 * a)
        return where(x >= edge, slope * (x - edge), where(x <= -edge, slope * (x + edge), -b * sin(pi * x / (2 * a))))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the states of the circuit.

        Args:
            context:
                The namespace of the circuit.
        """
        super()._prepare(context)
        s, x, y, z = context, context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseLaw] = [
            RateLaw(x.diff(s.t), s.alpha * (y - self._scroll_nonlinearity(x, s.a, s.b, s.c))),
            RateLaw(y.diff(s.t), x - y + z),
            RateLaw(z.diff(s.t), -s.beta * y),
        ]


class MixedModeChuaInteraction(Interaction):
    """Slow-fast Chua circuit whose oscillations mix small and large amplitudes.

    The states follow `epsilon x' = -y + (a + b x) x^2`, `y' = alpha (x - R y - z)`, and `z' = c - beta y`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the circuit.

        epsilon:
            The first capacitance, which sets the fast time scale.

        a:
            The quadratic coefficient of the diode.

        b:
            The cubic coefficient of the diode.

        alpha:
            The inverse inductance.

        R:
            The resistance.

        beta:
            The gain of the controlled source over the second capacitance.

        c:
            The offset of the controlled source.

    Examples:
        >>> from skcomplex.systems.engineering.circuits._circuits import MixedModeChuaInteraction
        >>> MixedModeChuaInteraction('chua', target='circuit').c
        0.00053
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.01,
        a: float = 1.5,
        b: float = -1.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 1.0,
        R: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.005,
        c: float = 0.00053,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.a = a
        self.b = b
        self.alpha = alpha
        self.R = R
        self.beta = beta
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the states of the circuit.

        Args:
            context:
                The namespace of the circuit.
        """
        super()._prepare(context)
        s, x, y, z = context, context.target.x, context.target.y, context.target.z
        self.laws_: list[BaseLaw] = [
            RateLaw(x.diff(s.t), (-y + (s.a + s.b * x) * x**2) / s.epsilon),
            RateLaw(y.diff(s.t), s.alpha * (x - s.R * y - z)),
            RateLaw(z.diff(s.t), s.c - s.beta * y),
        ]


class RlcCircuitSystem(BaseSystem):
    """A series RLC circuit written as Kirchhoff's voltage law.

    The law is `L q'' + R q' + q / C = V cos(ω t)`. The system has the charge `circuit.q` and the current
    `circuit.q'`, and the voltage law `kvl` holds the inductance `kvl.L`, the resistance `kvl.R`, and the capacitance
    `kvl.C`.

    `simulate()` runs to time 50 in frames 0.05 apart by default.

    Args:
        q:
            The initial charge of the capacitor.

        current:
            The initial current.

        L:
            The inductance.

        R:
            The resistance.

        C:
            The capacitance.

        V:
            The amplitude of the source voltage.

        omega:
            The angular frequency of the source.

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
        - Kirchhoff 1845

    Examples:
        >>> from skcomplex.systems.engineering.circuits import RlcCircuitSystem
        >>> RlcCircuitSystem(R=0.5).prepare().states_
        ('circuit.q', "circuit.q'")
    """

    _horizon = np.arange(1001) * 0.05

    _topics = ('electromagnetism', 'circuit', 'ode', 'second order')

    def __init__(
        self,
        *,
        q: float = 1.0,
        current: float = 0.0,
        L: float = 1.0,
        R: float = 0.1,
        C: float = 1.0,
        V: float = 0.0,
        omega: float = 1.0,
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
        self.q = q
        self.current = current
        self.L = L
        self.R = R
        self.C = C
        self.V = V
        self.omega = omega

    def _build_system(self) -> System:
        """Return the loop and its voltage law."""
        values = {'q': self.q, "q'": self.current}
        kvl = KirchhoffVoltageInteraction(
            'kvl',
            target='circuit',
            L=self.L,
            R=self.R,
            C=self.C,
            V=self.V,
            omega=self.omega,
        )
        return System(self.label, elements=[Element('circuit', values=values)], interactions=[kvl])


class ChuaSystem(BaseSystem):
    """Chua's circuit, whose double-scroll or multiscroll attractor is chaotic.

    The voltages of the two capacitors and the current of the inductor, in dimensionless form, follow `x' = alpha (y -
    f(x))`, `y' = x - y + z`, and `z' = -β y`. The piecewise-linear diode has `f(x) = x + m1 x + (m0 - m1) (|x + 1| - |x
    - 1|) / 2`, which gives the double scroll. The sine diode has `f(x) = -b sin(π x / (2 a))`, continued linearly
    beyond `|x| = 2 a c`, which gives several scrolls side by side. The system has the states `circuit.x`, `circuit.y`,
    and `circuit.z`.

    `simulate()` runs to time 100 in frames 0.05 apart by default.

    Args:
        x:
            The initial voltage of the first capacitor, or `None` for 0.1 with the piecewise-linear diode and 1 with
            the sine diode.

        y:
            The initial voltage of the second capacitor, or `None` for 0 with the piecewise-linear diode and 1 with the
            sine diode.

        z:
            The initial current of the inductor.

        nonlinearity:
            The characteristic of the diode, `'piecewise-linear'` for the double scroll or `'sine'` for multiple
            scrolls.

        alpha:
            The ratio of the capacitances, or `None` for 15.6 with the piecewise-linear diode and 10.82 with the sine
            diode.

        beta:
            The ratio of the inductance to the second capacitance, or `None` for 28 with the piecewise-linear diode and
            14.286 with the sine diode.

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

    Raises:
        ParameterError:
            The nonlinearity is neither `'piecewise-linear'` nor `'sine'`.

    References:
        - Chua, Komuro, and Matsumoto 1986
        - Tang et al. 2001
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import ChuaSystem
        >>> ChuaSystem(nonlinearity='sine').prepare().system_.interactions[0].alpha
        10.82
    """

    _horizon = np.arange(2001) * 0.05

    _topics = ('circuit', 'chaos', 'ode', 'attractor')

    def __init__(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float = 0.0,
        nonlinearity: str = 'piecewise-linear',
        alpha: float | None = None,
        beta: float | None = None,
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
        self.x = x
        self.y = y
        self.z = z
        self.nonlinearity = nonlinearity
        self.alpha = alpha
        self.beta = beta

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        if self.nonlinearity not in CHUA_NONLINEARITIES:
            error_msg = f"Unknown nonlinearity {self.nonlinearity!r}. Use 'piecewise-linear' or 'sine'."
            raise ParameterError(error_msg)
        sine = self.nonlinearity == 'sine'
        start = (1.0, 1.0) if sine else (0.1, 0.0)
        x = start[0] if self.x is None else self.x
        y = start[1] if self.y is None else self.y
        circuit = ChuaCircuitElement('circuit', x=x, y=y, z=self.z)
        kind = MultiscrollChuaInteraction if sine else ChuaInteraction
        settings = {
            name: value for name, value in {'alpha': self.alpha, 'beta': self.beta}.items() if value is not None
        }
        chua = kind('chua', target='circuit').set_params(**settings)
        return System(self.label, elements=[circuit], interactions=[chua])


class MixedModeChuaSystem(BaseSystem):
    """A modified Chua circuit on three time scales.

    Its oscillations mix small and large amplitudes. The circuit follows `ε x' = -y + (a + b x) x^2`,
    `y' = alpha (x - R y - z)`, and `z' = c - β y`. For `ε = 0.01`, `a = 1.5`, `b = -1`, and `β = 0.005`, the circuit
    has small oscillations only for `c = 0`, large ones only for `c = 0.00105`, and mixed-mode oscillations for
    `c = 0.00053`. The system has the states `circuit.x`, `circuit.y`, and `circuit.z`.

    `simulate()` runs to time 200 in frames 0.5 apart by default.

    Args:
        x:
            The initial voltage of the first capacitor.

        y:
            The initial current of the inductor.

        z:
            The initial voltage of the second capacitor.

        epsilon:
            The first capacitance, which sets the fast time scale.

        a:
            The quadratic coefficient of the diode.

        b:
            The cubic coefficient of the diode.

        alpha:
            The inverse inductance.

        R:
            The resistance.

        beta:
            The gain of the controlled source over the second capacitance.

        c:
            The offset of the controlled source.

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
        - Krupa, Popović, and Kopell 2008
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import MixedModeChuaSystem
        >>> MixedModeChuaSystem(c=0.0).prepare().system_.interactions[0].c
        0.0
    """

    _horizon = np.arange(401) * 0.5

    _topics = ('circuit', 'mixed-mode oscillations', 'canards', 'slow-fast', 'ode')

    def __init__(
        self,
        *,
        x: float = 0.01,
        y: float = 0.0,
        z: float = 0.0,
        epsilon: float = 0.01,
        a: float = 1.5,
        b: float = -1.0,
        alpha: float = 1.0,
        R: float = 0.0,
        beta: float = 0.005,
        c: float = 0.00053,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = MIXED_MODE_CHUA_SOLVER,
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
        self.epsilon = epsilon
        self.a = a
        self.b = b
        self.alpha = alpha
        self.R = R
        self.beta = beta
        self.c = c

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        circuit = ChuaCircuitElement('circuit', x=self.x, y=self.y, z=self.z)
        chua = MixedModeChuaInteraction(
            'chua',
            target='circuit',
            epsilon=self.epsilon,
            a=self.a,
            b=self.b,
            alpha=self.alpha,
            R=self.R,
            beta=self.beta,
            c=self.c,
        )
        return System(
            self.label,
            elements=[circuit],
            interactions=[chua],
        )


class MemristorOscillatorSystem(DynamicalSystem):
    """The simplest memristor oscillator.

    It is a capacitor, an inductor, and a memristor in series. The capacitor voltage, the inductor current, and the
    internal state of the memristor follow `C v' = i`, `L i' = -v - β (w^2 - 1) i`, and `w' = -i - alpha w + w i`. The
    memristor has the memristance `β (w^2 - 1)`, and the circuit oscillates chaotically for the default values. The
    system has the states `circuit.v`, `circuit.i`, and `circuit.w`.

    `simulate()` runs to time 200 in frames 0.1 apart by default.

    Args:
        v:
            The initial voltage of the capacitor.

        i:
            The initial current.

        w:
            The initial internal state of the memristor.

        C:
            The capacitance.

        L:
            The inductance.

        alpha:
            The decay rate of the memristor state.

        beta:
            The scale of the memristance.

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
        - Muthuswamy and Chua 2010
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import MemristorOscillatorSystem
        >>> MemristorOscillatorSystem(L=2.0).prepare().system_.get_params()['equations__L']
        2.0
    """

    _horizon = np.arange(2001) * 0.1

    _topics = ('circuit', 'memristor', 'chaos', 'ode')

    def __init__(
        self,
        *,
        v: float = 0.1,
        i: float = 0.0,
        w: float = 0.1,
        C: float = 1.0,
        L: float = 3.0,
        alpha: float = 0.6,
        beta: float = 1.5,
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
            element='circuit',
            label=label,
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
        self.v = v
        self.i = i
        self.w = w
        self.C = C
        self.L = L
        self.alpha = alpha
        self.beta = beta

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'v': self.v,
            'i': self.i,
            'w': self.w,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'C': self.C,
            'L': self.L,
            'alpha': self.alpha,
            'beta': self.beta,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the states of the circuit."""
        return {
            'v': lambda s: s.target.i / s.C,
            'i': lambda s: -(s.target.v + s.beta * (s.target.w**2 - 1) * s.target.i) / s.L,
            'w': lambda s: -s.target.i - s.alpha * s.target.w + s.target.w * s.target.i,
        }


class TunnelDiodeOscillatorSystem(DynamicalSystem):
    """A tunnel-diode oscillator.

    It is an inductor and a capacitor in parallel with a negative-resistance diode. The diode current is
    `h(V) = gamma V^3 - alpha V`, so Kirchhoff's laws give `C V' = -h(V) - i` and `L i' = V`, which is the van der Pol
    oscillator with `ε = alpha sqrt(L / C)`. The voltage settles on a limit cycle of amplitude near
    `2 sqrt(alpha / (3 gamma))`. The system has the voltage `circuit.V` and the inductor current `circuit.i`.

    `simulate()` runs to time 50 in frames 0.05 apart by default.

    Args:
        V:
            The initial voltage.

        i:
            The initial current of the inductor.

        L:
            The inductance.

        C:
            The capacitance.

        alpha:
            The negative conductance of the diode at zero voltage.

        gamma:
            The cubic coefficient of the diode.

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
        - van der Pol 1926
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import TunnelDiodeOscillatorSystem
        >>> TunnelDiodeOscillatorSystem(alpha=2.0).prepare().system_.get_params()['equations__alpha']
        2.0
    """

    _horizon = np.arange(1001) * 0.05

    _topics = ('circuit', 'oscillation', 'limit cycle', 'ode')

    def __init__(
        self,
        *,
        V: float = 0.1,
        i: float = 0.0,
        L: float = 1.0,
        C: float = 1.0,
        alpha: float = 1.0,
        gamma: float = 1.0,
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
            element='circuit',
            label=label,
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
        self.V = V
        self.i = i
        self.L = L
        self.C = C
        self.alpha = alpha
        self.gamma = gamma

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'V': self.V,
            'i': self.i,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'L': self.L,
            'C': self.C,
            'alpha': self.alpha,
            'gamma': self.gamma,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the states of the circuit."""
        return {
            'V': lambda s: -(s.gamma * s.target.V**3 - s.alpha * s.target.V + s.target.i) / s.C,
            'i': lambda s: s.target.V / s.L,
        }


class ImpulsiveCircuitsSystem(BaseSystem):
    """An RLC circuit driven by a periodic train of current impulses.

    It follows `L x'' + R x' + x / C = (A / C) Σ δ(t - k T)`. Every impulse is an event that raises the rate of
    change `x'` by `A / (L C)`, and between impulses the circuit rings down freely. The response settles on a periodic,
    non-sinusoidal waveform of period `T`. The system has the response `circuit.x` and its rate `circuit.x'`, kicked by
    the impulses `impulse`, and the voltage law `free` holds the inductance `free.L`, the resistance `free.R`, and the
    capacitance `free.C`.

    `simulate()` runs to time 40 in frames 0.05 apart by default.

    Args:
        x:
            The initial value of the response, the current of the coil.

        current:
            The initial rate of change of the response.

        L:
            The inductance.

        R:
            The resistance.

        C:
            The capacitance.

        A:
            The strength of every impulse.

        T:
            The period of the impulses.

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
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.engineering.circuits import ImpulsiveCircuitsSystem
        >>> ImpulsiveCircuitsSystem(T=3.0).prepare().system_.interactions[0].period
        3.0
    """

    _horizon = np.arange(801) * 0.05

    _topics = ('circuit', 'impulses', 'events', 'hybrid')

    def __init__(
        self,
        *,
        x: float = 0.0,
        current: float = 0.0,
        L: float = 1.0,
        R: float = 0.1,
        C: float = 1.0,
        A: float = 1.0,
        T: float = 2.0,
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
        self.x = x
        self.current = current
        self.L = L
        self.R = R
        self.C = C
        self.A = A
        self.T = T

    def _build_system(self) -> System:
        """Return the circuit, the impulses, and the voltage law of the free circuit."""
        values = {'x': self.x, "x'": self.current}
        kick = {"x'": lambda s: s.target.x.diff(s.t) + self.A / (s.free.L * s.free.C)}
        return System(
            self.label,
            elements=[Element('circuit', values=values)],
            interactions=[
                PulseInteraction('impulse', target='circuit', reset=kick, period=self.T),
                KirchhoffVoltageInteraction('free', target='circuit', state='x', L=self.L, R=self.R, C=self.C),
            ],
        )
