"""
# Chua's circuit

The voltage across the first capacitor of Chua's circuit spirals around one of two outer equilibria, then jumps to the
other at irregular times: the double-scroll chaotic attractor.
"""

# %%
# The example builds `ChuaSystem` with the piecewise-linear diode and its default constants, and runs
# for 100 time units. The default blueprint shows the two capacitor voltages `x` and `y` and the inductor current `z` in
# one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, pi, sin
from sage.sets.real_set import RealSet
from scipy.optimize import brentq
from scipy.signal import find_peaks

from shared.checks import check_system, expect_error
from shared.engineering.circuits import ChuaCircuitElement
from shared.engineering.electrical import (
    CapacitorInteraction,
    ChuaDiodeInteraction,
    CurrentSourceInteraction,
    DiodeInteraction,
    GroundInteraction,
    InductorInteraction,
    OperationalAmplifierInteraction,
    ResistorInteraction,
    VoltageSourceInteraction,
)
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParamError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

CHUA_NONLINEARITIES = ('piecewise-linear', 'sine')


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
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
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
        s, x, y, z = (
            context,
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=s.get_value('alpha')
                * (
                    y
                    - x
                    - s.get_value('m1') * x
                    - (s.get_value('m0') - s.get_value('m1')) * (abs(x + 1) - abs(x - 1)) / 2
                ),
            ),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=x - y + z),
            DynamicLaw(target=z.diff(s.get_value('time')), rate=-s.get_value('beta') * y),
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
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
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
        s, x, y, z = (
            context,
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=s.get_value('alpha')
                * (y - self._scroll_nonlinearity(x, s.get_value('a'), s.get_value('b'), s.get_value('c'))),
            ),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=x - y + z),
            DynamicLaw(target=z.diff(s.get_value('time')), rate=-s.get_value('beta') * y),
        ]


class ChuaSystem(BaseSystem):
    """Chua's circuit, whose double-scroll or multiscroll attractor is chaotic.

    The voltages of the two capacitors and the current of the inductor, in dimensionless form, follow `x' = alpha (y -
    f(x))`, `y' = x - y + z`, and `z' = -β y`. The piecewise-linear diode has `f(x) = x + m1 x + (m0 - m1) (|x + 1| - |x
    - 1|) / 2`, which gives the double scroll. The sine diode has `f(x) = -b sin(π x / (2 a))`, continued linearly
    beyond `|x| = 2 a c`, which gives several scrolls side by side. The system has the states `circuit.x`, `circuit.y`,
    and `circuit.z`.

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
        ParamError:
            The nonlinearity is neither `'piecewise-linear'` nor `'sine'`.

    References:
        - Chua, Komuro, and Matsumoto 1986
        - Tang et al. 2001
        - Trzaska 2023
    """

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
        """Return the components of the system built from its model constants."""
        if self.nonlinearity not in CHUA_NONLINEARITIES:
            error_msg = f"Unknown nonlinearity {self.nonlinearity!r}. Use 'piecewise-linear' or 'sine'."
            raise ParamError(error_msg)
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
        return System(self.label, components=[circuit, chua])


SYSTEM = 'chua'

system = ChuaSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = system.prepare().simulate(horizon=np.arange(2001) * 0.05, observers=[observer])

# %%
# The double scroll
# -----------------
# Projected on the two capacitor voltages, the trajectory should wind around both outer equilibria in two scrolls, and
# the largest Lyapunov exponent of the flow should be positive.

settled = trajectory.times > 10
exponents = lyapunov(system, kind_params={'n_exponents': 1, 'until': 300.0, 'dt': 0.01}).exponents
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(trajectory.get_values('circuit.x')[settled], trajectory.get_values('circuit.z')[settled], linewidth=0.5)
ax.set_xlabel('voltage x')
ax.set_ylabel('current z')
ax.set_title(f'Double scroll, largest Lyapunov exponent {exponents[0]:.2f}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its attractors stay bounded and visit their scrolls, and
# the circuit assembled from the electrical components of `shared.engineering.electrical` follows it.

check_system(ChuaSystem())


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


run = ChuaSystem().prepare().simulate(horizon=_horizon(100, 0.05))
x = run.get_values('circuit.x')[400:]
assert np.abs(x).max() < 3.0
assert 0.2 < (x > 0).mean() < 0.8

run = ChuaSystem(nonlinearity='sine').prepare().simulate(horizon=_horizon(600, 0.5))
x = run.get_values('circuit.x')[100:]
assert np.abs(x).max() < 15.0
assert x.min() < -4 * 1.3
assert x.max() > 4 * 1.3

with expect_error(ParamError, 'Unknown nonlinearity'):
    ChuaSystem(nonlinearity='cubic').prepare()


def _nodes(*names):
    """Return one node element of potential `v` per name."""
    return [Element(name, states={'v': 0.0}) for name in names]


def _series_rlc(solver='auto', backend='auto'):
    """Return a series RLC circuit that runs from a charged capacitor."""
    return System(
        components=[
            *_nodes('top', 'middle', 'bottom'),
            Element('tank', states={'u': 1.0, 'i': 0.0}),
            Element('coil', states={'i': 0.0}),
            Element('earth', states={'i': 0.0}),
            CapacitorInteraction('capacitor', a='top', b='bottom', branch='tank', C=0.2),
            ResistorInteraction('resistor', a='top', b='middle', R=0.05),
            InductorInteraction('inductor', a='middle', b='bottom', branch='coil', L=0.5),
            GroundInteraction('ground', node='bottom', branch='earth'),
        ],
        solver=solver,
        backend=backend,
    )


def _component_chua(solver='auto'):
    """Return Chua's circuit assembled from components with the values of `ChuaSystem`."""
    return System(
        components=[
            *_nodes('one', 'two', 'zero'),
            Element('first', states={'u': 0.1, 'i': 0.0}),
            Element('second', states={'u': 0.0, 'i': 0.0}),
            Element('coil', states={'i': 0.0}),
            Element('earth', states={'i': 0.0}),
            CapacitorInteraction('first_capacitor', a='one', b='zero', branch='first', C=1 / 15.6),
            CapacitorInteraction('second_capacitor', a='two', b='zero', branch='second', C=1.0),
            InductorInteraction('inductor', a='zero', b='two', branch='coil', L=1 / 28.0),
            ResistorInteraction('resistor', a='one', b='two', R=1.0),
            ChuaDiodeInteraction('diode', a='one', b='zero'),
            GroundInteraction('ground', node='zero', branch='earth'),
        ],
        solver=solver,
    )


# A series RLC circuit of components oscillates within 1% of `1 / (2 pi sqrt(L C))`, with either solver.
for solver in [ScipyODESolver(), RungeKuttaSolver(dt=1e-3)]:
    run = _series_rlc(solver).prepare().simulate(horizon=_horizon(10, 0.005))
    peaks, _ = find_peaks(run.get_values('tank.u').ravel())
    frequency = (len(peaks) - 1) / (run.times[peaks[-1]] - run.times[peaks[0]])
    assert np.isclose(frequency, 1 / (2 * math.pi * math.sqrt(0.5 * 0.2)), rtol=0.01)

# The linear equations of a circuit lower to symbolic laws that the Numba backend runs.
run = _series_rlc(backend=NumbaBackend()).prepare().simulate(horizon=_horizon(1, 0.01))
assert run.problem.backend == 'numba'
assert run.get_values('tank.u')[-1] < 1.0

# The currents into every node sum to zero.
run = _series_rlc().prepare().simulate(horizon=_horizon(2, 0.1))
np.testing.assert_allclose(
    (run.get_values('top.v') - run.get_values('middle.v')) / 0.05,
    run.get_values('coil.i'),
    atol=1e-8,
)
np.testing.assert_allclose(run.get_values('tank.i'), -run.get_values('coil.i'), atol=1e-8)

# A resistor in series with an exponential diode carries the solution of the diode equation.
diode_circuit = System(
    components=[
        *_nodes('plus', 'middle', 'zero'),
        Element('cell', states={'i': 0.0}),
        Element('earth', states={'i': 0.0}),
        VoltageSourceInteraction('source', a='plus', b='zero', branch='cell', V=1.0),
        ResistorInteraction('resistor', a='plus', b='middle', R=100.0),
        DiodeInteraction('diode', a='middle', b='zero', Is=1e-6, Vt=0.025),
        GroundInteraction('ground', node='zero', branch='earth'),
    ],
)
run = diode_circuit.prepare().simulate(horizon=_horizon(1, 0.25))
expected = brentq(
    lambda current: 1e-6 * (math.exp((1.0 - 100.0 * current) / 0.025) - 1) - current,
    0.0,
    0.01,
    xtol=1e-14,
)
current = (run.get_values('plus.v') - run.get_values('middle.v')) / 100.0
assert np.allclose(current.ravel(), expected, rtol=0, atol=1e-8)
assert np.allclose(run.get_values('cell.i').ravel(), -expected, rtol=0, atol=1e-8)

# A current source sets the voltage of the resistor it drives.
source_circuit = System(
    components=[
        *_nodes('top', 'zero'),
        Element('earth', states={'i': 0.0}),
        CurrentSourceInteraction('source', a='top', b='zero', current=0.5),
        ResistorInteraction('load', a='top', b='zero', R=4.0),
        GroundInteraction('ground', node='zero', branch='earth'),
    ],
)
assert np.allclose(source_circuit.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('top.v').ravel(), 2.0)

# An inverting amplifier has the gain `-R2 / R1`.
amplifier = System(
    components=[
        *_nodes('plus', 'sum', 'output', 'zero'),
        *[Element(name, states={'i': 0.0}) for name in ('cell', 'drive', 'earth')],
        VoltageSourceInteraction('source', a='plus', b='zero', branch='cell', V=0.5),
        ResistorInteraction('input', a='plus', b='sum', R=1.0),
        ResistorInteraction('feedback', a='sum', b='output', R=3.0),
        OperationalAmplifierInteraction('amplifier', p='zero', n='sum', out='output', branch='drive'),
        GroundInteraction('ground', node='zero', branch='earth'),
    ],
)
assert np.allclose(amplifier.prepare().simulate(horizon=_horizon(1, 0.5)).get_values('output.v').ravel(), -1.5)

# The capacitor voltages of the component circuit follow `ChuaSystem` over the first ten time units, before chaos
# parts the runs.
solver = ScipyODESolver(method='RK45', rtol=1e-10, atol=1e-10)
circuit = _component_chua(solver).prepare().simulate(horizon=_horizon(10, 0.05))
written = ChuaSystem(solver=solver).prepare().simulate(horizon=_horizon(10, 0.05))
assert np.allclose(circuit.get_values('first.u').ravel(), written.get_values('circuit.x').ravel(), rtol=0, atol=1e-4)
assert np.allclose(circuit.get_values('second.u').ravel(), written.get_values('circuit.y').ravel(), rtol=0, atol=1e-4)

# The component circuit meets the bounds of the double scroll.
voltage = _component_chua().prepare().simulate(horizon=_horizon(100, 0.05)).get_values('first.u')[400:]
assert np.abs(voltage).max() < 3.0
assert 0.2 < (voltage > 0).mean() < 0.8
