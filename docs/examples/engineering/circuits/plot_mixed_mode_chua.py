"""
# Mixed-mode Chua circuit

On three time scales, the modified Chua circuit alternates between a few small oscillations and a large relaxation
spike, over and over: a mixed-mode oscillation.
"""

# %%
# The example builds `MixedModeChuaSystem` with `epsilon = 0.01` and `c = 0.00053`, integrated with the Radau
# method for the stiff fast variable, and runs for 200 time units. The default blueprint shows `x`, `y`, and `z` in one
# time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.circuits import ChuaCircuitElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role

MIXED_MODE_CHUA_SOLVER = ScipyODESolver(method='Radau')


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
    """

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
        s, x, y, z = (
            context,
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=(-y + (s.get_value('a') + s.get_value('b') * x) * x**2) / s.get_value('epsilon'),
            ),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=s.get_value('alpha') * (x - s.get_value('R') * y - z)),
            DynamicLaw(target=z.diff(s.get_value('time')), rate=s.get_value('c') - s.get_value('beta') * y),
        ]


class MixedModeChuaSystem(BaseSystem):
    """A modified Chua circuit on three time scales.

    Its oscillations mix small and large amplitudes. The circuit follows `ε x' = -y + (a + b x) x^2`,
    `y' = alpha (x - R y - z)`, and `z' = c - β y`. For `ε = 0.01`, `a = 1.5`, `b = -1`, and `β = 0.005`, the circuit
    has small oscillations only for `c = 0`, large ones only for `c = 0.00105`, and mixed-mode oscillations for
    `c = 0.00053`. The system has the states `circuit.x`, `circuit.y`, and `circuit.z`.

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
    """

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
        """Return the components of the system built from its model constants."""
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
            components=[circuit, chua],
        )


SYSTEM = 'mixed_mode_chua'

system = MixedModeChuaSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.5, observers=[observer])

# %%
# Small, large, and mixed
# -----------------------
# The slow drift `c` selects the regime: for `c = 0` the fast variable `x` should make only small oscillations, for
# `c = 0.00105` only large ones, and for `c = 0.00053` small and large oscillations should alternate.

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for ax, c in zip(axes, [0.0, 0.00053, 0.00105], strict=True):
    run = MixedModeChuaSystem(c=c).prepare().simulate(horizon=np.arange(801) * 0.25)
    ax.plot(run.times, run.get_values('circuit.x'), linewidth=0.8)
    ax.set_ylabel('x')
    ax.set_title(f'c = {c}', fontsize=10)
axes[-1].set_xlabel('time')
fig.suptitle('Small, mixed-mode, and large oscillations')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and small oscillations come between the spikes for
# `c = 0.00053` and not for `c = 0.00105`.

check_system(MixedModeChuaSystem())


def _peaks(series):
    """Return the values of the local maxima of a series."""
    inner = series[1:-1]
    return inner[(inner > series[:-2]) & (inner > series[2:])]


for c, mixed in [(0.00053, True), (0.00105, False)]:
    solver = ScipyODESolver(method='Radau')
    run = MixedModeChuaSystem(c=c, solver=solver).prepare().simulate(horizon=np.arange(501) * 0.1)
    peaks = _peaks(run.get_values('circuit.x')[100:])
    assert (peaks > 1.0).sum() >= 4
    assert ((peaks < 0.3).sum() >= 4) == mixed
