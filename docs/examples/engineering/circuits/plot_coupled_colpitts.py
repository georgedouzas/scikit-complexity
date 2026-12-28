"""
# Coupled Colpitts oscillators

Two chaotic Colpitts oscillators with natural frequencies 1.02 and 0.98 are coupled through the difference of their
second variables. Without coupling their phases drift apart, and for a moderate coupling the phases lock while the
amplitudes stay irregular.
"""

# %%
# The example builds `CoupledColpittsSystem` with the coupling `k = 0.4`. The default blueprint shows the three
# variables of both oscillators.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ColpittsOscillatorElement(Element):
    """Colpitts oscillator in dimensionless form.

    Its transistor conducts below a threshold of its third variable. The oscillator follows `x' = omega y - a F(z)`,
    `y' = c - omega x - z - b y`, and `z' = epsilon (y - d)`, with the transistor characteristic
    `F(z) = max(0, -1 - z)`, which is chaotic for `a = 30`, `b = 1`, `c = 20`, `d = 1`, and `epsilon = 1`.

    Args:
        label:
            The label of the oscillator.

        x:
            The initial first variable.

        y:
            The initial second variable.

        z:
            The initial third variable.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.1,
        y: float = 0.0,
        z: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class ColpittsDynamicsInteraction(Interaction):
    """Dynamics of one Colpitts oscillator, with its constants.

    It sets `x' = omega y - a F(z)`, `y' = c - omega x - z - b y`, and `z' = epsilon (y - d)`, with
    `F(z) = max(0, -1 - z)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator.

        omega:
            The natural frequency.

        a:
            The gain of the transistor.

        b:
            The damping of the second variable.

        c:
            The bias of the second variable.

        d:
            The offset of the third variable.

        epsilon:
            The time scale of the third variable.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: Annotated[float, RealSet.open(0, oo)] = 1.0,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        c: float = 20.0,
        d: float = 1.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three variables of the oscillator.

        Args:
            context:
                The namespace of the oscillator.
        """
        super()._prepare(context)
        o, t = context.get_value(self.target), context.get_value('time')
        conduction = where(o.z < -1, -1 - o.z, 0)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=o.x.diff(t), rate=context.get_value('omega') * o.y - context.get_value('a') * conduction),
            DynamicLaw(
                target=o.y.diff(t),
                rate=context.get_value('c') - context.get_value('omega') * o.x - o.z - context.get_value('b') * o.y,
            ),
            DynamicLaw(target=o.z.diff(t), rate=context.get_value('epsilon') * (o.y - context.get_value('d'))),
        ]


class ColpittsCouplingInteraction(Interaction):
    """Coupling of a Colpitts oscillator to another through their second variables.

    It adds `y_t' += k (y_s - y_t)`.

    Args:
        label:
            The label of the interaction.

        source:
            The path of the oscillator whose second variable the coupling reads.

        target:
            The path of the oscillator whose second variable the coupling changes.

        k:
            The coupling strength.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `k (y_s - y_t)` of the second variable of the target.

        Args:
            context:
                The namespace of both oscillators.
        """
        super()._prepare(context)
        y = context.get_value(f'{self.target}.y')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=y.diff(context.get_value('time')),
                rate=context.get_value('k') * (context.get_value(f'{self.source}.y') - y),
            ),
        ]


class CoupledColpittsSystem(BaseSystem):
    """Two detuned chaotic Colpitts oscillators.

    They are coupled through the difference of their second variables. Oscillator `i` follows `x' = omega_i y - a F(z)`,
    `y' = c - omega_i x - z - b y + k (y_j - y_i)`, and `z' = epsilon (y - d)`, with the transistor characteristic
    `F(z) = max(0, -1 - z)`. The phase of an oscillator is the angle of its orbit in the plane of `y` and `z`, around
    the means of both. Without coupling the two oscillators run at different mean frequencies and their phases drift
    apart, while for `k` near 0.3 to 0.5 their phases lock although their amplitudes stay irregular.

    The system has the states `oscillator_0.x`, `oscillator_0.y`, `oscillator_0.z`, and the same states of
    `oscillator_1`.

    Args:
        k:
            The coupling strength.

        omegas:
            The natural frequencies of the two oscillators.

        a:
            The gain of the transistor.

        b:
            The damping of the second variable.

        c:
            The bias of the second variable.

        d:
            The offset of the third variable.

        epsilon:
            The time scale of the third variable.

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
        - Kennedy 1994
        - Datseris and Parlitz 2022
    """

    _topics = ('circuit', 'synchronization', 'chaos', 'ode')

    def __init__(
        self,
        *,
        k: float = 0.4,
        omegas: tuple[float, float] = (1.02, 0.98),
        a: float = 30.0,
        b: float = 1.0,
        c: float = 20.0,
        d: float = 1.0,
        epsilon: float = 1.0,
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
        self.k = k
        self.omegas = omegas
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        starts = ((0.1, 0.0, 0.0), (0.0, 0.1, 0.2))
        oscillators = [
            ColpittsOscillatorElement(f'oscillator_{index}', x=start[0], y=start[1], z=start[2])
            for index, start in enumerate(starts)
        ]
        dynamics = [
            ColpittsDynamicsInteraction(
                f'dynamics_{index}',
                target=f'oscillator_{index}',
                omega=omega,
                a=self.a,
                b=self.b,
                c=self.c,
                d=self.d,
                epsilon=self.epsilon,
            )
            for index, omega in enumerate(self.omegas)
        ]
        couplings = [
            ColpittsCouplingInteraction(f'coupling_{target}', source=source, target=target, k=self.k)
            for source, target in (('oscillator_1', 'oscillator_0'), ('oscillator_0', 'oscillator_1'))
        ]
        return System(self.label, components=[*oscillators, *dynamics, *couplings])


SYSTEM = 'coupled_colpitts'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = CoupledColpittsSystem().prepare().simulate(horizon=np.arange(251) * 0.2, observers=[observer])

# %%
# Phase difference
# ----------------
# The phase of an oscillator is the angle of its orbit in the plane of `y` and `z`, around their means, since the
# projection on `x` and `y` does not rotate around a single point. The phase difference should drift without coupling
# and stay within a turn for `k = 0.4`.

fig, ax = plt.subplots(figsize=(6, 4))
for coupling in [0.0, 0.4]:
    trajectory = CoupledColpittsSystem(k=coupling).prepare().simulate(horizon=np.arange(8001) * 0.05)
    settled = trajectory.times > 100
    phases = []
    for index in range(2):
        y = np.ravel(trajectory.get_values(f'oscillator_{index}.y'))[settled]
        z = np.ravel(trajectory.get_values(f'oscillator_{index}.z'))[settled]
        phases.append(np.unwrap(np.arctan2(z - z.mean(), y - y.mean())))
    ax.plot(trajectory.times[settled], (phases[0] - phases[1]) / (2 * np.pi), label=f'k = {coupling}')
ax.set_xlabel('time')
ax.set_ylabel('phase difference (turns)')
ax.set_title('Phase locking of two Colpitts oscillators')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the phases of the detuned oscillators drift apart without
# coupling and stay together for `k = 0.4`.

check_system(CoupledColpittsSystem())


def _phase(y, z):
    """Return the unwrapped angle of an orbit in the plane of two variables, around their means."""
    return np.unwrap(np.arctan2(z - z.mean(), y - y.mean()))


for k, locked in [(0.0, False), (0.4, True)]:
    run = CoupledColpittsSystem(k=k).prepare().simulate(horizon=400)
    settled = run.times > 100
    phases = [
        _phase(run.get_values(f'oscillator_{index}.y')[settled], run.get_values(f'oscillator_{index}.z')[settled])
        for index in range(2)
    ]
    assert (np.ptp(phases[0] - phases[1]) < 2 * np.pi) == locked
