"""
# RLC circuit

The charge on the capacitor of a series RLC circuit rings at the natural frequency `1 / sqrt(L C)`, and the resistor
damps the ringing so the oscillation decays exponentially.
"""

# %%
# The example builds `RlcCircuitSystem` with `L = 1`, `R = 0.1`, `C = 1`, no source, and the capacitor charged
# to `q = 1`, and runs for 50 time units. The default blueprint shows the charge and its rate, the current, in one time
# series view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.engineering.circuits import KirchhoffVoltageInteraction
from shared.physics.particles import (
    InertiaInteraction,
    LinearDragInteraction,
    PeriodicForceInteraction,
    RestoringForceInteraction,
)
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class RlcCircuitSystem(BaseSystem):
    """A series RLC circuit written as Kirchhoff's voltage law.

    The law is `L q'' + R q' + q / C = V cos(ω t)`. The system has the charge `circuit.q` and the current
    `circuit.q'`, and the voltage law `kvl` holds the inductance `kvl.L`, the resistance `kvl.R`, and the capacitance
    `kvl.C`.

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
    """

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


SYSTEM = 'rlc_circuit'
L, R, C = 1.0, 0.1, 1.0


system = RlcCircuitSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# Damped ringing and resonance
# ----------------------------
# Underdamped, the charge should follow `exp(-R t / (2 L)) cos(omega_d t)` with `omega_d^2 = 1 / (L C) - R^2 / (4 L^2)`.
# Driven by `V cos(omega t)`, the steady amplitude should follow the resonance curve
# `V / sqrt((1 / C - L omega^2)^2 + (R omega)^2)`, peaked at the natural frequency.

times = trajectory.times
omega_d = np.sqrt(1 / (L * C) - R**2 / (4 * L**2))
exact = np.exp(-R * times / (2 * L)) * (np.cos(omega_d * times) + R / (2 * L * omega_d) * np.sin(omega_d * times))
frequencies = np.linspace(0.5, 1.5, 21)
amplitudes = []
for omega in frequencies:
    driven = RlcCircuitSystem(q=0.0, V=0.1, omega=omega).prepare().simulate(horizon=np.arange(1501) * 0.1)
    amplitudes.append(np.abs(driven.get_values('circuit.q')[-300:]).max())
grid = np.linspace(0.5, 1.5, 300)
fig, (ringing, resonance) = plt.subplots(1, 2, figsize=(10, 4))
ringing.plot(times, trajectory.get_values('circuit.q'), label='simulation')
ringing.plot(times, exact, color='black', linestyle='--', linewidth=1, label='exact solution')
ringing.plot(times, np.exp(-R * times / (2 * L)), color='gray', linewidth=0.8, label='envelope exp(-R t / 2L)')
ringing.set_xlabel('time')
ringing.set_ylabel('charge q')
ringing.set_title('Damped ringing')
ringing.legend()
resonance.plot(grid, 0.1 / np.sqrt((1 / C - L * grid**2) ** 2 + (R * grid) ** 2), color='black', label='theory')
resonance.plot(frequencies, amplitudes, 'o', label='simulation')
resonance.set_xlabel('driving frequency omega')
resonance.set_ylabel('steady amplitude of q')
resonance.set_title('Resonance at 1 / sqrt(L C)')
resonance.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the circuit follows a damped oscillator of equal
# coefficients to the solver tolerance.

check_system(RlcCircuitSystem())

charge = (
    RlcCircuitSystem(L=2.0, R=0.4, C=1 / 8, V=0.5, omega=1.3)
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.05)
    .get_values('circuit.q')
)
oscillator = System(
    elements=[Element('mass', values={'x': 1.0, "x'": 0.0})],
    interactions=[
        InertiaInteraction('inertia', target='mass', mass=2.0),
        RestoringForceInteraction('spring', target='mass', k=8.0),
        LinearDragInteraction('damping', target='mass', gamma=0.4),
        PeriodicForceInteraction('drive', target='mass', F=0.5, omega=1.3),
    ],
)
displacement = oscillator.prepare().simulate(horizon=np.arange(1001) * 0.05).get_values('mass.x').ravel()
assert np.allclose(charge, displacement, rtol=1e-5, atol=1e-5)
