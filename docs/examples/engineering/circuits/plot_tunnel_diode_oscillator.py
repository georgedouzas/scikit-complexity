"""
# Tunnel-diode oscillator

The negative resistance of the tunnel diode amplifies small voltages and damps large ones, so a tiny initial voltage
grows into a self-sustained oscillation of fixed amplitude, the limit cycle of the van der Pol oscillator.
"""

# %%
# The example builds `TunnelDiodeOscillatorSystem` with `L = C = 1`, `alpha = gamma = 1`, and the initial voltage 0.1,
# and runs for 50 time units. The default blueprint shows the voltage and the current in one time series view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class TunnelDiodeOscillatorSystem(DynamicalSystem):
    """A tunnel-diode oscillator.

    It is an inductor and a capacitor in parallel with a negative-resistance diode. The diode current is
    `h(V) = gamma V^3 - alpha V`, so Kirchhoff's laws give `C V' = -h(V) - i` and `L i' = V`, which is the van der Pol
    oscillator with `ε = alpha sqrt(L / C)`. The voltage settles on a limit cycle of amplitude near
    `2 sqrt(alpha / (3 gamma))`. The system has the voltage `circuit.V` and the inductor current `circuit.i`.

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
    """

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

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'L': self.L,
            'C': self.C,
            'alpha': self.alpha,
            'gamma': self.gamma,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the states of the circuit."""
        return {
            'V': lambda s: -(
                s.get_value('gamma') * s.get_value('circuit.V') ** 3
                - s.get_value('alpha') * s.get_value('circuit.V')
                + s.get_value('circuit.i')
            )
            / s.get_value('C'),
            'i': lambda s: s.get_value('circuit.V') / s.get_value('L'),
        }


SYSTEM = 'tunnel_diode_oscillator'

system = TunnelDiodeOscillatorSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# One limit cycle
# ---------------
# Runs started inside and outside should all converge on one closed orbit, whose voltage amplitude is close to
# `2 sqrt(alpha / (3 gamma)) = 1.15` for a weak nonlinearity and grows towards 2 as `alpha` becomes large.

fig, ax = plt.subplots(figsize=(6, 5))
for V0, i0 in [(0.1, 0.0), (2.0, 1.0), (-1.5, -1.5), (0.0, 2.5)]:
    run = TunnelDiodeOscillatorSystem(V=V0, i=i0).prepare().simulate(horizon=np.arange(1001) * 0.05)
    ax.plot(run.get_values('circuit.V'), run.get_values('circuit.i'), linewidth=0.8)
    ax.plot(V0, i0, 'o', color='gray', markersize=4)
amplitude = np.abs(trajectory.get_values('circuit.V')[trajectory.times > 30]).max()
for side in (-1, 1):
    ax.axvline(side * 2 * np.sqrt(1 / 3), color='black', linestyle='--', linewidth=0.8)
ax.set_xlabel('voltage V')
ax.set_ylabel('current i')
ax.set_title(f'Limit cycle of amplitude {amplitude:.2f}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the oscillator settles on the van der Pol limit cycle of
# amplitude `2 sqrt(alpha / 3)`.

check_system(TunnelDiodeOscillatorSystem())

run = TunnelDiodeOscillatorSystem(alpha=1.0, gamma=1.0).prepare().simulate(horizon=np.arange(1001) * 0.05)
assert np.isclose(np.abs(run.get_values('circuit.V')[-300:]).max(), 2 * np.sqrt(1 / 3), rtol=0.02)
