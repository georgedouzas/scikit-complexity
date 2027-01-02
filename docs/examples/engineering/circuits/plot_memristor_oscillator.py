"""
# Memristor oscillator

A capacitor, an inductor, and a memristor in series are enough for chaos: the memristance changes with the current
that has flowed through it, and the voltage oscillates with irregular, never-repeating amplitudes.
"""

# %%
# The example builds `MemristorOscillatorSystem` with `C = 1`, `L = 3`, `alpha = 0.6`, and `beta = 1.5`, and runs for
# 200 time units. The default blueprint shows the voltage, the current, and the memristor state in one time series
# view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.analysis import lyapunov
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class MemristorOscillatorSystem(DynamicalSystem):
    """The simplest memristor oscillator.

    It is a capacitor, an inductor, and a memristor in series. The capacitor voltage, the inductor current, and the
    internal state of the memristor follow `C v' = i`, `L i' = -v - β (w^2 - 1) i`, and `w' = -i - alpha w + w i`. The
    memristor has the memristance `β (w^2 - 1)`, and the circuit oscillates chaotically for the default values. The
    system has the states `circuit.v`, `circuit.i`, and `circuit.w`.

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
    """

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

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'C': self.C,
            'L': self.L,
            'alpha': self.alpha,
            'beta': self.beta,
        }

    def _get_equations(self) -> Equations:
        """Return the rates of the states of the circuit."""
        return {
            'v': lambda s: s.get_value('circuit.i') / s.get_value('C'),
            'i': lambda s: -(
                s.get_value('circuit.v')
                + s.get_value('beta') * (s.get_value('circuit.w') ** 2 - 1) * s.get_value('circuit.i')
            )
            / s.get_value('L'),
            'w': lambda s: -s.get_value('circuit.i')
            - s.get_value('alpha') * s.get_value('circuit.w')
            + s.get_value('circuit.w') * s.get_value('circuit.i'),
        }


SYSTEM = 'memristor_oscillator'

system = MemristorOscillatorSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = system.prepare().simulate(horizon=np.arange(2001) * 0.1, observers=[observer])

# %%
# A chaotic attractor
# -------------------
# The trajectory should fill a band in the voltage-current plane instead of closing on a cycle, and the largest
# Lyapunov exponent of the flow should be positive.

settled = trajectory.times > 20
exponent = lyapunov(system, kind_params={'n_exponents': 1, 'until': 500.0, 'dt': 0.01}).exponents[0]
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(trajectory.get_values('circuit.v')[settled], trajectory.get_values('circuit.i')[settled], linewidth=0.5)
ax.set_xlabel('capacitor voltage v')
ax.set_ylabel('current i')
ax.set_title(f'Chaotic attractor, largest Lyapunov exponent {exponent:.3f}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the memristor circuit neither decays nor diverges.

check_system(MemristorOscillatorSystem())

run = MemristorOscillatorSystem().prepare().simulate(horizon=np.arange(2001) * 0.1)
voltage = run.get_values('circuit.v')
assert np.abs(voltage).max() < 10.0
assert np.ptp(voltage[-500:]) > 0.5
