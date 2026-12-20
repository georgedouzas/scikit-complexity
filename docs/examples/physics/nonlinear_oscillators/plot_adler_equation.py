"""
# Adler equation

An oscillator weakly driven at a slightly different frequency locks to the drive: the phase difference stops at a fixed
value when the detuning is smaller than the coupling, and slips by full turns at a steady rate when it is larger.
"""

# %%
# The detuning `Δω = 0.5` is half the coupling `ε = 1`, so the phase difference starts at 0 and settles at the locked
# value. The default blueprint shows the phase difference as a time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import sin

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class AdlerInteraction(Interaction):
    """Adler dynamics `phi' = detuning + epsilon sin(phi)` of the phase difference of an oscillator and its drive.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the phase difference, whose value is `phi`.

        detuning:
            The frequency difference `Δω`.

        epsilon:
            The strength of the coupling.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, detuning: float = 0.5, epsilon: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.detuning = detuning
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phase difference.

        Args:
            context:
                The namespace of the phase difference, the time `t`, and the parameters.
        """
        super()._prepare(context)
        phi = context.target.phi
        self.laws_ = [RateLaw(phi.diff(context.t), context.detuning + context.epsilon * sin(phi))]


class AdlerEquationSystem(BaseSystem):
    """The Adler equation `Δφ' = Δω + ε sin Δφ`.

    The equation is that of the phase difference of an oscillator and its drive.

    The phase difference locks at a fixed point when `|Δω| < ε`, inside the Arnold tongue. Outside it, the phase slips
    by `2π` every `2π / sqrt(Δω² - ε²)`. The system has the phase difference `difference.phi`.

    Args:
        phi:
            The initial phase difference.

        detuning:
            The frequency difference `Δω`.

        epsilon:
            The strength of the coupling.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Adler 1946
        - Datseris and Parlitz 2022
    """

    _topics = ('synchronization', 'ode', 'phase', 'oscillation')

    def __init__(
        self,
        *,
        phi: float = 0.0,
        detuning: float = 0.5,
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
        self.phi = phi
        self.detuning = detuning
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the system of the phase difference of an oscillator and its drive."""
        difference = Element('difference', values={'phi': self.phi})
        locking = AdlerInteraction('locking', target='difference', detuning=self.detuning, epsilon=self.epsilon)
        return System(self.label, elements=[difference], interactions=[locking])


SYSTEM = 'adler_equation'

system = AdlerEquationSystem(phi=0.0, detuning=0.5, epsilon=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Locking and phase slips
# -----------------------
# For `|Δω| < ε` the phase difference should lock, so its mean rate of change is zero. Above the locking threshold it
# drifts at the mean rate `sqrt(Δω^2 - ε^2)`, the square-root law of the saddle-node on a circle. The measured
# rates over a sweep of the detuning should follow that curve.

detunings = np.linspace(0.0, 3.0, 25)
rates = []
for detuning in detunings:
    run = (
        AdlerEquationSystem(phi=0.0, detuning=detuning, epsilon=1.0).prepare().simulate(horizon=np.arange(8001) * 0.05)
    )
    phase = np.unwrap(np.ravel(run.get_values('difference.phi')))
    times = np.asarray(run.times)
    half = times > 200
    rates.append(np.polyfit(times[half], phase[half], 1)[0])
grid = np.linspace(0.0, 3.0, 300)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, np.sqrt(np.clip(grid**2 - 1, 0, None)), color='black', label='sqrt(Δω² - ε²)')
ax.plot(detunings, rates, 'o', label='simulated')
ax.axvspan(0, 1, color='grey', alpha=0.2, label='locked')
ax.set_xlabel('detuning Δω')
ax.set_ylabel('mean rate of the phase difference')
ax.set_title('Phase locking below ε = 1')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the phase difference locks for `|Δω| < ε` and slips
# with the period `2π / sqrt(Δω² - ε²)` beyond.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(AdlerEquationSystem(phi=0.0, detuning=0.5, epsilon=1.0))
for detuning in (0.5, 1.5):
    adler = _run(AdlerEquationSystem(detuning=detuning), 60.0, 0.05)
    phi = _series(adler, 'difference.phi')[0]
    if detuning < 1:
        assert abs(math.sin(phi[-1]) + detuning) <= 1e-6
        continue
    slips = np.interp(2 * math.pi * np.arange(1, 8), phi - phi[0], adler.times)
    assert math.isclose(np.diff(slips).mean(), 2 * math.pi / math.sqrt(detuning**2 - 1), rel_tol=1e-3)
