"""
# Winfree

Oscillators that send pulses and respond to the pulses of all the others lock to one common frequency at moderate
coupling, and at strong coupling the response wins over the drive and every oscillator stops: oscillator death.
"""

# %%
# Fifty oscillators with frequencies spread evenly over `[0.9, 1.1]` start at random phases with the coupling
# `K = 0.5`. The blueprint puts the order parameter first, rising to a steady value as the phases lock, with the phases
# in a second view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import cos, sin

from shared.checks import check_system
from shared.physics.oscillators import order_parameter
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role, check_random_state


class WinfreeMeanFieldInteraction(Interaction):
    """Winfree dynamics `theta_i' = omega_i + K mean_j P(theta_j) R(theta_i)`.

    The mean runs over every member `j` of the group.

    The phases turn at the natural frequencies `omega` of the members, and the influence `P(theta) = 1 + cos(theta)`
    that an oscillator sends and the sensitivity `R(theta) = -sin(theta)` with which it responds make every
    oscillator respond to the mean influence of the group, as crickets that chirp or cells of a heart that beat.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators, with the phases `theta`.

        K:
            The coupling strength.

        omega:
            The natural frequency of every oscillator, or one number for all.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: float = 1.0,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        oscillator = context.get_value(self.target)
        theta = oscillator.theta
        response = reduction(context.get_value('K') * (1 + cos(oscillator.other.theta)) * -sin(theta)) / reduction(
            1,
            kind='count',
        )
        self.laws_ = [
            DynamicLaw(target=theta.diff(context.get_value('time')), rate=context.get_value('omega') + response),
        ]


class WinfreeSystem(BaseSystem):
    """The Winfree system.

    The system follows `theta_i' = omega_i + (K / N) sum_j P(theta_j) R(theta_i)`, with the sum over all `j`.

    The influence `P(theta) = 1 + cos(theta)` and the sensitivity `R(theta) = -sin(theta)` make every oscillator respond
    to the mean influence of the population, which every oscillator reads as a group mean. The natural frequencies are
    spread evenly over `[1 - spread, 1 + spread]`. Weak coupling leaves the oscillators incoherent, moderate coupling
    locks them to one frequency, and strong coupling stops them, which is oscillator death. The system has the phases
    `oscillators.theta` and the order parameter `order`.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        spread:
            The half width of the interval of natural frequencies around 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Winfree 1967
        - Ariaratnam and Strogatz 2001
        - Bick et al. 2020
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'oscillator death')

    def __init__(
        self,
        *,
        n_oscillators: int = 50,
        K: float = 0.5,
        spread: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(order_parameter('order', 'oscillators')),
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
        self.n_oscillators = n_oscillators
        self.K = K
        self.spread = spread

    def _build_system(self) -> System:
        """Return the system of Winfree oscillators."""
        theta = check_random_state(self.random_state).uniform(0, 2 * np.pi, self.n_oscillators)
        omega = np.linspace(1 - self.spread, 1 + self.spread, self.n_oscillators)
        return System(
            self.label,
            components=[
                Element('oscillators', states={'theta': theta}, constants={'n_members': self.n_oscillators}),
                WinfreeMeanFieldInteraction('coupling', target='oscillators', K=self.K, omega=omega),
            ],
        )


SYSTEM = 'winfree'

system = WinfreeSystem(n_oscillators=50, K=0.5, spread=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.25, observers=[observer])

# %%
# Incoherence, locking, and death
# -------------------------------
# Over a sweep of the coupling, the spread of the mean frequencies of the oscillators should vanish once they lock,
# and at strong coupling the mean frequency itself should drop to zero as the oscillators stop, Ariaratnam and
# Strogatz's oscillator death.

couplings = np.linspace(0.0, 1.5, 31)
means, spreads = [], []
for coupling in couplings:
    system_system = WinfreeSystem(n_oscillators=50, K=coupling, spread=0.1, random_state=0)
    run = system_system.prepare().simulate(horizon=np.arange(801) * 0.25)
    times, phases = np.asarray(run.times), np.asarray(run.get_values('oscillators.theta'))
    late = times >= 100
    frequencies = (phases[late][-1] - phases[late][0]) / (times[late][-1] - times[late][0])
    means.append(frequencies.mean())
    spreads.append(frequencies.std())
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(couplings, means, 'o-', label='mean frequency')
ax.plot(couplings, spreads, 's-', label='spread of the frequencies')
ax.set_xlabel('coupling K')
ax.set_ylabel('frequency')
ax.set_title('Winfree system: locking, then oscillator death')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its drift is the response to the mean influence, and
# strong coupling stops the oscillators while weak coupling lets them turn.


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


def _random_drift(system):
    """Return the problem, the phases at a random state, and the drift of a phase system there."""
    problem = system.prepare().system_._problem
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(3).uniform(0, 2 * math.pi, state.size)
    return problem, state, problem.drift(0.0, state, problem.initial_constants)


check_system(WinfreeSystem(n_oscillators=50, K=0.5, spread=0.1, random_state=0))
built = WinfreeSystem(n_oscillators=50).prepare().system_
assert len(built.components[1:2]) == 1
assert built.components[1].along is None
problem, phases, rates = _random_drift(built)
omega = problem.constants.read(problem.initial_constants, 'coupling.omega')
np.testing.assert_allclose(rates, omega - np.sin(phases) * 0.5 / 50 * (1 + np.cos(phases)).sum(), atol=1e-12)
for K, dead in ((2.0, True), (0.1, False)):
    run = _run(WinfreeSystem(n_oscillators=20, K=K, random_state=0), 60.0, 1.0, solver=ScipyODESolver())
    phases = _series(run, 'oscillators.theta')[0]
    speed = np.abs(phases[-1] - phases[-2]).mean()
    assert (speed < 1e-3) == dead
    assert (speed > 0.5) == (not dead)
