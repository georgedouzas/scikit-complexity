"""
# Hasselmann's stochastic climate

Fast, white weather noise drives a slow ocean that forgets it only gradually: the temperature anomaly wanders as red
noise, with long excursions above and below zero instead of the rapid flicker of the weather.
"""

# %%
# The example builds `HasselmannSystem` with the damping `lam = 0.5` and the noise amplitude `sigma = 0.3`, and
# is integrated with the Euler-Maruyama scheme. The default blueprint shows the anomaly in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import correlation, distribution
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

HASSELMANN_SOLVER = SDESolver(dt=0.01)


class ClimateAnomalyElement(Element):
    """Slow temperature anomaly of Hasselmann's stochastic climate.

    The feedback of `HasselmannSystem` damps the anomaly and weather noise drives it.

    Args:
        label:
            The label of the anomaly.

        T:
            The initial temperature anomaly.
    """

    def __init__(self, label: str, *, T: float = 0.0) -> None:
        super().__init__(label)
        self.T = T


class ClimateFeedbackInteraction(Interaction):
    """Feedback that damps a temperature anomaly under weather noise.

    The anomaly `T` of the target follows `dT = -lam T dt + sigma dW`, the relaxation to zero over the time `1 / lam`
    with white weather noise of amplitude `sigma`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the anomaly.

        lam:
            The feedback rate that damps the anomaly.

        sigma:
            The amplitude of the weather noise.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        lam: Annotated[float, RealSet.open(0, oo)] = 0.5,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.lam = lam
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of the anomaly and its weather noise.

        Args:
            context:
                The namespace of the anomaly, the time `t`, and the parameters.
        """
        super()._prepare(context)
        T = context.target.T
        self.laws_ = [
            DynamicLaw(target=T.diff(context.t), rate=(0.0 - T) / (1 / context.lam)),
            DynamicLaw(target=T, noise=context.sigma),
        ]


class HasselmannSystem(BaseSystem):
    """Hasselmann's stochastic climate.

    Fast weather noise drives a slow, damped temperature anomaly.

    The anomaly follows `dT = -lam T dt + sigma dW`, an Ornstein-Uhlenbeck process whose red spectrum integrates white
    weather noise, with the stationary variance `sigma^2 / (2 lam)`. The system runs with `SDESolver(dt=0.01)`
    and has the anomaly `ocean.T`.

    Args:
        T:
            The initial temperature anomaly.

        lam:
            The feedback rate that damps the anomaly.

        sigma:
            The amplitude of the weather noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Hasselmann 1976
        - Ghil and Lucarini 2020
    """

    _topics = ('sde', 'Ornstein-Uhlenbeck', 'red noise', 'stochastic climate')

    def __init__(
        self,
        *,
        T: float = 0.0,
        lam: float = 0.5,
        sigma: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = HASSELMANN_SOLVER,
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
        self.T = T
        self.lam = lam
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of the anomaly damped by its feedback under weather noise."""
        return System(
            self.label,
            elements=[ClimateAnomalyElement('ocean', T=self.T)],
            interactions=[ClimateFeedbackInteraction('feedback', target='ocean', lam=self.lam, sigma=self.sigma)],
        )


SYSTEM = 'hasselmann'

system = HasselmannSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.1, observers=[observer])

# %%
# The Ornstein-Uhlenbeck statistics
# ---------------------------------
# The anomaly is an Ornstein-Uhlenbeck process, so in a long run its autocorrelation should decay as `exp(-lam t)` and
# its values should follow a normal distribution of variance `sigma^2 / (2 lam)`.

lam, sigma = 0.5, 0.3
run = HasselmannSystem(random_state=1).prepare().simulate(horizon=np.arange(20001) * 0.1)
anomaly = run.get_values('ocean.T')[100:]
lags = np.arange(80) * 0.1
histogram = distribution(anomaly, kind='histogram', kind_params={'bins': 40})
edges, density = histogram.edges, histogram.density
variance = sigma**2 / (2 * lam)
grid = np.linspace(edges[0], edges[-1], 200)
fig, (memory, distribution_axes) = plt.subplots(1, 2, figsize=(10, 4))
autocorrelation = correlation(anomaly, kind_params={'max_lag': 79}).correlation[0]
memory.plot(lags, autocorrelation, label='simulation')
memory.plot(lags, np.exp(-lam * lags), color='black', linestyle='--', label='exp(-lam t)')
memory.set_xlabel('lag')
memory.set_ylabel('autocorrelation')
memory.set_title('The ocean forgets on the time 1 / lam')
memory.legend()
distribution_axes.stairs(density, edges, fill=True, alpha=0.5, label='simulation')
distribution_axes.plot(grid, np.exp(-(grid**2) / (2 * variance)) / np.sqrt(2 * np.pi * variance), color='black')
distribution_axes.set_xlabel('temperature anomaly T')
distribution_axes.set_ylabel('probability density')
distribution_axes.set_title('Stationary variance sigma^2 / (2 lam)')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the stochastic climate fluctuates with the variance
# `sigma**2 / (2 lam)`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(HasselmannSystem(random_state=0))
solver = HasselmannSystem().prepare().system_.solver
anomaly = _run_default(HasselmannSystem(lam=1.0, sigma=0.5), until=400.0, dt=0.5, solver=solver)
anomaly = anomaly.get_values('ocean.T')[20:]
assert abs(anomaly.var() - 0.125) < 0.04
assert abs(anomaly.mean()) < 0.1
