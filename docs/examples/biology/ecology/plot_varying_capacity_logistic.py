"""
# Logistic growth with a seasonal capacity

A population that grows logistically under a carrying capacity that rises and falls with the seasons forgets where
it started and settles on a cycle of one season. The cycle lags behind the capacity and swings less than it.
"""

# %%
# The example builds `VaryingCapacityLogisticSystem` and runs it from two populations, one far below and one far above
# the mean capacity of 100, for eight seasons. The observer saves every frame with the default blueprint, whose primary
# view is the time series of the population.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, pi, sin
from sage.sets.real_set import RealSet

from shared.biology.kinetics import CompartmentElement
from shared.biology.populations import GrowthInteraction, LogisticGrowthInteraction, PopulationElement
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class SeasonalLogisticGrowthInteraction(LogisticGrowthInteraction):
    """Logistic growth under a carrying capacity that varies periodically.

    The capacity is `K(t) = K (1 + amplitude sin(2 pi t / T))`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population.

        r:
            The per capita growth rate at low density.

        K:
            The mean carrying capacity.

        amplitude:
            The relative amplitude of the variation of the capacity, below 1.

        period:
            The period `T` of the variation.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.open(0, oo)] = 100.0,
        amplitude: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        period: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, target=target, r=r, K=K)
        self.amplitude = amplitude
        self.period = period

    def _get_capacity(self, namespace: SimpleNamespace) -> Expression:
        """Return the capacity at the time of the namespace.

        It is `K (1 + amplitude sin(2 pi t / T))`.

        Args:
            namespace:
                The namespace of the symbols the rate can use.

        Returns:
            capacity:
                The carrying capacity at the time `t`.
        """
        s = namespace
        capacity: Expression = s.K * (1 + s.amplitude * sin(2 * pi * s.t / s.period))
        return capacity


class VaryingCapacityLogisticSystem(BaseSystem):
    """Logistic growth under a seasonal carrying capacity.

    It settles on a cycle of the season's period.

    Whatever its initial size, the population tends to a unique periodic solution, which lags behind the capacity and
    varies less than it. The system has the population `population`.

    Args:
        n:
            The initial size.

        r:
            The intrinsic growth rate.

        K:
            The mean carrying capacity.

        amplitude:
            The relative amplitude of the seasonal variation of the capacity, below 1.

        period:
            The period of the seasons.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Coleman 1979
        - Trzaska 2023
    """

    _topics = ('population', 'ode', 'forcing', 'periodic')

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 2.0,
        K: float = 100.0,
        amplitude: float = 0.5,
        period: float = 1.0,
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
        self.n = n
        self.r = r
        self.K = K
        self.amplitude = amplitude
        self.period = period

    def _build_system(self) -> System:
        """Return the system of logistic growth under a seasonal carrying capacity."""
        return System(
            self.label,
            elements=[PopulationElement('population', x=self.n)],
            interactions=[
                SeasonalLogisticGrowthInteraction(
                    'growth',
                    target='population',
                    r=self.r,
                    K=self.K,
                    amplitude=self.amplitude,
                    period=self.period,
                ),
            ],
        )


SYSTEM = 'varying_capacity_logistic'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    VaryingCapacityLogisticSystem(n=5.0).prepare().simulate(observers=[observer], horizon=np.arange(161) * 0.05)
)

# %%
# A unique periodic solution
# --------------------------
# The capacity is `K (1 + amplitude sin(2 π t / period))`. Started from 5 or from 180, the population should converge
# to the same cycle, which peaks after the capacity and stays inside its range.

low = trajectory
high = VaryingCapacityLogisticSystem(n=180.0).prepare().simulate(horizon=np.arange(161) * 0.05)
capacity = 100.0 * (1 + 0.5 * np.sin(2 * np.pi * low.times))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(low.times, capacity, color='grey', linestyle=':', label='carrying capacity')
ax.plot(low.times, low.get_values('population.x'), label='started at 5')
ax.plot(high.times, high.get_values('population.x'), '--', label='started at 180')
ax.set_xlabel('time (seasons)')
ax.set_ylabel('population')
ax.set_title('Both start points converge to one lagging cycle')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the population settles on a cycle of the season, and every
# form of the growth of populations follows its closed solution.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


N0 = 2.0


K = 100.0


class BiomassElement(Element):
    """Biomass `x` of a population."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.x = x


def _run(until=10.0, dt=0.05, **arguments):
    """Return the times and the population of one compartment that grows by the given arguments."""
    system = System(
        elements=[CompartmentElement('population', x=N0)],
        interactions=[GrowthInteraction('growth', target='population', **arguments)],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(trajectory.times), np.asarray(trajectory.get_values('population.x'))


def _bertalanffy(t, r, p):
    """Return the closed solution of von Bertalanffy's growth towards `K`, linear in `n ** (1 - p)`."""
    limit = K ** (1 - p)
    return (limit - (limit - N0 ** (1 - p)) * np.exp(-(1 - p) * r * K ** (p - 1) * t)) ** (1 / (1 - p))


check_system(VaryingCapacityLogisticSystem(n=5.0))

# Check that logistic growth under a periodic capacity settles on a cycle of the same period.
trajectory = _run_until(VaryingCapacityLogisticSystem(), 20, dt=0.05)
population = trajectory.get_values('population.x')
np.testing.assert_allclose(population[-1], population[-21], rtol=0.001, atol=0.0)
assert population[-20:].max() - population[-20:].min() > 10

# Check that every form of growth follows its closed solution.
for arguments, solution in [
    ({'form': 'exponential', 'r': 0.3}, lambda t: N0 * np.exp(0.3 * t)),
    ({'form': 'exponential', 'r': -0.3}, lambda t: N0 * np.exp(-0.3 * t)),
    ({'form': 'logistic', 'r': 1.0, 'K': K}, lambda t: K / (1 + (K / N0 - 1) * np.exp(-t))),
    (
        {'form': 'logistic', 'r': 1.0, 'K': K, 'p': 2.0},
        lambda t: K / (1 + ((K / N0) ** 2 - 1) * np.exp(-2 * t)) ** 0.5,
    ),
    ({'form': 'gompertz', 'r': 0.5, 'K': K}, lambda t: K * np.exp(np.log(N0 / K) * np.exp(-0.5 * t))),
    ({'form': 'power', 'r': 0.5, 'p': 0.5}, lambda t: (N0**0.5 + 0.5 * 0.5 * t) ** 2),
    ({'form': 'bertalanffy', 'r': 2.0, 'K': K, 'p': 2 / 3}, lambda t: _bertalanffy(t, 2.0, 2 / 3)),
]:
    times, population = _run(**arguments)
    np.testing.assert_allclose(population, solution(times), rtol=1e-4)

# Check that logistic growth from 1 approaches the capacity 100, and grows fastest at 50.
system = System(
    elements=[CompartmentElement('population', x=1.0)],
    interactions=[GrowthInteraction('growth', target='population', r=1.0, K=100.0, form='logistic')],
)
trajectory = system.prepare().simulate(horizon=_horizon(20, 0.01))
population = np.asarray(trajectory.get_values('population.x'))
np.testing.assert_allclose(population[-1], 100.0, rtol=1e-06, atol=0.0)
inflection = population[np.argmax(np.diff(population))]
np.testing.assert_allclose(inflection, 50.0, rtol=0.01, atol=0.0)

# Check that a proportional harvest `h` lowers the logistic equilibrium to `K (1 - h / r)`.
_, population = _run(until=60.0, form='logistic', r=1.0, K=K, h=0.25)
np.testing.assert_allclose(population[-1], K * 0.75, rtol=1e-06, atol=0.0)

# Check that a delayed logistic grows exponentially at `r (1 - n0 / K)` within its first delay.
times, population = _run(until=2.0, dt=0.01, form='logistic', r=1.0, K=K, tau=2.0)
np.testing.assert_allclose(population, N0 * np.exp((1 - N0 / K) * times), rtol=1e-4)

# Check that a delayed logistic with `r tau` above `pi / 2` oscillates around the capacity.
times, population = _run(until=200.0, dt=0.05, form='logistic', r=1.0, K=K, tau=2.0)
late = population[times > 150]
assert late.min() < 0.5 * K < 1.5 * K < late.max()

# Check that growth changes the state its argument names.
system = System(
    elements=[BiomassElement('cells', x=1.0)],
    interactions=[GrowthInteraction('growth', target='cells', r=0.5, state='x')],
)
trajectory = system.prepare().simulate(horizon=np.arange(3.0))
np.testing.assert_allclose(trajectory.get_values('cells.x')[-1], np.exp(1.0), rtol=0.0001, atol=0.0)

# Check that growth rejects an unknown form, a bad state, a delay without limit, and a Bertalanffy exponent 1.
for arguments, message in [
    ({'form': 'richards'}, 'has the form'),
    ({'state': '1n'}, 'not a name of a state'),
    ({'form': 'power', 'tau': 1.0}, 'has no limiting factor'),
    ({'form': 'bertalanffy', 'p': 1.0}, 'exponent 1'),
]:
    with expect_error(ValidationError, message):
        GrowthInteraction('growth', target='population', **arguments).prepare()
assert '\nReferences:\n' in str(VaryingCapacityLogisticSystem.__doc__)
