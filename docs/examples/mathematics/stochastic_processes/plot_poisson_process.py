"""
# Poisson process

Six counters grow by one at independent, exponentially distributed waiting times: staircases with steps at random
times, each rising on average by the rate per unit time, and drifting apart as the square root of time.
"""

# %%
# The counters have rate 1 and run for 50 time units. The default blueprint shows the six counts as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN
from scipy import stats

from shared.checks import check_system
from skcomplex.analysis import distribution
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class PoissonCounterElement(Element):
    """Counters of the events of Poisson processes, one count per process.

    Args:
        label:
            The label of the counters.

        count:
            The initial number of events, one per counter or shared.

        n_members:
            The number of counters, or `None` for one.
    """

    def __init__(self, label: str, *, count: Annotated[float, NN] = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.count = count


class PoissonEventsInteraction(Interaction):
    """The events of a Poisson process, which add one to a count at the rate `rate`.

    Args:
        label:
            The label of the interaction.

        target:
            The counters whose counts the events add to.

        rate:
            The rate of the events.
    """

    def __init__(self, label: str, *, target: Role = 'counters', rate: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the event that adds one to the count as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('rate'),
                        'change': {context.get_value(f'{self.target}.count'): 1},
                    },
                },
            ),
        ]


class PoissonProcessSystem(BaseSystem):
    """Independent Poisson processes.

    The counters grow by one at exponentially distributed waiting times.

    The system has the counts `counters.count`.

    Args:
        n_processes:
            The number of independent counters.

        rate:
            The rate of events of a counter.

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
        - Thurner et al. 2018
    """

    _topics = ('counting process', 'jump process', 'waiting times')

    def __init__(
        self,
        *,
        n_processes: int = 20,
        rate: float = 1.0,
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
        self.n_processes = n_processes
        self.rate = rate

    def _build_system(self) -> System:
        """Return the system of the counters and their events."""
        return System(
            self.label,
            components=[
                PoissonCounterElement('counters', n_members=self.n_processes),
                PoissonEventsInteraction('events', target='counters', rate=self.rate),
            ],
        )


SYSTEM = 'poisson_process'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    PoissonProcessSystem(n_processes=6, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(251) * 0.2, observers=[observer])
)

# %%
# Poisson counts
# --------------
# Over 2000 counters the count at time `t` should follow the Poisson distribution of mean `rate t`, so its Fano factor,
# the variance over the mean, should be 1 at every time, within the few percent of sampling
# error of 2000 counters, the signature of independent events.

counts = PoissonProcessSystem(n_processes=2000, random_state=1).prepare().simulate(horizon=np.arange(51))
values = counts.get_values('counters.count')
fig, (distribution_axes, fano) = plt.subplots(1, 2, figsize=(11, 4))
grid = np.arange(25, 80)
distribution_axes.hist(values[-1], bins=np.arange(24.5, 80.5), density=True, label='simulated, t = 50')
distribution_axes.plot(grid, stats.poisson.pmf(grid, 50), 'k.-', label='Poisson, mean 50')
distribution_axes.set_xlabel('count')
distribution_axes.set_ylabel('probability')
distribution_axes.set_title('Counts at t = 50')
distribution_axes.legend()
fano.plot(counts.times[1:], distribution(values[1:].T, kind='dispersion-index').index)
fano.axhline(1, color='black', linestyle=':')
fano.set_ylim(0.5, 1.5)
fano.set_xlabel('time')
fano.set_ylabel('Fano factor')
fano.set_title('Variance equals the mean')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Poisson counts average and vary as `rate t` and repeat
# for a seed.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(PoissonProcessSystem(n_processes=6, random_state=0))

# Check that Poisson counts average and vary as `rate t`.
counts = _run(PoissonProcessSystem(n_processes=500, rate=2.0), 20).get_values('counters.count')[-1]
np.testing.assert_allclose(counts.mean(), 40, rtol=0.05, atol=0.0)
np.testing.assert_allclose(counts.var(), 40, rtol=0.2, atol=0.0)

# Check that seeded runs repeat and unseeded runs differ.
counts = PoissonProcessSystem(random_state=0).prepare().simulate(30.0).get_values('counters.count')
np.testing.assert_array_equal(
    counts,
    PoissonProcessSystem(random_state=0).prepare().simulate(30.0).get_values('counters.count'),
)
assert not np.array_equal(
    counts,
    PoissonProcessSystem(random_state=None).prepare().simulate(30.0).get_values('counters.count'),
)
