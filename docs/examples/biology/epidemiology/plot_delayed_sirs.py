"""
# Delayed SIRS in two cities

A disease with a fixed infectious period and a fixed period of immunity breaks out again and again: each outbreak burns
through the susceptibles, the immune protect the city for a while, and when their immunity ends the next outbreak
comes. A few visitors between two cities lock their outbreaks, here out of phase: the cities take turns.
"""

# %%
# The example builds `DelayedSIRSSystem` with the infection starting in the first city and six steps of immunity. The
# blueprint shows the infected fraction of each city in one time series view over the last 60 steps.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

MAX_RECOVERY = 12


class EpidemicCenterElement(Element):
    """City in a discrete-time SIRS epidemic.

    An infection lasts one step and immunity `recovery` steps, a parameter of the visits that update the city.

    The state keeps the infected fractions of the last 12 steps, so the recovery time is at most 12.

    Args:
        label:
            The label of the center.

        x:
            The initial fraction of infected individuals.

        values:
            Further values by name, such as the past fractions `'x[-1]'` that the immunity reads, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x


class DelayedSIRSSystem(BaseSystem):
    """Two cities with recurrent outbreaks of a disease.

    The disease has fixed infection and immunity periods.

    With one infected step and `recovery` immune steps, each city follows `x' = a x (1 - x - x(t-1) - ... -
    x(t-recovery))`, which reduces to the logistic map without immunity. Outbreaks recur like relaxation oscillations,
    and the visits of a fraction `e` of the infected couple the two cities, whose outbreaks lock in or out of phase. The
    system has the centers `first` and `second`.

    Args:
        first:
            The initial infected fraction of the first city.

        second:
            The initial infected fraction of the second city.

        a:
            The rate of transmission per contact.

        recovery:
            The number of steps a recovered individual stays immune, at most 12.

        e:
            The fraction of the infected who visit the other city.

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
        - Gros 2015
        - He and Stone 2003
    """

    _topics = ('compartments', 'discrete map', 'delay', 'synchronization', 'relaxation oscillation')

    def __init__(
        self,
        *,
        first: float = 0.01,
        second: float = 0.0,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        recovery: Annotated[int, RealSet.closed(0, MAX_RECOVERY)] = 6,
        e: Annotated[float, RealSet.closed(0, 1)] = 0.005,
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
        self.first = first
        self.second = second
        self.a = a
        self.recovery = recovery
        self.e = e

    @staticmethod
    def _get_infected_or_immune(s: SimpleNamespace) -> Expression:
        """Return the fraction of the target center that cannot be infected.

        The fraction is the one infected now or in the last `recovery` steps.
        """
        center = s.target
        past = sum(where(step <= s.recovery, center.x(t=s.t - step), 0) for step in range(1, MAX_RECOVERY + 1))
        return center.x + past

    def _get_next_infected(self, s: SimpleNamespace) -> list[BaseLaw]:
        """Return the update `a (x + e y) s` of the infected fraction of a center.

        The center is visited by the infected of another one.

        The center is the target, `y` and `e` are the infected fraction of the other center and the fraction of them who
        visit, and `s = 1 - x - x(t - 1) - ... - x(t - recovery)` is the susceptible fraction of the center.
        """
        home, away = s.target, s.other
        infected = s.a * (home.x + s.e * away.x) * (1 - self._get_infected_or_immune(s))
        return [UpdateLaw(home.x, infected)]

    def _build_system(self) -> System:
        """Return the system of two cities."""
        past = {f'x[-{step}]': 0.0 for step in range(1, MAX_RECOVERY + 1)}
        params = {'a': self.a, 'recovery': self.recovery, 'e': self.e}
        return System(
            self.label,
            elements=[
                EpidemicCenterElement('first', x=self.first, values=past),
                EpidemicCenterElement('second', x=self.second, values=past),
            ],
            interactions=[
                Interaction(
                    'visits_first',
                    roles={'target': 'first', 'other': 'second'},
                    laws=self._get_next_infected,
                    params=params,
                ),
                Interaction(
                    'visits_second',
                    roles={'target': 'second', 'other': 'first'},
                    laws=self._get_next_infected,
                    params=params,
                ),
            ],
        )


SYSTEM = 'delayed_sirs'

last_steps = rrb.TimeRange(
    start=rrb.TimeRangeBoundary.cursor_relative(seconds=-60),
    end=rrb.TimeRangeBoundary.cursor_relative(),
)
cities = rrb.TimeSeriesView(
    origin='/',
    contents=['/first/x', '/second/x'],
    name='infected fraction',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    axis_x=rrb.TimeAxis(view_range=last_steps),
)
blueprint = rrb.Blueprint(
    cities,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    DelayedSIRSSystem(first=0.01, second=0.0, recovery=6, e=0.005)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Recurrent and locked outbreaks
# ------------------------------
# The outbreaks should recur with a fixed period longer than `recovery + 1` steps, the time to clear the infection and
# lose the immunity. The second city catches the disease from the visitors and its outbreaks should lock to those of
# the first half a period apart, so the two series are anticorrelated at zero lag and correlated at half a period.

first, second = trajectory.get_values('first.x'), trajectory.get_values('second.x')
late = trajectory.times > 100
lags = np.arange(-12, 13)
correlation = [np.corrcoef(first[late], np.roll(second, lag)[late])[0, 1] for lag in lags]
fig, (series, cross) = plt.subplots(1, 2, figsize=(11, 4))
series.plot(trajectory.times, first, label='first city')
series.plot(trajectory.times, second, label='second city')
series.set_xlim(100, 200)
series.set_xlabel('step')
series.set_ylabel('infected fraction')
series.set_title('Recurrent outbreaks, the cities take turns')
series.legend()
cross.bar(lags, correlation)
cross.set_xlabel('lag of the second city (steps)')
cross.set_ylabel('correlation')
cross.set_title(
    f'Correlation {correlation[12]:.2f} at lag 0, {max(correlation):.2f} at lag {lags[np.argmax(correlation)]}',
)
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, without immunity and visits it is the logistic map, and
# outbreaks recur in the first city and spread to the second.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(DelayedSIRSSystem(first=0.01, second=0.0, recovery=6, e=0.005))
run = _run_until(DelayedSIRSSystem(first=0.1, second=0.0, a=2.5, recovery=0, e=0.0), 60, dt=1)
assert abs(run.get_values('first.x')[-1] - (1 - 1 / 2.5)) <= 1e-6 * (1 - 1 / 2.5)
assert run.get_values('second.x')[-1] == 0
run = _run_until(DelayedSIRSSystem(), 200, dt=1)
first = run.get_values('first.x')
assert run.get_values('second.x').max() > 0.1
assert np.sum((first[1:-1] > first[:-2]) & (first[1:-1] > first[2:]) & (first[1:-1] > 0.1)) >= 3
assert '\nReferences:\n' in str(DelayedSIRSSystem.__doc__)
