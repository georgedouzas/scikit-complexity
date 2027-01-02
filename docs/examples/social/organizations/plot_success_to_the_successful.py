"""
# Success to the successful

Two competitors share a budget, and the more successful one gets more than its proportional share. Each share feeds
the stock that earns the next share, so two reinforcing loops push the competitors apart. The competitor that starts
larger ends with the whole budget, and the other one disappears.
"""

# %%
# The first competitor starts with 55 units of resources and the second with 45. The budget is 10 units a year and
# resources last 10 years, and the run lasts 100 years. The blueprint shows the two stocks
# in one time series view over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

ALLOCATION_TABLE = ((0.0, 0.2, 0.5, 0.8, 1.0), (0.0, 0.05, 0.5, 0.95, 1.0))


class ContestElement(Element):
    """Contest element."""

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[object, RealSet.closed_open(0, oo), Quantity('resources')] = 55.0,
        b: Annotated[object, RealSet.closed_open(0, oo), Quantity('resources')] = 45.0,
    ) -> None:
        super().__init__(label)
        self.a = a
        self.b = b


def _get_success(s: SimpleNamespace) -> Expression:
    """Return the past success of the first competitor, its fraction of all resources."""
    return s.a / (s.a + s.b)


def _get_allocation(s: SimpleNamespace) -> Expression:
    """Return the share of the budget the first competitor gets."""
    return series(_get_success(s), *ALLOCATION_TABLE)


class SuccessToTheSuccessfulSystem(BaseSystem):
    """Meadows' success to the successful trap.

    Two competitors share a budget by their past success. Each competitor holds a stock of resources that its share of
    the budget fills and that depreciates over its lifetime. The share of the first competitor is a table function of
    its success, its fraction of all resources, that gives more than a proportional share to the more successful one.
    The two reinforcing loops make the symmetric state unstable, so the competitor that starts larger ends with the
    whole budget and the other one disappears. The book gives the structure only, so the table and the constants are a
    documented choice.

    The system has the resources `contest.a` and `contest.b` in years, the flows `contest.allocation_a`,
    `contest.allocation_b`, `contest.depreciation_a`, and `contest.depreciation_b`. The observables of the system are
    `contest.success` and `contest.allocation`.

    Args:
        a:
            The initial resources of the first competitor.

        b:
            The initial resources of the second competitor.

        budget:
            The resources allocated per year.

        lifetime:
            The average lifetime of resources, in years.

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
        - Meadows 2008
    """

    _topics = ('system traps', 'competitive exclusion', 'stocks and flows', 'system dynamics', 'ode')
    _observables = (
        Observable('success', _get_success, element='contest'),
        Observable('allocation', _get_allocation, element='contest'),
    )

    def __init__(
        self,
        *,
        a: float = 55.0,
        b: float = 45.0,
        budget: float = 10.0,
        lifetime: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.a = a
        self.b = b
        self.budget = budget
        self.lifetime = lifetime

    def _check(self) -> None:
        """Raise an error for a negative budget or a lifetime that is not positive.

        Raises:
            ValidationError:
                The budget is negative or the lifetime is not positive, named in the message.
        """
        super()._check()
        if self.budget < 0:
            error_msg = f'The budget of the system {self.label!r} must not be negative, not {self.budget!r}.'
            raise ValidationError(error_msg)
        if self.lifetime <= 0:
            error_msg = f'The lifetime of the system {self.label!r} must be positive, not {self.lifetime!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_allocation_a(s: SimpleNamespace) -> Expression:
        """Return the share of the budget that flows to the first competitor."""
        return s.get_value('budget') * _get_allocation(s.get_value('contest'))

    @staticmethod
    def _get_allocation_b(s: SimpleNamespace) -> Expression:
        """Return the share of the budget that flows to the second competitor."""
        return s.get_value('budget') * (1 - _get_allocation(s.get_value('contest')))

    @staticmethod
    def _get_depreciation_a(s: SimpleNamespace) -> Expression:
        """Return the depreciation of the resources of the first competitor.

        The resources depreciate over their lifetime.
        """
        return s.get_value('contest.a') / s.get_value('lifetime')

    @staticmethod
    def _get_depreciation_b(s: SimpleNamespace) -> Expression:
        """Return the depreciation of the resources of the second competitor.

        The resources depreciate over their lifetime.
        """
        return s.get_value('contest.b') / s.get_value('lifetime')

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        allocation = Interaction(
            'allocation',
            constants={'budget': self.budget, 'lifetime': self.lifetime},
            laws=lambda s: [
                DynamicLaw(target={s.get_value('contest.a'): +1}, rate=self._get_allocation_a(s), label='allocation_a'),
                DynamicLaw(target={s.get_value('contest.b'): +1}, rate=self._get_allocation_b(s), label='allocation_b'),
                DynamicLaw(
                    target={s.get_value('contest.a'): -1},
                    rate=self._get_depreciation_a(s),
                    label='depreciation_a',
                ),
                DynamicLaw(
                    target={s.get_value('contest.b'): -1},
                    rate=self._get_depreciation_b(s),
                    label='depreciation_b',
                ),
            ],
        )
        return System(
            self.label,
            components=[ContestElement('contest', a=self.a, b=self.b), allocation],
        )


SYSTEM = 'success_to_the_successful'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/contest/a', '/contest/b'],
        name='stocks of both competitors',
        axis_x=rrb.TimeAxis(
            view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
        ),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = SuccessToTheSuccessfulSystem().prepare().simulate(horizon=np.arange(101.0), observers=[observer])

# %%
# The winner takes all
# --------------------
# The loop analysis finds three reinforcing loops, one through each competitor's allocation and one through both, and
# two balancing loops of depreciation. Starting runs from several splits of the same 100 units shows that the
# symmetric split is unstable, and whoever starts ahead wins.

polarities = loops(SuccessToTheSuccessfulSystem()).polarities
summary = ', '.join(f'{polarities.count(kind)} {kind}' for kind in ('reinforcing', 'balancing'))

times = np.asarray(trajectory.times)
fig, (stocks, splits) = plt.subplots(1, 2, figsize=(10, 4))
stocks.plot(times, trajectory.get_values('contest.a'), label='first competitor')
stocks.plot(times, trajectory.get_values('contest.b'), label='second competitor')
stocks.set_xlabel('years')
stocks.set_ylabel('resources')
stocks.set_title('The resources of the competitors')
stocks.legend()
for a in (30.0, 45.0, 49.0, 51.0, 55.0, 70.0):
    scenario = SuccessToTheSuccessfulSystem(a=a, b=100.0 - a).prepare().simulate(horizon=np.arange(101.0))
    splits.plot(times, scenario.get_values('contest.success'), label=f'a starts at {a:.0f}')
splits.set_xlabel('years')
splits.set_ylabel('share of the first competitor')
splits.set_title('The share of the first competitor')
splits.legend()
fig.suptitle(f'Feedback loops: {summary}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the initially larger competitor takes the whole budget,
# the budget is a constant of the allocation, and a lifetime out of its bounds is rejected.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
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


def _run_seeded(system, until, dt, observed=None):
    """Return the trajectory of a system run with a fixed random state.

    The observables are the standard observables of the system `observed`, or none without one.
    """
    observables = [] if observed is None else list(observed.observables)
    return _configured(system, random_state=0, observables=observables).prepare().simulate(_horizon(until, dt))


def _polarities(system):
    """Return the polarities of the feedback loops of a system at its initial state."""
    return sorted(loops(system).polarities)


check_system(SuccessToTheSuccessfulSystem())

for a, b in ((55.0, 45.0), (45.0, 55.0)):
    contest = _run_seeded(SuccessToTheSuccessfulSystem(a=a, b=b).prepare().system_, 100.0, 5.0)
    winner, loser = ('contest.a', 'contest.b') if a > b else ('contest.b', 'contest.a')
    assert contest.get_values(winner)[-1] > 99.0
    assert contest.get_values(loser)[-1] < 1.0
assert _polarities(SuccessToTheSuccessfulSystem().prepare().system_) == ['balancing'] * 2 + ['reinforcing'] * 3
assert SuccessToTheSuccessfulSystem().prepare().system_.get_params()['allocation__budget'] == 10.0
with expect_error(ValidationError, 'lifetime'):
    SuccessToTheSuccessfulSystem(lifetime=0.0).prepare()
