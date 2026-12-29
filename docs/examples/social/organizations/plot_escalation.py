"""
# Escalation

Two parties each want to hold 10% more than the other. Each one sees the other's stock after a perception delay and
builds up to its target over an adjustment time. The loop through both stocks is reinforcing, so both stocks grow
exponentially, an arms race.
"""

# %%
# The parties start with 10 and 10.5 units, and the run lasts 100 years. The blueprint shows the two stocks in one
# time series view over the whole run.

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
from skcomplex.components.laws.utils import distributed_delay, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


class ArmsRaceElement(Element):
    """Arms race element."""

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[object, RealSet.closed_open(0, oo), Quantity('arms')] = 10.0,
        b: Annotated[object, RealSet.closed_open(0, oo), Quantity('arms')] = 10.5,
    ) -> None:
        super().__init__(label)
        self.a = a
        self.b = b


def _get_desired_a(race: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the stock the first party desires.

    It is the margin of `rates` above its view of the second's, delayed by the perception delay of `rates`.
    """
    return (1 + rates.margin) * distributed_delay(race.b, conserved=False, time=rates.perception_delay)


def _get_desired_b(race: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the stock the second party desires.

    It is the margin of `rates` above its view of the first's, delayed by the perception delay of `rates`.
    """
    return (1 + rates.margin) * distributed_delay(race.a, conserved=False, time=rates.perception_delay)


def _observe_desired_a(s: SimpleNamespace) -> Expression:
    """Return the stock the first party of the namespace of the system desires, with the constants of the build."""
    return _get_desired_a(s.race, s.build)


def _observe_desired_b(s: SimpleNamespace) -> Expression:
    """Return the stock the second party of the namespace of the system desires, with the constants of the build."""
    return _get_desired_b(s.race, s.build)


class EscalationSystem(BaseSystem):
    """Meadows' escalation trap.

    Two parties each want to exceed the other's stock by a margin. Each party sees the stock of the other through an
    information smoothing over the perception delay, wants to hold `1 + margin` times that stock, and builds up the gap
    over the adjustment time. The loop through both stocks is reinforcing, so both stocks grow exponentially at the rate
    `r` that solves `r * adjustment_time = (1 + margin) / (1 + r * perception_delay) - 1`. The book gives the structure
    only, so the constants are a documented choice.

    The system has the stocks `race.a` and `race.b` in years, and the flows `race.build_a` and `race.build_b`. The
    observables of the system are `race.desired_a` and `race.desired_b`.

    Args:
        a:
            The initial stock of the first party.

        b:
            The initial stock of the second party.

        margin:
            The fraction by which each party wants to exceed the other.

        adjustment_time:
            The time over which a party closes the gap to its desired stock.

        perception_delay:
            The time over which a party perceives the stock of the other.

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

    _topics = ('system traps', 'arms race', 'stocks and flows', 'system dynamics', 'ode')
    _observables = (
        Observable('race.desired_a', _observe_desired_a),
        Observable('race.desired_b', _observe_desired_b),
    )

    def __init__(
        self,
        *,
        a: float = 10.0,
        b: float = 10.5,
        margin: float = 0.1,
        adjustment_time: float = 2.0,
        perception_delay: float = 1.0,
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
        self.margin = margin
        self.adjustment_time = adjustment_time
        self.perception_delay = perception_delay

    def _check(self) -> None:
        """Raise an error for a negative margin or a time that is not positive.

        Raises:
            ValidationError:
                The margin is negative, or the adjustment time or the perception delay is not positive, named in the
                message.
        """
        super()._check()
        if self.margin < 0:
            error_msg = f'The margin of the system {self.label!r} must not be negative, not {self.margin!r}.'
            raise ValidationError(error_msg)
        for name, value in (('adjustment_time', self.adjustment_time), ('perception_delay', self.perception_delay)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _build_a(s: SimpleNamespace) -> Expression:
        """Return the build-up of the first party toward its desired stock."""
        a, desired = s.get_value('race.a'), _get_desired_a(s.get_value('race'), EscalationSystem._get_rates(s))
        return where(desired > a, desired - a, 0) / s.get_value('adjustment_time')

    @staticmethod
    def _build_b(s: SimpleNamespace) -> Expression:
        """Return the build-up of the second party toward its desired stock."""
        b, desired = s.get_value('race.b'), _get_desired_b(s.get_value('race'), EscalationSystem._get_rates(s))
        return where(desired > b, desired - b, 0) / s.get_value('adjustment_time')

    @staticmethod
    def _get_rates(s: SimpleNamespace) -> SimpleNamespace:
        """Return the margin and the perception delay of the build, which its laws read by path."""
        return SimpleNamespace(margin=s.get_value('margin'), perception_delay=s.get_value('perception_delay'))

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        race = ArmsRaceElement('race', a=self.a, b=self.b)
        build = Interaction(
            'build',
            constants={
                'adjustment_time': self.adjustment_time,
                'margin': self.margin,
                'perception_delay': self.perception_delay,
            },
            laws=lambda s: [
                DynamicLaw(target={s.get_value('race.a'): +1}, rate=self._build_a(s), label='build_a'),
                DynamicLaw(target={s.get_value('race.b'): +1}, rate=self._build_b(s), label='build_b'),
            ],
        )
        return System(self.label, components=[race, build])


SYSTEM = 'escalation'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/race/a', '/race/b'],
        name='stocks of both parties',
        axis_x=rrb.TimeAxis(
            view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
        ),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = EscalationSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# The growth rate of the race
# ---------------------------
# Once both parties build, the stocks grow as `exp(r t)`, where `r` solves `r T = (1 + m) / (1 + r tau) - 1` for the
# margin `m = 0.1`, the adjustment time `T = 2`, and the perception delay `tau = 1`. On a log scale the stocks become
# parallel lines of slope `r`.

margin, adjustment, perception = 0.1, 2.0, 1.0
quadratic = (adjustment * perception, adjustment + perception, -margin)
rate = max(np.roots(quadratic).real)
times = np.asarray(trajectory.times)
fig, (stocks, gap) = plt.subplots(1, 2, figsize=(10, 4))
stocks.semilogy(times, trajectory.get_values('race.a'), label='first party')
stocks.semilogy(times, trajectory.get_values('race.b'), label='second party')
stocks.semilogy(
    times,
    trajectory.get_values('race.a')[-1] * np.exp(rate * (times - times[-1])),
    ':',
    color='black',
    label='exp(r t)',
)
stocks.set_xlabel('years')
stocks.set_ylabel('stock')
stocks.set_title(f'Exponential growth at r = {rate:.4f}')
stocks.legend()
gap.plot(times, trajectory.get_values('race.b') / trajectory.get_values('race.a'))
gap.set_xlabel('years')
gap.set_ylabel('b / a')
gap.set_title('The ratio of the stocks')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, both stocks grow at the rate of the reinforcing loop, the
# times, margin, and delay are constants of the build-up that the observables follow, and a negative margin is
# rejected.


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


check_system(EscalationSystem())

race = _run_seeded(EscalationSystem().prepare().system_, 100.0, 5.0)
growth = (-3.0 + np.sqrt(9.0 + 0.8)) / 4.0
for path in ('race.a', 'race.b'):
    measured = np.log(race.get_values(path)[-1] / race.get_values(path)[-5]) / 20.0
    assert abs(measured - growth) <= 1e-3 * abs(growth)
assert 'reinforcing' in _polarities(EscalationSystem().prepare().system_)
assert EscalationSystem().prepare().system_.get_params()['build__adjustment_time'] == 2.0

escalation = EscalationSystem().prepare().system_
assert escalation.get_params()['build__perception_delay'] == 1.0
wider = escalation.set_params(build__margin=0.5).prepare().simulate(horizon=_horizon(5, 5))
assert abs(wider.get_values('race.desired_a')[0] - 1.5 * 10.5) <= 1e-6 * 1.5 * 10.5
with expect_error(ValidationError, 'margin'):
    EscalationSystem(margin=-0.1).prepare()
