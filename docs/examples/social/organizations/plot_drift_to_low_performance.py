"""
# Drift to low performance

An actor corrects the gap between its desired and actual performance, but perceives the performance worse than it
is, and lets the goal slip toward the perceived state. The goal follows the pessimistic view down, the corrective
action shrinks, and the performance drifts down: Meadows' eroding goals. Absolute standards stop the drift, and an
upbeat bias turns it into a drift toward high performance.
"""

# %%
# The actor underrates the performance by 10%, and the run lasts 100 years. The default blueprint shows the
# performance, the perceived state, and the desired state.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system, expect_error
from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


class PerformanceElement(Element):
    """Performance element."""

    def __init__(
        self,
        label: str,
        *,
        performance: Annotated[object, Quantity('performance')] = 1.0,
        perceived: Annotated[object, Quantity('performance')] = 1.0,
        desired: Annotated[object, Quantity('performance')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.performance = performance
        self.perceived = perceived
        self.desired = desired


def _get_discrepancy(s: SimpleNamespace) -> Expression:
    """Return the discrepancy between the desired state and the perceived state."""
    return s.desired - s.perceived


class DriftToLowPerformanceSystem(BaseSystem):
    """Meadows' drift to low performance trap.

    The goals erode, following a pessimistic view of the performance. The actor compares the desired state with the
    actual performance and corrects the gap over the correction time, an ordinary balancing loop. The actor perceives
    the performance worse than it is, smoothed over the perception time and lowered by the negative bias, and the
    desired state slips toward the perceived state over the goal time. The lower the perceived state, the lower the
    goal, the less corrective action, and the lower the performance, a reinforcing loop that drags the performance down
    exponentially. With absolute standards, `absolute=True`, the desired state does not slip and the performance holds,
    and with an upbeat bias, a negative `bias`, the same structure drifts toward high performance, the two ways out of
    the book. The book gives the structure only, as a narrative, so the constants are a documented choice.

    The system has the performance `performance.performance`, the perceived state `performance.perceived`, and the
    desired state `performance.desired`, and the flows `performance.correction`, `performance.perception`, and
    `performance.goal_erosion`. The observable of the system is `performance.discrepancy`.

    Args:
        performance:
            The initial performance, also the initial perceived and desired states.

        bias:
            The fraction by which the actor underrates the performance, negative for an upbeat bias.

        perception_time:
            The time over which the actor perceives the performance.

        correction_time:
            The time over which the corrective action closes the gap to the desired state.

        goal_time:
            The time over which the desired state follows the perceived state.

        absolute:
            Whether the desired state is kept absolute, regardless of the performance.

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

    _topics = ('system traps', 'eroding goals', 'stocks and flows', 'system dynamics', 'ode')
    _observables = (Observable('discrepancy', _get_discrepancy, element='performance'),)

    def __init__(
        self,
        *,
        performance: float = 1.0,
        bias: float = 0.1,
        perception_time: float = 2.0,
        correction_time: float = 2.0,
        goal_time: float = 5.0,
        absolute: bool = False,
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
        self.performance = performance
        self.bias = bias
        self.perception_time = perception_time
        self.correction_time = correction_time
        self.goal_time = goal_time
        self.absolute = absolute

    def _check(self) -> None:
        """Raise an error for a bias of at least one or a time that is not positive.

        Raises:
            ValidationError:
                The bias is not below 1, or the perception, correction, or goal time is not positive, named in the
                message.
        """
        super()._check()
        if self.bias >= 1:
            error_msg = f'The bias of the system {self.label!r} must be below 1, not {self.bias!r}.'
            raise ValidationError(error_msg)
        times = (
            ('perception_time', self.perception_time),
            ('correction_time', self.correction_time),
            ('goal_time', self.goal_time),
        )
        for name, value in times:
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_correction(s: SimpleNamespace) -> Expression:
        """Return the corrective action.

        It is the gap from the performance to the desired state over the correction time.
        """
        return (s.get_value('performance.desired') - s.get_value('performance.performance')) / s.get_value(
            'correction_time',
        )

    @staticmethod
    def _get_perception(s: SimpleNamespace) -> Expression:
        """Return the update of the perceived state toward the biased performance.

        The performance is lowered by the negative bias.
        """
        performance = s.get_value('performance')
        return ((1 - s.get_value('bias')) * performance.performance - performance.perceived) / s.get_value(
            'perception_time',
        )

    @staticmethod
    def _get_goal_erosion(s: SimpleNamespace) -> Expression:
        """Return the slip of the desired state toward the perceived state.

        It is zero for absolute standards.
        """
        performance = s.get_value('performance')
        return s.get_value('erosion') * (performance.perceived - performance.desired) / s.get_value('goal_time')

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        element = PerformanceElement(
            'performance',
            performance=self.performance,
            perceived=self.performance,
            desired=self.performance,
        )
        flows = Interaction(
            'flows',
            constants={
                'bias': self.bias,
                'perception_time': self.perception_time,
                'correction_time': self.correction_time,
                'goal_time': self.goal_time,
                'erosion': 0.0 if self.absolute else 1.0,
            },
            laws=lambda s: [
                DynamicLaw(
                    target={s.get_value('performance.performance'): +1},
                    rate=self._get_correction(s),
                    label='correction',
                ),
                DynamicLaw(
                    target={s.get_value('performance.perceived'): +1},
                    rate=self._get_perception(s),
                    label='perception',
                ),
                DynamicLaw(
                    target={s.get_value('performance.desired'): +1},
                    rate=self._get_goal_erosion(s),
                    label='goal_erosion',
                ),
            ],
        )
        return System(self.label, components=[element, flows])


SYSTEM = 'drift_to_low_performance'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = DriftToLowPerformanceSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# The trap and the two ways out
# -----------------------------
# With eroding goals the performance should decay exponentially. With absolute standards it should hold at its
# initial level, and with an upbeat bias of 10% it should grow.

runs = {
    'eroding goals': trajectory,
    'absolute standards': DriftToLowPerformanceSystem(absolute=True).prepare().simulate(horizon=np.arange(201) * 0.5),
    'upbeat bias': DriftToLowPerformanceSystem(bias=-0.1).prepare().simulate(horizon=np.arange(201) * 0.5),
}
fig, (performance, states) = plt.subplots(1, 2, figsize=(10, 4))
for name, trajectory in runs.items():
    performance.semilogy(trajectory.times, trajectory.get_values('performance.performance'), label=name)
performance.set_xlabel('years')
performance.set_ylabel('performance')
performance.set_title('Drift down, hold, or drift up')
performance.legend()
trajectory = runs['eroding goals']
for state in ('performance', 'perceived', 'desired'):
    states.plot(trajectory.times, trajectory.get_values(f'performance.{state}'), label=state)
states.set_xlabel('years')
states.set_title('The goal follows the pessimistic view')
states.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the performance drifts down with eroding goals, holds with
# absolute goals, and rises when upbeat, the bias and erosion are constants of the flows, and a bias of one is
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


check_system(DriftToLowPerformanceSystem())

drifting = _run_seeded(DriftToLowPerformanceSystem().prepare().system_, 100.0, 5.0)
performance = drifting.get_values('performance.performance')
assert np.all(np.diff(performance) < 0)
assert performance[-1] < 0.5
held = _run_seeded(DriftToLowPerformanceSystem(absolute=True).prepare().system_, 100.0, 5.0)
assert abs(held.get_values('performance.performance')[-1] - 1.0) <= 1e-6
upbeat = _run_seeded(DriftToLowPerformanceSystem(bias=-0.1).prepare().system_, 100.0, 5.0)
assert upbeat.get_values('performance.performance')[-1] > 2.0
assert 'reinforcing' in _polarities(DriftToLowPerformanceSystem().prepare().system_)
drift = DriftToLowPerformanceSystem(bias=0.2).prepare().system_.get_params()
assert (drift['flows__bias'], drift['flows__erosion']) == (0.2, 1.0)
with expect_error(ValidationError, 'bias'):
    DriftToLowPerformanceSystem(bias=1.0).prepare()
