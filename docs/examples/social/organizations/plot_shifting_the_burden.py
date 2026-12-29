"""
# Shifting the burden

A system falls short of its goal, and an outside intervention relieves the symptom quickly. The system's own
capability would close the gap too, but slowly, and the intervention erodes it as a side effect. The intervention
takes over the whole burden and the capability withers away, an addiction.
"""

# %%
# The system delivers half of its goal on its own and starts without intervention. The run lasts 60 years. The
# blueprint shows the capability above the intervention.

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
from skcomplex.components.laws.utils import distributed_delay
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


class BurdenElement(Element):
    """Burden element."""

    def __init__(
        self,
        label: str,
        *,
        capability: Annotated[object, RealSet.closed_open(0, oo), Quantity('capability')] = 0.5,
        intervention: Annotated[object, RealSet.closed_open(0, oo), Quantity('intervention')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.capability = capability
        self.intervention = intervention


def _get_symptom(burden: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the symptom.

    It is the gap between the desired state of `rates` and the current state of the problem.
    """
    return rates.desired - burden.capability - burden.intervention


def _observe_symptom(s: SimpleNamespace) -> Expression:
    """Return the symptom of the burden of the namespace of the system, with the desired state of its flows."""
    return _get_symptom(s.burden, s.flows)


class ShiftingTheBurdenSystem(BaseSystem):
    """Meadows' shifting the burden trap.

    A quick fix relieves a symptom and erodes the system's capability. The symptom is the gap between the desired state
    and the state that the capability of the system and an outside intervention deliver together. The intervention grows
    quickly with the symptom. The capability grows slowly with the symptom, perceived over the solution delay, and the
    intervention erodes it as a side effect. With a quick fix the intervention takes over and the capability withers
    away, an addiction. Without one, `fix_rate = 0`, the capability grows to the desired state. The book gives the
    structure only, so the constants are a documented choice.

    The system has the capability `burden.capability` and the intervention `burden.intervention` in years, the flows
    `burden.fixing`, `burden.building`, and `burden.erosion`. The observable of the system is `burden.symptom`.

    Args:
        capability:
            The initial capability of the system to deliver the desired state on its own.

        intervention:
            The initial level of the intervention.

        desired:
            The desired state.

        fix_rate:
            The rate at which the intervention grows per unit of symptom, 0 for no quick fix.

        build_time:
            The time the fundamental solution needs to close a perceived symptom.

        solution_delay:
            The time over which the fundamental solution perceives the symptom.

        erosion:
            The rate at which a unit of intervention erodes the capability.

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

    _topics = ('system traps', 'addiction', 'stocks and flows', 'system dynamics', 'ode')
    _observables = (Observable('burden.symptom', _observe_symptom),)

    def __init__(
        self,
        *,
        capability: float = 0.5,
        intervention: float = 0.0,
        desired: float = 1.0,
        fix_rate: float = 1.0,
        build_time: float = 5.0,
        solution_delay: float = 2.0,
        erosion: float = 0.5,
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
        self.capability = capability
        self.intervention = intervention
        self.desired = desired
        self.fix_rate = fix_rate
        self.build_time = build_time
        self.solution_delay = solution_delay
        self.erosion = erosion

    def _check(self) -> None:
        """Raise an error for a negative rate or desired state, or a time that is not positive.

        Raises:
            ValidationError:
                The desired state, the fix rate, or the erosion is negative, or the build time or the solution delay
                is not positive, named in the message.
        """
        super()._check()
        for name, value in (('desired', self.desired), ('fix_rate', self.fix_rate), ('erosion', self.erosion)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('build_time', self.build_time), ('solution_delay', self.solution_delay)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_fixing(s: SimpleNamespace) -> Expression:
        """Return the quick fix, in proportion to the symptom."""
        return s.get_value('fix_rate') * ShiftingTheBurdenSystem._get_flow_symptom(s)

    @staticmethod
    def _get_building(s: SimpleNamespace) -> Expression:
        """Return the building of capability, the delayed symptom over the build time."""
        symptom = ShiftingTheBurdenSystem._get_flow_symptom(s)
        delayed = distributed_delay(symptom, conserved=False, time=s.get_value('solution_delay'))
        return delayed / s.get_value('build_time')

    @staticmethod
    def _get_erosion(s: SimpleNamespace) -> Expression:
        """Return the erosion of capability by the intervention."""
        return s.get_value('erosion') * s.get_value('burden.intervention') * s.get_value('burden.capability')

    @staticmethod
    def _get_flow_symptom(s: SimpleNamespace) -> Expression:
        """Return the symptom of the burden, at the desired state the flows hold."""
        return _get_symptom(s.get_value('burden'), SimpleNamespace(desired=s.get_value('desired')))

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        burden = BurdenElement('burden', capability=self.capability, intervention=self.intervention)
        flows = Interaction(
            'flows',
            constants={
                'desired': self.desired,
                'fix_rate': self.fix_rate,
                'build_time': self.build_time,
                'solution_delay': self.solution_delay,
                'erosion': self.erosion,
            },
            laws=lambda s: [
                DynamicLaw(target={s.get_value('burden.intervention'): +1}, rate=self._get_fixing(s), label='fixing'),
                DynamicLaw(target={s.get_value('burden.capability'): +1}, rate=self._get_building(s), label='building'),
                DynamicLaw(target={s.get_value('burden.capability'): -1}, rate=self._get_erosion(s), label='erosion'),
            ],
        )
        return System(self.label, components=[burden, flows])


SYSTEM = 'shifting_the_burden'

blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/burden/capability', name='capability'),
        rrb.TimeSeriesView(origin='/burden/intervention', name='intervention'),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = ShiftingTheBurdenSystem().prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])

# %%
# With and without the quick fix
# ------------------------------
# The loop analysis finds the fast balancing loop of the fix, the slow balancing loop of the fundamental solution, and
# the reinforcing loops through the intervention, in which more intervention means less capability and a larger
# symptom.
# Without the fix, `fix_rate = 0`, the capability grows to the goal on its own.

polarities = loops(ShiftingTheBurdenSystem()).polarities
summary = ', '.join(f'{polarities.count(kind)} {kind}' for kind in ('reinforcing', 'balancing'))

unaided = ShiftingTheBurdenSystem(fix_rate=0.0).prepare().simulate(horizon=np.arange(121) * 0.5)
times = np.asarray(trajectory.times)
fig, (fixed, alone) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for axis, scenario, title in ((fixed, trajectory, 'With the quick fix'), (alone, unaided, 'Without the quick fix')):
    axis.plot(times, scenario.get_values('burden.capability'), label='capability')
    axis.plot(times, scenario.get_values('burden.intervention'), '--', label='intervention')
    axis.plot(times, scenario.get_values('burden.symptom'), ':', label='symptom')
    axis.set_xlabel('years')
    axis.set_title(title)
    axis.legend()
fixed.set_ylabel('share of the goal')
fig.suptitle(f'Feedback loops: {summary}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the quick fix replaces the capability, which builds up to
# the goal without it, the erosion is a constant of the flows, and a build time out of its bounds is rejected.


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


check_system(ShiftingTheBurdenSystem())

addicted = _run_seeded(ShiftingTheBurdenSystem().prepare().system_, 40.0, 1.0, ShiftingTheBurdenSystem())
assert addicted.get_values('burden.capability')[-1] < 0.01
assert abs(addicted.get_values('burden.intervention')[-1] - 1.0) <= 0.01
assert abs(addicted.get_values('burden.symptom')[-1]) < 0.01
alone = _run_seeded(ShiftingTheBurdenSystem(fix_rate=0.0).prepare().system_, 40.0, 1.0)
assert abs(alone.get_values('burden.capability')[-1] - 1.0) <= 0.01
assert 'reinforcing' in _polarities(ShiftingTheBurdenSystem().prepare().system_)
assert ShiftingTheBurdenSystem(erosion=0.2).prepare().system_.get_params()['flows__erosion'] == 0.2
with expect_error(ValidationError, 'build_time'):
    ShiftingTheBurdenSystem(build_time=0.0).prepare()
