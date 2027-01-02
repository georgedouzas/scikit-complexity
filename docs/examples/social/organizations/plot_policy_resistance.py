"""
# Policy resistance

One stock, the drug supply on the streets of Meadows' example, is pulled by three actors toward inconsistent goals:
addicts want it high, enforcement wants it low, and pushers want it in the middle. Every actor pulls in proportion to
its discrepancy and intensifies its effort while the discrepancy persists. The stock is stuck where no one wants it,
while the efforts escalate.
"""

# %%
# The goals are 80, 20, and 50, all actors pull with the same strength, and the run lasts 100 years. The default
# blueprint shows the stock and the efforts.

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


class StandoffElement(Element):
    """Standoff element."""

    def __init__(
        self,
        label: str,
        *,
        stock: Annotated[object, Quantity('stock')] = 50.0,
        effort_a: Annotated[object, Quantity('effort')] = 0.0,
        effort_b: Annotated[object, Quantity('effort')] = 0.0,
        effort_c: Annotated[object, Quantity('effort')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.stock = stock
        self.effort_a = effort_a
        self.effort_b = effort_b
        self.effort_c = effort_c


def _get_compromise(s: SimpleNamespace) -> Expression:
    """Return the goal the stock settles at, with the goals and strengths of the actions of the namespace of the system.

    It is the mean of the goals weighted by the strengths of the actors.
    """
    actions = s.actions
    strengths = [actions.strength_a, actions.strength_b, actions.strength_c]
    goals = [actions.goal_a, actions.goal_b, actions.goal_c]
    return sum(strength * goal for strength, goal in zip(strengths, goals, strict=True)) / sum(strengths)


class PolicyResistanceSystem(BaseSystem):
    """Meadows' policy resistance trap.

    Three actors pull one stock toward inconsistent goals. Every actor compares the stock with its own goal and pulls
    the stock toward it, in proportion to the discrepancy and to its strength, and intensifies its effort while the
    discrepancy persists, the ratchet of the book. The book's example is the drug supply on the streets, which addicts
    want high, enforcement agencies want low, and pushers want in the middle. The countermoves produce a standoff: the
    stock settles at the mean of the goals weighted by the strengths, which none of the actors wants, while the efforts
    of the actors above and below it grow without bound. When one actor lets up, its strength set to zero, the others
    drag the stock toward their own goals. The book gives the structure only, as a narrative, so the corrective rules
    and the constants are a documented choice.

    The system has the stock `standoff.stock` and the efforts `standoff.effort_a`, `standoff.effort_b`, and
    `standoff.effort_c`, and the flows `standoff.push`, `standoff.intensify_a`, `standoff.intensify_b`, and
    `standoff.intensify_c`. The observable of the system is `standoff.compromise`.

    Args:
        stock:
            The initial stock.

        goals:
            The goals of the three actors.

        strengths:
            The rates at which the three actors pull the stock toward their goals, per unit of discrepancy.

        intensification_time:
            The time over which an actor doubles its effort against a persistent discrepancy.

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

    _topics = ('system traps', 'policy resistance', 'stocks and flows', 'system dynamics', 'ode')
    _observables = (Observable('standoff.compromise', _get_compromise),)

    @staticmethod
    def _pull(stock: Expression, goal: Expression, strength: Expression) -> Expression:
        """Return the corrective pull of an actor.

        It is its strength times the gap from its goal to the stock.
        """
        return strength * (goal - stock)

    def __init__(
        self,
        *,
        stock: float = 50.0,
        goals: tuple[float, float, float] = (80.0, 20.0, 50.0),
        strengths: tuple[float, float, float] = (0.1, 0.1, 0.1),
        intensification_time: float = 10.0,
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
        self.stock = stock
        self.goals = goals
        self.strengths = strengths
        self.intensification_time = intensification_time

    def _check(self) -> None:
        """Raise an error for a negative strength or an intensification time that is not positive.

        Raises:
            ValidationError:
                A strength is negative or the intensification time is not positive, named in the message.
        """
        super()._check()
        if any(strength < 0 for strength in self.strengths):
            error_msg = f'The strengths of the system {self.label!r} must not be negative, not {self.strengths!r}.'
            raise ValidationError(error_msg)
        if self.intensification_time <= 0:
            error_msg = (
                f'The intensification_time of the system {self.label!r} must be positive, not '
                f'{self.intensification_time!r}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _push(s: SimpleNamespace) -> Expression:
        """Return the change of the stock.

        It is the corrective pulls and the efforts of all three actors.
        """
        standoff = s.get_value('standoff')
        pulls = (
            PolicyResistanceSystem._pull(standoff.stock, s.get_value('goal_a'), s.get_value('strength_a')),
            PolicyResistanceSystem._pull(standoff.stock, s.get_value('goal_b'), s.get_value('strength_b')),
            PolicyResistanceSystem._pull(standoff.stock, s.get_value('goal_c'), s.get_value('strength_c')),
        )
        return sum(pulls) + standoff.effort_a + standoff.effort_b + standoff.effort_c

    @staticmethod
    def _intensify_a(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the first actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(
            s.get_value('standoff.stock'),
            s.get_value('goal_a'),
            s.get_value('strength_a'),
        ) / s.get_value('intensification_time')

    @staticmethod
    def _intensify_b(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the second actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(
            s.get_value('standoff.stock'),
            s.get_value('goal_b'),
            s.get_value('strength_b'),
        ) / s.get_value('intensification_time')

    @staticmethod
    def _intensify_c(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the third actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(
            s.get_value('standoff.stock'),
            s.get_value('goal_c'),
            s.get_value('strength_c'),
        ) / s.get_value('intensification_time')

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        standoff = StandoffElement('standoff', stock=self.stock)
        actions = Interaction(
            'actions',
            constants={
                'intensification_time': self.intensification_time,
                'goal_a': self.goals[0],
                'goal_b': self.goals[1],
                'goal_c': self.goals[2],
                'strength_a': self.strengths[0],
                'strength_b': self.strengths[1],
                'strength_c': self.strengths[2],
            },
            laws=lambda s: [
                DynamicLaw(target={s.get_value('standoff.stock'): +1}, rate=self._push(s), label='push'),
                DynamicLaw(
                    target={s.get_value('standoff.effort_a'): +1},
                    rate=self._intensify_a(s),
                    label='intensify_a',
                ),
                DynamicLaw(
                    target={s.get_value('standoff.effort_b'): +1},
                    rate=self._intensify_b(s),
                    label='intensify_b',
                ),
                DynamicLaw(
                    target={s.get_value('standoff.effort_c'): +1},
                    rate=self._intensify_c(s),
                    label='intensify_c',
                ),
            ],
        )
        return System(self.label, components=[standoff, actions])


SYSTEM = 'policy_resistance'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = PolicyResistanceSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# A standoff, and what happens when one actor lets up
# ---------------------------------------------------
# The stock should settle at 50, the mean of the goals weighted by the strengths, while the efforts of the first two
# actors grow without bound in opposite directions. When enforcement lets up, its strength set to zero, the others
# should drag the stock to 65, the mean of their goals.

let_up = PolicyResistanceSystem(strengths=(0.1, 0.0, 0.1)).prepare().simulate(horizon=np.arange(201) * 0.5)
fig, (stock, efforts) = plt.subplots(1, 2, figsize=(10, 4))
stock.plot(trajectory.times, trajectory.get_values('standoff.stock'), label='all actors pull')
stock.plot(let_up.times, let_up.get_values('standoff.stock'), label='enforcement lets up')
stock.set_xlabel('years')
stock.set_ylabel('stock')
stock.set_title('The stock is stuck at the compromise')
stock.legend()
for actor, name in (('a', 'addicts'), ('b', 'enforcement'), ('c', 'pushers')):
    efforts.plot(trajectory.times, trajectory.get_values(f'standoff.effort_{actor}'), label=name)
efforts.set_xlabel('years')
efforts.set_ylabel('effort')
efforts.set_title('The efforts escalate')
efforts.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the stock settles at the weighted mean of the goals while
# the efforts escalate, the goals and times are constants of the actions, and a negative strength is rejected.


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


check_system(PolicyResistanceSystem())

standoff = _run_seeded(PolicyResistanceSystem().prepare().system_, 100.0, 5.0, PolicyResistanceSystem())
assert abs(standoff.get_values('standoff.stock')[-1] - 50.0) <= 0.1
assert abs(standoff.get_values('standoff.compromise')[-1] - 50.0) <= 1e-6 * 50.0
assert standoff.get_values('standoff.effort_a')[-1] > 20.0
assert standoff.get_values('standoff.effort_b')[-1] < -20.0
relieved = _run_seeded(PolicyResistanceSystem(strengths=(0.1, 0.0, 0.1)).prepare().system_, 100.0, 5.0)
assert abs(relieved.get_values('standoff.stock')[-1] - 65.0) <= 0.1
assert PolicyResistanceSystem().prepare().system_.get_params()['actions__intensification_time'] == 10.0

policy = PolicyResistanceSystem(goals=(60.0, 20.0, 40.0)).prepare().system_
assert policy.get_params()['actions__goal_a'] == 60.0
compromise = policy.prepare().simulate(horizon=np.arange(2.0)).get_values('standoff.compromise')[0]
assert abs(compromise - 40.0) <= 1e-6 * 40.0
with expect_error(ValidationError, 'strengths'):
    PolicyResistanceSystem(strengths=(0.1, -0.1, 0.1)).prepare()
