"""
# Glucose dual hormone control

Blood glucose is held near its norm by two hormones that act in opposite directions. A meal at hour 2 raises the
glucose, and insulin rises to bring it back down. An exercise at hour 12 lowers it, and glucagon rises to release
glucose and bring it back up. The view shows the glucose with its peak and its dip, the insulin that answers the
peak, and the glucagon that answers the dip.
"""

# %%
# The example builds `GlucoseDualHormoneControlSystem` with both hormone loops, a meal of two hours from hour 2 and an
# exercise of two hours from hour 12. The glucose is relative to its norm, and the time unit is about an hour. The
# observer saves every second frame with the default blueprint, whose primary view is the time series of the glucose
# `G`, the insulin `I`, and the glucagon `N`.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill, pulse
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class GlucoseControlElement(Element):
    """Blood glucose held near its norm by insulin and glucagon.

    Insulin lowers it, and glucagon raises it.

    The glucose follows `dG/dt = R - (k0 + k_i I) G + k_n N + u(t)`, where `u` is a meal of height `meal` from
    `meal_time` and an exercise of height `-exercise` from `exercise_time`, each lasting `duration`. High glucose
    secretes insulin, `dI/dt = s_i h(G) - d_i I`, and low glucose secretes glucagon, `dN/dt = s_n (1 - h(G)) - d_n N`,
    with the Hill switch `h(G) = G^n / (G^n + K^n)`. The production `R` is set so that the norm `G = K` is a steady
    state.

    The element holds the states and has no laws of its own. The interactions of `GlucoseDualHormoneControlSystem` hold
    the constants.

    Args:
        label:
            The label of the organism.

        G:
            The initial glucose, relative to the norm.

        I:
            The initial insulin.

        N:
            The initial glucagon.
    """

    def __init__(
        self,
        label: str,
        *,
        G: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        I: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.G = G
        self.I = I
        self.N = N


class GlucoseDualHormoneControlSystem(BaseSystem):
    """Blood glucose stabilised by antagonistic hormone loops.

    Insulin acts against highs and glucagon against lows.

    A meal raises the glucose and secretes insulin, which raises the uptake of glucose, and an exercise lowers it and
    secretes glucagon, which releases glucose from the liver. Each receptor acts in one direction only, so one loop
    alone corrects excursions to one side of the norm. Two opposing loops on the same quantity attenuate the excursions
    to both sides, after Konieczny et al. The time unit is about one hour, and the glucose is relative to its norm. The
    system has the glucose `organism.G`, the insulin `organism.I`, and the glucagon `organism.N`.

    Args:
        glucagon:
            Whether the glucagon loop acts, `False` for insulin alone.

        meal:
            The rate of glucose intake during the meal.

        exercise:
            The rate of extra glucose uptake during the exercise.

        meal_time:
            The start of the meal.

        exercise_time:
            The start of the exercise.

        duration:
            The duration of the meal and of the exercise.

        k0:
            The uptake of glucose without insulin.

        k_i:
            The uptake of glucose per unit of insulin.

        s_i:
            The maximal secretion of insulin.

        s_n:
            The maximal secretion of glucagon.

        d_i:
            The clearance rate of insulin.

        d_n:
            The clearance rate of glucagon.

        K:
            The norm of the glucose, where both hormones are half secreted.

        n:
            The steepness of the secretion switch.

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
        - Konieczny et al. 2023
    """

    _topics = ('homeostasis', 'hormones', 'insulin', 'glucagon', 'negative feedback', 'ode')

    def __init__(
        self,
        *,
        glucagon: bool = True,
        meal: float = 1.0,
        exercise: float = 0.8,
        meal_time: float = 2.0,
        exercise_time: float = 12.0,
        duration: float = 2.0,
        k0: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        k_i: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        s_i: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        s_n: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        d_i: Annotated[float, RealSet.open(0, oo)] = 1.0,
        d_n: Annotated[float, RealSet.open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n: Annotated[float, RealSet.open(0, oo)] = 4.0,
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
        self.glucagon = glucagon
        self.meal = meal
        self.exercise = exercise
        self.meal_time = meal_time
        self.exercise_time = exercise_time
        self.duration = duration
        self.k0 = k0
        self.k_i = k_i
        self.s_i = s_i
        self.s_n = s_n
        self.d_i = d_i
        self.d_n = d_n
        self.K = K
        self.n = n

    def _build_system(self) -> System:
        """Return the system of blood glucose stabilised by antagonistic hormone loops."""
        k_n = 1.0 if self.glucagon else 0.0
        insulin, glucagon_level = 2.0 * 0.5, 1.0 * 0.5
        organism = GlucoseControlElement(
            'organism',
            I=insulin,
            N=glucagon_level,
        )
        interactions = [
            ReactionInteraction(
                'release',
                target='organism',
                products={'G': 1},
                constants={'R': (0.5 + 0.5 * insulin) - k_n * glucagon_level},
                propensity=lambda s: s.get_value('R'),
            ),
            ReactionInteraction(
                'basal_uptake',
                target='organism',
                reactants={'G': 1},
                k=self.k0,
            ),
            ReactionInteraction(
                'insulin_uptake',
                target='organism',
                reactants={'G': 1},
                modifiers={'I': 1},
                constants={'k_i': self.k_i},
                propensity=lambda s: s.get_value('k_i') * s.get_value('organism.I') * s.get_value('organism.G'),
            ),
            ReactionInteraction(
                'glucagon_release',
                target='organism',
                products={'G': 1},
                modifiers={'N': 1},
                k=k_n,
            ),
            Interaction(
                'meal',
                constants={'meal': self.meal, 'meal_time': self.meal_time, 'duration': self.duration},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('organism.G'),
                        rate=s.get_value('meal')
                        * pulse(s.get_value('time'), s.get_value('meal_time'), s.get_value('duration')),
                    ),
                ],
            ),
            Interaction(
                'exercise',
                constants={'exercise': self.exercise, 'exercise_time': self.exercise_time},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('organism.G'),
                        rate=-s.get_value('exercise')
                        * pulse(s.get_value('time'), s.get_value('exercise_time'), s.get_value('meal').duration),
                    ),
                ],
            ),
            ReactionInteraction(
                'insulin_secretion',
                target='organism',
                products={'I': 1},
                constants={'s_i': self.s_i, 'K': self.K, 'n': self.n},
                propensity=lambda s: s.get_value('s_i')
                * hill(s.get_value('organism.G'), s.get_value('K'), s.get_value('n')),
            ),
            ReactionInteraction(
                'insulin_clearance',
                target='organism',
                reactants={'I': 1},
                k=self.d_i,
            ),
            ReactionInteraction(
                'glucagon_secretion',
                target='organism',
                products={'N': 1},
                constants={'s_n': self.s_n},
                propensity=lambda s: s.get_value('s_n')
                * (
                    1
                    - hill(
                        s.get_value('organism.G'),
                        s.get_value('insulin_secretion.K'),
                        s.get_value('insulin_secretion.n'),
                    )
                ),
            ),
            ReactionInteraction(
                'glucagon_clearance',
                target='organism',
                reactants={'N': 1},
                k=self.d_n,
            ),
        ]
        return System(self.label, components=[organism, *interactions])


SYSTEM = 'glucose_dual_hormone_control'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = GlucoseDualHormoneControlSystem().prepare().simulate(horizon=np.arange(481) * 0.05, observers=[observer])

# %%
# Attenuation by two antagonistic loops
# -------------------------------------
# A receptor acts in one direction only, so insulin alone can only correct highs. Without the glucagon loop, the meal
# should be corrected almost as well, while the dip of the exercise should be deeper and last longer. With both loops
# the excursions to both sides should stay small, the attenuation of Konieczny et al.

single = GlucoseDualHormoneControlSystem(glucagon=False).prepare().simulate(horizon=np.arange(481) * 0.05)
times = trajectory.times
fig, (glucose, hormones) = plt.subplots(1, 2, figsize=(10, 4))
glucose.plot(times, trajectory.get_values('organism.G'), label='insulin and glucagon')
glucose.plot(times, single.get_values('organism.G'), label='insulin alone')
glucose.axhline(1.0, color='gray', linewidth=0.8, linestyle=':')
glucose.set_xlabel('time (hours)')
glucose.set_ylabel('glucose relative to the norm')
glucose.set_title('Glucagon limits the dip of the exercise')
glucose.legend()
hormones.plot(times, trajectory.get_values('organism.I'), label='insulin')
hormones.plot(times, trajectory.get_values('organism.N'), label='glucagon')
hormones.set_xlabel('time (hours)')
hormones.set_ylabel('hormone level')
hormones.set_title('Each hormone answers one side of the norm')
hormones.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the glucagon loop limits the drop of glucose during
# exercise, which insulin alone cannot, before both return to the basal level.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(GlucoseDualHormoneControlSystem())

both = GlucoseDualHormoneControlSystem().prepare().simulate(horizon=_frames(24, 0.05)).get_values('organism.G')
alone = GlucoseDualHormoneControlSystem(glucagon=False).prepare().simulate(horizon=_frames(24, 0.05))
alone = alone.get_values('organism.G')
assert 1 - both.min() < 0.8 * (1 - alone.min())
assert abs(both[-1] - 1.0) <= 1e-3
assert abs(alone[-1] - 1.0) <= 1e-3
