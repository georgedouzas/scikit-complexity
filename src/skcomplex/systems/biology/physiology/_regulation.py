"""Regulation on the organism level.

It covers antagonistic hormone loops and an extracellular cascade with positive feedback.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import hill, pulse
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations
from ...general.reactions import ReactionInteraction


class CoagulationElement(Element):
    """Coagulation cascade, thrombin amplified by positive feedback.

    Protein C switches it off, and fibrinolysis clears the clot.

    An injury of height `injury` from `injury_time` for `duration` activates thrombin, which activates more of itself
    through the feedback of the cascade, `dT/dt = j(t) + ka T^2 / (k_half^2 + T^2) - (d_t + k_c C) T`. Thrombin
    activates the inhibitor protein C, `dC/dt = s_c T - d_c C`, and converts fibrinogen to fibrin,
    `dF/dt = s_f T - k_p P F`. Fibrin activates plasmin, `dP/dt = s_p F - d_p P`, which dissolves the fibrin.

    The element holds the states and has no laws of its own. The interactions of `CoagulationPositiveFeedbackSystem`
    hold the parameters.

    Args:
        label:
            The label of the blood.

        T:
            The initial thrombin.

        C:
            The initial activated protein C.

        F:
            The initial fibrin.

        P:
            The initial plasmin.

    Examples:
        >>> from skcomplex.systems.biology.physiology import CoagulationElement
        >>> CoagulationElement('blood').T
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        F: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        P: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.T = T
        self.C = C
        self.F = F
        self.P = P


class GlucoseControlElement(Element):
    """Blood glucose held near its norm by insulin and glucagon.

    Insulin lowers it, and glucagon raises it.

    The glucose follows `dG/dt = R - (k0 + k_i I) G + k_n N + u(t)`, where `u` is a meal of height `meal` from
    `meal_time` and an exercise of height `-exercise` from `exercise_time`, each lasting `duration`. High glucose
    secretes insulin, `dI/dt = s_i h(G) - d_i I`, and low glucose secretes glucagon, `dN/dt = s_n (1 - h(G)) - d_n N`,
    with the Hill switch `h(G) = G^n / (G^n + K^n)`. The production `R` is set so that the norm `G = K` is a steady
    state.

    The element holds the states and has no laws of its own. The interactions of `GlucoseDualHormoneControlSystem` hold
    the parameters.

    Args:
        label:
            The label of the organism.

        G:
            The initial glucose, relative to the norm.

        I:
            The initial insulin.

        N:
            The initial glucagon.

    Examples:
        >>> from skcomplex.systems.biology.physiology import GlucoseControlElement
        >>> GlucoseControlElement('organism').G
        1.0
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

    `simulate()` runs to time 24 in frames 0.05 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.physiology import GlucoseDualHormoneControlSystem
        >>> GlucoseDualHormoneControlSystem(glucagon=False).prepare().system_.get_params()['glucagon_release__k']
        0.0
    """

    _horizon = np.arange(481) * 0.05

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
                params={'R': (0.5 + 0.5 * insulin) - k_n * glucagon_level},
                propensity=lambda s: s.R,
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
                params={'k_i': self.k_i},
                propensity=lambda s: s.k_i * s.target.I * s.target.G,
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
                roles={'target': 'organism'},
                params={'meal': self.meal, 'meal_time': self.meal_time, 'duration': self.duration},
                laws=lambda s: [RateLaw(s.target.G, s.meal * pulse(s.t, s.meal_time, s.duration))],
            ),
            Interaction(
                'exercise',
                roles={'target': 'organism'},
                params={'exercise': self.exercise, 'exercise_time': self.exercise_time},
                laws=lambda s: [
                    RateLaw(s.target.G, -s.exercise * pulse(s.t, s.exercise_time, s.meal.duration)),
                ],
            ),
            ReactionInteraction(
                'insulin_secretion',
                target='organism',
                products={'I': 1},
                params={'s_i': self.s_i, 'K': self.K, 'n': self.n},
                propensity=lambda s: s.s_i * hill(s.target.G, s.K, s.n),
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
                params={'s_n': self.s_n},
                propensity=lambda s: s.s_n * (1 - hill(s.target.G, s.insulin_secretion.K, s.insulin_secretion.n)),
            ),
            ReactionInteraction(
                'glucagon_clearance',
                target='organism',
                reactants={'N': 1},
                k=self.d_n,
            ),
        ]
        return System(self.label, elements=[organism], interactions=interactions)


class CoagulationPositiveFeedbackSystem(BaseSystem):
    """The coagulation cascade, an all-or-nothing burst of thrombin.

    Protein C and fibrinolysis bound the burst.

    Thrombin activates its own production through the factors of the cascade, a positive feedback that amplifies an
    injury above a threshold into a burst of thrombin and a clot of fibrin, while a weaker injury fades. With the
    default rates, the burst needs a thrombin of `(ka - sqrt(ka^2 - 4)) / 2`, the unstable state of the feedback.
    Thrombin also activates protein C, which switches the burst off, and the fibrin activates plasmin, which dissolves
    the clot, so the clot stays at the site and in time. The positive feedback, the off switch, and the fibrinolysis
    follow Konieczny et al. The system has the thrombin `blood.T`, the protein C `blood.C`, the fibrin `blood.F`, and
    the plasmin `blood.P`.

    `simulate()` runs to time 120 in frames 0.1 apart by default.

    Args:
        injury:
            The rate of thrombin activation by the injury.

        injury_time:
            The start of the injury.

        duration:
            The duration of the injury.

        ka:
            The maximal rate of the positive feedback, which is bistable above 2.

        k_half:
            The thrombin at which the feedback is half its maximum.

        d_t:
            The inactivation rate of thrombin by antithrombin.

        k_c:
            The inactivation of thrombin per unit of protein C.

        s_c:
            The activation of protein C per unit of thrombin.

        d_c:
            The inactivation rate of protein C.

        s_f:
            The production of fibrin per unit of thrombin.

        k_p:
            The lysis of fibrin per unit of plasmin.

        s_p:
            The activation of plasmin per unit of fibrin.

        d_p:
            The inactivation rate of plasmin.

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

    Examples:
        >>> from skcomplex.systems.biology.physiology import CoagulationPositiveFeedbackSystem
        >>> CoagulationPositiveFeedbackSystem(injury=0.2).prepare().system_.get_params()['trigger__injury']
        0.2
    """

    _horizon = np.arange(1201) * 0.1

    _topics = ('coagulation', 'positive feedback', 'threshold', 'excitable', 'fibrinolysis', 'ode')

    def __init__(
        self,
        *,
        injury: float = 1.0,
        injury_time: float = 1.0,
        duration: float = 1.0,
        ka: float = 3.0,
        k_half: Annotated[float, RealSet.open(0, oo)] = 1.0,
        d_t: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k_c: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        s_c: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d_c: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        s_f: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k_p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        s_p: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        d_p: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.injury = injury
        self.injury_time = injury_time
        self.duration = duration
        self.ka = ka
        self.k_half = k_half
        self.d_t = d_t
        self.k_c = k_c
        self.s_c = s_c
        self.d_c = d_c
        self.s_f = s_f
        self.k_p = k_p
        self.s_p = s_p
        self.d_p = d_p

    def _build_system(self) -> System:
        """Return the system of the coagulation cascade."""
        blood = CoagulationElement('blood')
        interactions = [
            Interaction(
                'trigger',
                roles={'target': 'blood'},
                params={'injury': self.injury, 'injury_time': self.injury_time, 'duration': self.duration},
                laws=lambda s: [RateLaw(s.target.T, s.injury * pulse(s.t, s.injury_time, s.duration))],
            ),
            ReactionInteraction(
                'thrombin_feedback',
                target='blood',
                products={'T': 1},
                params={'ka': self.ka, 'k_half': self.k_half},
                propensity=lambda s: s.ka * hill(s.target.T, s.k_half, 2),
            ),
            ReactionInteraction(
                'thrombin_decay',
                target='blood',
                reactants={'T': 1},
                k=self.d_t,
            ),
            ReactionInteraction(
                'thrombin_inhibition',
                target='blood',
                reactants={'T': 1},
                modifiers={'C': 1},
                params={'k_c': self.k_c},
                propensity=lambda s: s.k_c * s.target.C * s.target.T,
            ),
            ReactionInteraction(
                'inhibitor_production',
                target='blood',
                products={'C': 1},
                modifiers={'T': 1},
                k=self.s_c,
            ),
            ReactionInteraction(
                'inhibitor_decay',
                target='blood',
                reactants={'C': 1},
                k=self.d_c,
            ),
            ReactionInteraction(
                'fibrin_production',
                target='blood',
                products={'F': 1},
                modifiers={'T': 1},
                k=self.s_f,
            ),
            ReactionInteraction(
                'fibrinolysis',
                target='blood',
                reactants={'F': 1},
                modifiers={'P': 1},
                params={'k_p': self.k_p},
                propensity=lambda s: s.k_p * s.target.P * s.target.F,
            ),
            ReactionInteraction(
                'plasmin_production',
                target='blood',
                products={'P': 1},
                modifiers={'F': 1},
                k=self.s_p,
            ),
            ReactionInteraction(
                'plasmin_decay',
                target='blood',
                reactants={'P': 1},
                k=self.d_p,
            ),
        ]
        return System(self.label, elements=[blood], interactions=interactions)


class SteerableFeedbackLoopSystem(DynamicalSystem):
    """A receptor-effector loop that holds a product at its set point.

    It holds it until a steering signal shifts it.

    The loop of the negative feedback system of Konieczny et al. (2023) settles at the set point where synthesis `v / (1
    + (x / K)^n)` balances consumption `d x`. A steering signal, such as a bacterial toxin acting on the temperature
    receptors in fever, raises the sensitivity of the receptor by the factor `1 + steering`, so the loop climbs to a
    higher set point while it acts and returns once it ends. A slow effector or a long transmission delay turns the
    regulation into sustained oscillations around the set point. The system has the product `loop.x` and the effector
    activity `loop.e`.

    `simulate()` runs to time 60 in frames 0.1 apart by default.

    Args:
        v:
            The largest rate of synthesis.

        d:
            The consumption rate of the product.

        K:
            The sensitivity of the receptor.

        n:
            The steepness of the receptor.

        T:
            The response time of the effector.

        tau:
            The transmission delay between the receptor and the effector.

        steering:
            The relative shift of the sensitivity by the steering signal.

        start:
            The time the steering signal starts.

        duration:
            The duration of the steering signal.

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
        - Wach et al. 2015
        - Konieczny et al. 2023

    Examples:
        >>> from skcomplex.systems.biology.physiology import SteerableFeedbackLoopSystem
        >>> SteerableFeedbackLoopSystem(tau=3.0).prepare().system_.get_params()['equations__tau']
        3.0
    """

    _horizon = np.arange(601) * 0.1

    _topics = ('negative feedback', 'homeostasis', 'set point', 'fever', 'delay')

    def __init__(
        self,
        *,
        v: float = 2.0,
        d: float = 1.0,
        K: float = 1.0,
        n: float = 4.0,
        T: float = 1.0,
        tau: float = 0.5,
        steering: float = 0.5,
        start: float = 20.0,
        duration: float = 20.0,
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
            element='loop',
            label=label,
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
        self.v = v
        self.d = d
        self.K = K
        self.n = n
        self.T = T
        self.tau = tau
        self.steering = steering
        self.start = start
        self.duration = duration

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'x': 0.0,
            'e': 0.0,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'v': self.v,
            'd': self.d,
            'K': self.K,
            'n': self.n,
            'T': self.T,
            'tau': self.tau,
            'steering': self.steering,
        }

    def _get_equations(self) -> Equations:
        """Return the synthesis and consumption of the product and the effector response."""
        return {
            'x': lambda s: s.v * s.target.e - s.d * s.target.x,
            'e': lambda s: (self._get_receptor(s) - s.target.e) / s.T,
        }

    def _get_sensitivity(self, s: SimpleNamespace) -> Expression:
        """Return `sensitivity` from the namespace of an equation."""
        return s.K * (1 + s.steering * pulse(s.t, self.start, self.duration))

    def _get_receptor(self, s: SimpleNamespace) -> Expression:
        """Return `receptor` from the namespace of an equation."""
        return 1 / (1 + (s.target.x(t=s.t - s.tau) / self._get_sensitivity(s)) ** s.n)
