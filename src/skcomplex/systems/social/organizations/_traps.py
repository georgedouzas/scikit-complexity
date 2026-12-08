"""Organization systems: Meadows' system traps.

They run from success to the successful to drift to low performance.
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
from ....core.components.laws.utils import distributed_delay, series, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity

ALLOCATION_TABLE = ((0.0, 0.2, 0.5, 0.8, 1.0), (0.0, 0.05, 0.5, 0.95, 1.0))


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
    whole budget and the other one disappears. The book gives the structure only, so the table and the parameters are a
    documented choice.

    The system has the resources `contest.a` and `contest.b` in years, the flows `contest.allocation_a`,
    `contest.allocation_b`, `contest.depreciation_a`, and `contest.depreciation_b`. The observables of the system are
    `contest.success` and `contest.allocation`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import SuccessToTheSuccessfulSystem
        >>> SuccessToTheSuccessfulSystem(a=60.0).prepare().system_.elements[0].a
        60.0
    """

    _horizon = np.arange(201) * 0.5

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
        return s.budget * _get_allocation(s.target)

    @staticmethod
    def _get_allocation_b(s: SimpleNamespace) -> Expression:
        """Return the share of the budget that flows to the second competitor."""
        return s.budget * (1 - _get_allocation(s.target))

    @staticmethod
    def _get_depreciation_a(s: SimpleNamespace) -> Expression:
        """Return the depreciation of the resources of the first competitor.

        The resources depreciate over their lifetime.
        """
        return s.target.a / s.lifetime

    @staticmethod
    def _get_depreciation_b(s: SimpleNamespace) -> Expression:
        """Return the depreciation of the resources of the second competitor.

        The resources depreciate over their lifetime.
        """
        return s.target.b / s.lifetime

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        allocation = Interaction(
            'allocation',
            roles={'target': 'contest'},
            params={'budget': self.budget, 'lifetime': self.lifetime},
            laws=lambda s: [
                RateLaw({s.target.a: +1}, self._get_allocation_a(s), label='allocation_a'),
                RateLaw({s.target.b: +1}, self._get_allocation_b(s), label='allocation_b'),
                RateLaw({s.target.a: -1}, self._get_depreciation_a(s), label='depreciation_a'),
                RateLaw({s.target.b: -1}, self._get_depreciation_b(s), label='depreciation_b'),
            ],
        )
        return System(
            self.label,
            elements=[ContestElement('contest', a=self.a, b=self.b)],
            interactions=[allocation],
        )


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
    structure only, so the parameters are a documented choice.

    The system has the capability `burden.capability` and the intervention `burden.intervention` in years, the flows
    `burden.fixing`, `burden.building`, and `burden.erosion`. The observable of the system is `burden.symptom`.

    `simulate()` runs to time 60 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import ShiftingTheBurdenSystem
        >>> ShiftingTheBurdenSystem(fix_rate=0.0).prepare().system_.get_params()['flows__fix_rate']
        0.0
    """

    _horizon = np.arange(121) * 0.5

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
        return s.fix_rate * _get_symptom(s.target, s)

    @staticmethod
    def _get_building(s: SimpleNamespace) -> Expression:
        """Return the building of capability, the delayed symptom over the build time."""
        return distributed_delay(_get_symptom(s.target, s), conserved=False, time=s.solution_delay) / s.build_time

    @staticmethod
    def _get_erosion(s: SimpleNamespace) -> Expression:
        """Return the erosion of capability by the intervention."""
        return s.erosion * s.target.intervention * s.target.capability

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        burden = BurdenElement('burden', capability=self.capability, intervention=self.intervention)
        flows = Interaction(
            'flows',
            roles={'target': 'burden'},
            params={
                'desired': self.desired,
                'fix_rate': self.fix_rate,
                'build_time': self.build_time,
                'solution_delay': self.solution_delay,
                'erosion': self.erosion,
            },
            laws=lambda s: [
                RateLaw({s.target.intervention: +1}, self._get_fixing(s), label='fixing'),
                RateLaw({s.target.capability: +1}, self._get_building(s), label='building'),
                RateLaw({s.target.capability: -1}, self._get_erosion(s), label='erosion'),
            ],
        )
        return System(self.label, elements=[burden], interactions=[flows])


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
    """Return the stock the first party of the namespace of the system desires, with the parameters of the build."""
    return _get_desired_a(s.race, s.build)


def _observe_desired_b(s: SimpleNamespace) -> Expression:
    """Return the stock the second party of the namespace of the system desires, with the parameters of the build."""
    return _get_desired_b(s.race, s.build)


class EscalationSystem(BaseSystem):
    """Meadows' escalation trap.

    Two parties each want to exceed the other's stock by a margin. Each party sees the stock of the other through an
    information smoothing over the perception delay, wants to hold `1 + margin` times that stock, and builds up the gap
    over the adjustment time. The loop through both stocks is reinforcing, so both stocks grow exponentially at the rate
    `r` that solves `r * adjustment_time = (1 + margin) / (1 + r * perception_delay) - 1`. The book gives the structure
    only, so the parameters are a documented choice.

    The system has the stocks `race.a` and `race.b` in years, and the flows `race.build_a` and `race.build_b`. The
    observables of the system are `race.desired_a` and `race.desired_b`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import EscalationSystem
        >>> EscalationSystem(margin=0.2).prepare().system_.get_params()['build__margin']
        0.2
    """

    _horizon = np.arange(201) * 0.5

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
        race = s.target
        desired = _get_desired_a(race, s)
        return where(desired > race.a, desired - race.a, 0) / s.adjustment_time

    @staticmethod
    def _build_b(s: SimpleNamespace) -> Expression:
        """Return the build-up of the second party toward its desired stock."""
        race = s.target
        desired = _get_desired_b(race, s)
        return where(desired > race.b, desired - race.b, 0) / s.adjustment_time

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        race = ArmsRaceElement('race', a=self.a, b=self.b)
        build = Interaction(
            'build',
            roles={'target': 'race'},
            params={
                'adjustment_time': self.adjustment_time,
                'margin': self.margin,
                'perception_delay': self.perception_delay,
            },
            laws=lambda s: [
                RateLaw({s.target.a: +1}, self._build_a(s), label='build_a'),
                RateLaw({s.target.b: +1}, self._build_b(s), label='build_b'),
            ],
        )
        return System(self.label, elements=[race], interactions=[build])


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
    and the parameters are a documented choice.

    The system has the stock `standoff.stock` and the efforts `standoff.effort_a`, `standoff.effort_b`, and
    `standoff.effort_c`, and the flows `standoff.push`, `standoff.intensify_a`, `standoff.intensify_b`, and
    `standoff.intensify_c`. The observable of the system is `standoff.compromise`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import PolicyResistanceSystem
        >>> PolicyResistanceSystem(strengths=(0.1, 0.0, 0.1)).prepare().system_.get_params()['actions__strength_b']
        0.0
    """

    _horizon = np.arange(201) * 0.5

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
        standoff = s.target
        pulls = (
            PolicyResistanceSystem._pull(standoff.stock, s.goal_a, s.strength_a),
            PolicyResistanceSystem._pull(standoff.stock, s.goal_b, s.strength_b),
            PolicyResistanceSystem._pull(standoff.stock, s.goal_c, s.strength_c),
        )
        return sum(pulls) + standoff.effort_a + standoff.effort_b + standoff.effort_c

    @staticmethod
    def _intensify_a(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the first actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(s.target.stock, s.goal_a, s.strength_a) / s.intensification_time

    @staticmethod
    def _intensify_b(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the second actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(s.target.stock, s.goal_b, s.strength_b) / s.intensification_time

    @staticmethod
    def _intensify_c(s: SimpleNamespace) -> Expression:
        """Return the intensification of the effort of the third actor.

        The effort intensifies while the stock misses its goal.
        """
        return PolicyResistanceSystem._pull(s.target.stock, s.goal_c, s.strength_c) / s.intensification_time

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        standoff = StandoffElement('standoff', stock=self.stock)
        actions = Interaction(
            'actions',
            roles={'target': 'standoff'},
            params={
                'intensification_time': self.intensification_time,
                'goal_a': self.goals[0],
                'goal_b': self.goals[1],
                'goal_c': self.goals[2],
                'strength_a': self.strengths[0],
                'strength_b': self.strengths[1],
                'strength_c': self.strengths[2],
            },
            laws=lambda s: [
                RateLaw({s.target.stock: +1}, self._push(s), label='push'),
                RateLaw({s.target.effort_a: +1}, self._intensify_a(s), label='intensify_a'),
                RateLaw({s.target.effort_b: +1}, self._intensify_b(s), label='intensify_b'),
                RateLaw({s.target.effort_c: +1}, self._intensify_c(s), label='intensify_c'),
            ],
        )
        return System(self.label, elements=[standoff], interactions=[actions])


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
    the book. The book gives the structure only, as a narrative, so the parameters are a documented choice.

    The system has the performance `performance.performance`, the perceived state `performance.perceived`, and the
    desired state `performance.desired`, and the flows `performance.correction`, `performance.perception`, and
    `performance.goal_erosion`. The observable of the system is `performance.discrepancy`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import DriftToLowPerformanceSystem
        >>> DriftToLowPerformanceSystem(absolute=True).prepare().system_.get_params()['flows__erosion']
        0.0
    """

    _horizon = np.arange(201) * 0.5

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
        return (s.target.desired - s.target.performance) / s.correction_time

    @staticmethod
    def _get_perception(s: SimpleNamespace) -> Expression:
        """Return the update of the perceived state toward the biased performance.

        The performance is lowered by the negative bias.
        """
        performance = s.target
        return ((1 - s.bias) * performance.performance - performance.perceived) / s.perception_time

    @staticmethod
    def _get_goal_erosion(s: SimpleNamespace) -> Expression:
        """Return the slip of the desired state toward the perceived state.

        It is zero for absolute standards.
        """
        performance = s.target
        return s.erosion * (performance.perceived - performance.desired) / s.goal_time

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        element = PerformanceElement(
            'performance',
            performance=self.performance,
            perceived=self.performance,
            desired=self.performance,
        )
        flows = Interaction(
            'flows',
            roles={'target': 'performance'},
            params={
                'bias': self.bias,
                'perception_time': self.perception_time,
                'correction_time': self.correction_time,
                'goal_time': self.goal_time,
                'erosion': 0.0 if self.absolute else 1.0,
            },
            laws=lambda s: [
                RateLaw({s.target.performance: +1}, self._get_correction(s), label='correction'),
                RateLaw({s.target.perceived: +1}, self._get_perception(s), label='perception'),
                RateLaw({s.target.desired: +1}, self._get_goal_erosion(s), label='goal_erosion'),
            ],
        )
        return System(self.label, elements=[element], interactions=[flows])
