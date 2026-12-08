"""Ecology systems: competition, mutualism, and food webs of several species."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.populations import (
    LogisticGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)

WEB_POPULATIONS = {'frogs': 50.0, 'mice': 50.0, 'snakes': 10.0, 'hawks': 5.0}
WEB_GROWTH = {'frogs': (1.0, 100.0), 'mice': (1.2, 100.0)}
WEB_MORTALITY = {'snakes': 0.3, 'hawks': 0.2}
WEB_LINKS = (
    ('snakes', 'frogs', 0.02, 0.01),
    ('snakes', 'mice', 0.01, 0.005),
    ('hawks', 'snakes', 0.01, 0.005),
    ('hawks', 'mice', 0.002, 0.001),
)


class CompetitionInteraction(Interaction):
    """Lotka-Volterra competition of two species for the same resources.

    Each species grows logistically, and the other species fills its carrying capacity in proportion to a competition
    coefficient, `dn1/dt = r1 n1 (1 - (n1 + alpha12 n2) / K1)` and `dn2/dt = r2 n2 (1 - (n2 + alpha21 n1) / K2)`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first population.

        second:
            The path of the second population.

        r1:
            The growth rate of the first population.

        r2:
            The growth rate of the second population.

        K1:
            The carrying capacity of the first population.

        K2:
            The carrying capacity of the second population.

        alpha12:
            The effect of one member of the second population on the first, relative to one of its own.

        alpha21:
            The effect of one member of the first population on the second, relative to one of its own.

    Examples:
        >>> from skcomplex.systems.biology.ecology import CompetitionInteraction
        >>> CompetitionInteraction('competition', first='deer', second='elk', alpha12=0.5).alpha12
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K1: Annotated[float, RealSet.open(0, oo)] = 100.0,
        K2: Annotated[float, RealSet.open(0, oo)] = 100.0,
        alpha12: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        alpha21: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.r1 = r1
        self.r2 = r2
        self.K1 = K1
        self.K2 = K2
        self.alpha12 = alpha12
        self.alpha21 = alpha21

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic rates with the competitor in the crowding term.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        first, second = s.first.x, s.second.x
        self.laws_ = [
            RateLaw(first, s.r1 * first * (1 - (first + s.alpha12 * second) / s.K1)),
            RateLaw(second, s.r2 * second * (1 - (second + s.alpha21 * first) / s.K2)),
        ]


class MutualismInteraction(Interaction):
    """Mutualism with a handling time, where encounters feed both species.

    Each species gains `a b n1 n2 / (1 + a T n)`.

    The benefit to each species saturates with the abundance of its partner, as the handling time `T` limits how much
    of the partner's resource it can use. A handling time of 0 gives the unbounded type I mutualism `a b n1 n2`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first population.

        second:
            The path of the second population.

        a:
            The effective search rate.

        b:
            The rate of encounters.

        handling:
            The handling time `T` of the resource of the partner.

    Examples:
        >>> from skcomplex.systems.biology.ecology import MutualismInteraction
        >>> MutualismInteraction('pollination', first='orchids', second='bees', handling=0.5).handling
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        handling: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.a = a
        self.b = b
        self.handling = handling

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the saturating benefits of both species.

        They are `a b n1 n2 / (1 + a T n2)` and `a b n1 n2 / (1 + a T n1)`.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        first, second = s.first.x, s.second.x
        encounters = s.a * s.b * first * second
        self.laws_ = [
            RateLaw(first, encounters / (1 + s.a * s.handling * second)),
            RateLaw(second, encounters / (1 + s.a * s.handling * first)),
        ]


class CompetitionSystem(BaseSystem):
    """Two species that compete for the same resources.

    They coexist or exclude each other.

    The species coexist at `n1 = (K1 - alpha12 K2) / (1 - alpha12 alpha21)` and `n2 = (K2 - alpha21 K1) / (1 - alpha12
    alpha21)` when both are positive and `alpha12 alpha21 < 1`. Otherwise one species excludes the other. The system has
    the populations `first` and `second`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        first:
            The initial size of the first population.

        second:
            The initial size of the second population.

        r1:
            The growth rate of the first population.

        r2:
            The growth rate of the second population.

        K1:
            The carrying capacity of the first population.

        K2:
            The carrying capacity of the second population.

        alpha12:
            The effect of one member of the second population on the first, relative to one of its own.

        alpha21:
            The effect of one member of the first population on the second, relative to one of its own.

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
        - Lotka 1925
        - Volterra 1926
        - Argun et al. 2021

    Examples:
        >>> from skcomplex.systems.biology.ecology import CompetitionSystem
        >>> CompetitionSystem(alpha12=0.2).prepare().system_.interactions[0].alpha12
        0.2
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('competition', 'ode', 'exclusion')

    def __init__(
        self,
        *,
        first: float = 10.0,
        second: float = 10.0,
        r1: float = 1.0,
        r2: float = 0.8,
        K1: float = 100.0,
        K2: float = 80.0,
        alpha12: float = 0.5,
        alpha21: float = 0.6,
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
        self.r1 = r1
        self.r2 = r2
        self.K1 = K1
        self.K2 = K2
        self.alpha12 = alpha12
        self.alpha21 = alpha21

    def _build_system(self) -> System:
        """Return the system of two species that compete for the same resources.

        They coexist or exclude each other.
        """
        return System(
            self.label,
            elements=[PopulationElement('first', x=self.first), PopulationElement('second', x=self.second)],
            interactions=[
                CompetitionInteraction(
                    'competition',
                    first='first',
                    second='second',
                    r1=self.r1,
                    r2=self.r2,
                    K1=self.K1,
                    K2=self.K2,
                    alpha12=self.alpha12,
                    alpha21=self.alpha21,
                ),
            ],
        )


class MutualismSystem(BaseSystem):
    """Two species that grow logistically and feed each other.

    They can grow above their carrying capacities.

    With a positive handling time the benefit saturates and the populations settle above their capacities. Without it,
    strong mutualism grows without bound. The system has the populations `first` and `second`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        first:
            The initial size of the first population.

        second:
            The initial size of the second population.

        r1:
            The growth rate of the first population.

        r2:
            The growth rate of the second population.

        K1:
            The carrying capacity of the first population alone.

        K2:
            The carrying capacity of the second population alone.

        a:
            The effective search rate.

        b:
            The rate of encounters.

        handling:
            The handling time of the resource of the partner, 0 for type I mutualism.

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
        - May 1981
        - Wright 1989
        - Argun et al. 2021

    Examples:
        >>> from skcomplex.systems.biology.ecology import MutualismSystem
        >>> [interaction.label for interaction in MutualismSystem().prepare().system_.interactions]
        ['growth_first', 'growth_second', 'mutualism']
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('mutualism', 'ode', 'handling time')

    def __init__(
        self,
        *,
        first: float = 10.0,
        second: float = 10.0,
        r1: float = 1.0,
        r2: float = 1.0,
        K1: float = 50.0,
        K2: float = 50.0,
        a: float = 0.1,
        b: float = 0.5,
        handling: float = 0.5,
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
        self.r1 = r1
        self.r2 = r2
        self.K1 = K1
        self.K2 = K2
        self.a = a
        self.b = b
        self.handling = handling

    def _build_system(self) -> System:
        """Return the system of two species that grow logistically and feed each other."""
        return System(
            self.label,
            elements=[PopulationElement('first', x=self.first), PopulationElement('second', x=self.second)],
            interactions=[
                LogisticGrowthInteraction('growth_first', target='first', r=self.r1, K=self.K1),
                LogisticGrowthInteraction('growth_second', target='second', r=self.r2, K=self.K2),
                MutualismInteraction(
                    'mutualism',
                    first='first',
                    second='second',
                    a=self.a,
                    b=self.b,
                    handling=self.handling,
                ),
            ],
        )


class FoodWebsSystem(BaseSystem):
    """A food web of logistic basal species and Lotka-Volterra consumers.

    The basal species grow logistically and the consumers live on Lotka-Volterra predation.

    The default web has frogs and mice at its base, snakes that eat frogs and mice, and hawks that eat snakes and mice.
    Its four species coexist at a stable equilibrium. The system has one population per species.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        populations:
            The initial size of every species by name, or `None` for the default web.

        growth:
            The growth rate and the carrying capacity of every basal species, or `None` for the default web.

        mortality:
            The death rate of every consumer, or `None` for the default web.

        links:
            The links `(predator, prey, a, b)`, with the attack rate `a` and the conversion rate `b`, or `None` for the
            default web.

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
        - Argun et al. 2021
        - Pimm 1982

    Examples:
        >>> from skcomplex.systems.biology.ecology import FoodWebsSystem
        >>> [element.label for element in FoodWebsSystem().prepare().system_.elements]
        ['frogs', 'mice', 'snakes', 'hawks']
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('food web', 'predator-prey', 'ode')

    def __init__(
        self,
        *,
        populations: Mapping[str, float] | None = None,
        growth: Mapping[str, tuple[float, float]] | None = None,
        mortality: Mapping[str, float] | None = None,
        links: Sequence[tuple[str, str, float, float]] | None = None,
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
        self.populations = populations
        self.growth = growth
        self.mortality = mortality
        self.links = links

    def _build_system(self) -> System:
        """Return the system of a food web."""
        populations = self.populations
        growth = self.growth
        mortality = self.mortality
        links = self.links
        populations = WEB_POPULATIONS if populations is None else populations
        growth = WEB_GROWTH if growth is None else growth
        mortality = WEB_MORTALITY if mortality is None else mortality
        links = WEB_LINKS if links is None else links
        interactions: list[BaseInteraction] = [
            LogisticGrowthInteraction(f'growth_{name}', target=name, r=r, K=K) for name, (r, K) in growth.items()
        ]
        interactions += [MortalityInteraction(f'death_{name}', target=name, d=d) for name, d in mortality.items()]
        interactions += [
            PredationInteraction(f'{predator}_eat_{prey}', predator=predator, prey=prey, a=a, b=b)
            for predator, prey, a, b in links
        ]
        return System(
            self.label,
            elements=[PopulationElement(name, x=n) for name, n in populations.items()],
            interactions=interactions,
        )
