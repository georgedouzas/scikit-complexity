"""Adaptivity, the costs of three responses to recurring demands.

The responses are stimulus-response, adaptive response, and anticipation.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import pulse_train, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction

STRATEGIES = {'stimulus-response': (0.0, 0.0), 'adaptive': (0.5, 0.0), 'anticipatory': (0.5, 0.5)}


class AdaptiveResponderElement(Element):
    """System that counters episodes of demand on a critical parameter.

    It pays for its response in four costs.

    The excursion of the critical parameter follows `de/dt = (1 - a) s(t) - c e - k0 e`, where the stimulus `s` is a
    train of episodes of height `height` and width `width` every `period` from `start`, `c e` is the response of a
    mechanism of capacity `c`, and `a` is the share of every episode that anticipation avoids. The capacity grows with
    the demand and decays to its baseline, `dc/dt = eta e^2 - (c - c0) / tau`, and the response draws the reserves,
    which are restored, `dS/dt = -c e + kappa (1 - S)`. The four costs of Mobus accumulate as stocks: the response cost
    is the response effort `c e`, the restore cost the work `price kappa (1 - S)` of refilling the reserves, the repair
    cost `repair (e - theta)` while the excursion exceeds the damage threshold `theta`, and the preparedness cost the
    upkeep `upkeep (c - c0 + a)` of the extra capacity and of the anticipation.

    The element holds the states and has no laws of its own. The interactions of `AdaptiveResponseCostsSystem` hold the
    parameters.

    Args:
        label:
            The label of the system.

        e:
            The initial excursion of the critical parameter.

        c:
            The initial capacity of the response.

        S:
            The initial reserves, 1 when full.

        response_cost:
            The initial response cost.

        restore_cost:
            The initial restore cost.

        repair_cost:
            The initial repair cost.

        prepare_cost:
            The initial preparedness cost.

    Examples:
        >>> from skcomplex.systems.biology.physiology import AdaptiveResponderElement
        >>> AdaptiveResponderElement('organism').e
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        e: float = 0.0,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        S: float = 1.0,
        response_cost: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        restore_cost: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        repair_cost: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        prepare_cost: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.e = e
        self.c = c
        self.S = S
        self.response_cost = response_cost
        self.restore_cost = restore_cost
        self.repair_cost = repair_cost
        self.prepare_cost = prepare_cost


class AdaptiveResponseCostsSystem(BaseSystem):
    """A system that meets recurring demands, by response or by anticipation.

    It meets them by stimulus-response, adaptive response, or anticipation.

    Episodes of demand push a critical parameter away from its norm, and the system counters them, after Mobus. A
    stimulus-response keeps its baseline capacity, so large episodes overshoot the damage threshold and cost repairs. An
    adaptive response builds capacity under repeated demand and loses it when demand stops, at the price of its upkeep.
    An anticipatory response also predicts every episode and avoids half of it. Mobus's objective is the sum of the
    response, restore, and repair costs over the episodes, with the preparedness cost amortized over them: adaptive
    response lowers it below stimulus-response by avoiding repairs, and anticipation lowers it further by cutting the
    response it needs. The system has the excursion `organism.e`, the capacity `organism.c`, the reserves `organism.S`,
    and the costs `organism.response_cost`, `organism.restore_cost`, `organism.repair_cost`, and
    `organism.prepare_cost`.

    `simulate()` runs to time 200 in frames 0.1 apart by default.

    Args:
        strategy:
            `'stimulus-response'`, `'adaptive'`, or `'anticipatory'`.

        height:
            The height of the episodes of demand.

        width:
            The duration of the episodes.

        period:
            The time between the starts of episodes.

        c0:
            The baseline capacity.

        tau:
            The time over which unused capacity decays.

        k0:
            The homeostatic relaxation rate of the excursion.

        kappa:
            The rate of restoring the reserves.

        price:
            The cost of restoring a unit of reserves.

        theta:
            The excursion above which damage accrues.

        repair:
            The repair cost per unit of excursion above the threshold and per unit time.

        upkeep:
            The cost per unit time of a unit of extra capacity or of anticipation.

        start:
            The start of the first episode.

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

    Raises:
        ValidationError:
            The strategy is unknown.

    References:
        - Mobus 2022
        - Mobus 1999

    Examples:
        >>> from skcomplex.systems.biology.physiology import AdaptiveResponseCostsSystem
        >>> built = AdaptiveResponseCostsSystem(strategy='stimulus-response').prepare().system_
        >>> built.get_params()['capacity_growth__eta']
        0.0
    """

    _horizon = np.arange(2001) * 0.1

    _topics = ('adaptation', 'anticipation', 'homeostasis', 'costs', 'stocks and flows', 'ode')

    def __init__(
        self,
        *,
        strategy: str = 'adaptive',
        height: float = 1.0,
        width: float = 2.0,
        period: float = 10.0,
        c0: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        tau: Annotated[float, RealSet.open(0, oo)] = 50.0,
        k0: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        kappa: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        price: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        theta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        repair: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        upkeep: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        start: float = 1.0,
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
        self.strategy = strategy
        self.height = height
        self.width = width
        self.period = period
        self.c0 = c0
        self.tau = tau
        self.k0 = k0
        self.kappa = kappa
        self.price = price
        self.theta = theta
        self.repair = repair
        self.upkeep = upkeep
        self.start = start

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.strategy not in STRATEGIES:
            error_msg = (
                f'AdaptiveResponseCostsSystem {self.label!r}: unknown strategy {self.strategy!r}. Use one of '
                f'{", ".join(STRATEGIES)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system, a system that meets recurring demands by stimulus-response."""
        eta, anticipation = STRATEGIES[self.strategy]
        organism = AdaptiveResponderElement('organism')
        interactions = [
            Interaction(
                'stimulus',
                roles={'target': 'organism'},
                params={
                    'period': self.period,
                    'width': self.width,
                    'height': self.height,
                    'start': self.start,
                    'anticipation': anticipation,
                },
                laws=lambda s: [
                    RateLaw(
                        s.target.e,
                        (1 - s.anticipation) * pulse_train(s.t, s.period, s.width, s.height, start=s.start),
                    ),
                ],
            ),
            ReactionInteraction(
                'effort',
                target='organism',
                reactants={'e': 1, 'S': 1},
                products={'response_cost': 1},
                propensity=lambda s: s.target.c * s.target.e,
            ),
            ReactionInteraction(
                'effort_decay',
                target='organism',
                reactants={'e': 1},
                k=self.k0,
            ),
            Interaction(
                'capacity_growth',
                roles={'target': 'organism'},
                params={'eta': eta},
                laws=lambda s: [RateLaw(s.target.c, s.eta * s.target.e**2)],
            ),
            Interaction(
                'capacity_relaxation',
                roles={'target': 'organism'},
                params={'c0': self.c0, 'tau': self.tau},
                laws=lambda s: [RateLaw(s.target.c, (s.c0 - s.target.c) / s.tau)],
            ),
            Interaction(
                'restoration',
                roles={'target': 'organism'},
                params={'kappa': self.kappa},
                laws=lambda s: [RateLaw(s.target.S, s.kappa * (1 - s.target.S))],
            ),
            Interaction(
                'restoration_cost',
                roles={'target': 'organism'},
                params={'price': self.price},
                laws=lambda s: [RateLaw(s.target.restore_cost, s.price * s.restoration.kappa * (1 - s.target.S))],
            ),
            Interaction(
                'repair_cost',
                roles={'target': 'organism'},
                params={'repair': self.repair, 'theta': self.theta},
                laws=lambda s: [
                    RateLaw(
                        s.target.repair_cost,
                        s.repair * where(s.target.e > s.theta, s.target.e - s.theta, 0),
                    ),
                ],
            ),
            Interaction(
                'preparation_cost',
                roles={'target': 'organism'},
                params={'upkeep': self.upkeep, 'anticipation': anticipation},
                laws=lambda s: [
                    RateLaw(
                        s.target.prepare_cost,
                        s.upkeep * (s.target.c - s.capacity_relaxation.c0 + s.anticipation),
                    ),
                ],
            ),
        ]
        return System(self.label, elements=[organism], interactions=interactions)
