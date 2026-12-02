"""Market systems: consumers choosing between fair-trade and regular food.

They choose under ethics, budget, and peer influence.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ...general.agents import ChoiceInteraction

OBSERVABLES = (Observable('fair_share', group='consumers', variable='fair'),)


@runtime_checkable
class ConsumerView(AgentViewProtocol, Protocol):
    """Consumer as the shopping rule sees it.

    It holds its choice `fair`, `ethics`, and `budget`, and its parameters. The parameters are the `premium` of fair
    food and the weights `ethics_weight`, `price_weight`, and `social_weight` of the utility.
    """

    fair: float
    ethics: float
    budget: float
    premium: float
    ethics_weight: float
    price_weight: float
    social_weight: float


class ConsumerElement(Element):
    """Consumer who buys fair-trade or regular food.

    It holds an ethical concern, a budget, and the weights of its utility. The utility of fair food is
    `ethics_weight * ethics - price_weight * premium / budget + social_weight * share`, where `share` is the share of
    neighbours who bought fair food in the last step, and the utility of regular food is zero. A consumer whose budget
    does not cover the price `1 + premium` of fair food buys regular food.

    Args:
        label:
            The label of the agent or group.

        fair:
            One when the consumer bought fair food in the last step, zero otherwise.

        ethics:
            The ethical concern of the consumer, between zero and one.

        budget:
            The money the consumer can spend on one unit of food, regular food costing one.

        premium:
            The extra price of fair food over regular food.

        ethics_weight:
            The weight of ethical concern in the utility of fair food.

        price_weight:
            The weight of the premium relative to the budget.

        social_weight:
            The weight of the share of neighbours who buy fair food.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.markets import ConsumerElement
        >>> ConsumerElement('consumers', ethics=0.5, n_members=4).n_members
        4
    """

    _visual = ('agents', {'color_by': 'fair', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        fair: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        ethics: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        budget: Annotated[object, RealSet.closed_open(0, oo)] = 2.0,
        premium: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        ethics_weight: Annotated[object, RealSet.closed_open(0, oo)] = 2.0,
        price_weight: Annotated[object, RealSet.closed_open(0, oo)] = 5.0,
        social_weight: Annotated[object, RealSet.closed_open(0, oo)] = 2.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.fair = fair
        self.ethics = ethics
        self.budget = budget
        self.premium = premium
        self.ethics_weight = ethics_weight
        self.price_weight = price_weight
        self.social_weight = social_weight


class FairFoodSystem(BaseSystem):
    """The choice between fair-trade and regular food of consumers.

    The consumers influence their neighbours. Every consumer, of uniform ethical concern and budget, sits on a cell of a
    grid and every step buys fair or regular food, all at once from the choices of their neighbours in the last step.
    The share of fair food rises with the weight of ethics and falls with the premium, and social influence raises it.

    The choice is the binary logit choice with social interactions of Brock and Durlauf (2001), with a private utility
    of ethics and price and a social utility of the share of neighbours who buy fair food. Neither Ajani's Choice nor
    the Fair Food Program of Chesney (2021) is this model. The system has the group `consumers`, their logit choice
    `shopping`, and the share of fair food `fair_share`.

    Args:
        shape:
            The number of columns and rows of the grid.

        premium:
            The extra price of fair food over regular food, which costs one.

        ethics_weight:
            The weight of ethical concern in the utility of fair food.

        price_weight:
            The weight of the premium relative to the budget.

        social_weight:
            The weight of the share of neighbours who buy fair food.

        intensity:
            The intensity of the logit choice.

        low_budget:
            The lowest budget.

        high_budget:
            The highest budget.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Brock and Durlauf 2001

    Examples:
        >>> from skcomplex.systems.economics.markets import FairFoodSystem
        >>> FairFoodSystem(shape=(5, 4)).prepare().system_.elements[0].n_members
        20
    """

    _topics = ('consumer choice', 'social influence', 'agents', 'grid')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        premium: float = 0.3,
        ethics_weight: float = 2.0,
        price_weight: float = 5.0,
        social_weight: float = 2.0,
        intensity: float = 1.0,
        low_budget: float = 1.0,
        high_budget: float = 3.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50.0,
        dt: float | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.premium = premium
        self.ethics_weight = ethics_weight
        self.price_weight = price_weight
        self.social_weight = social_weight
        self.intensity = intensity
        self.low_budget = low_budget
        self.high_budget = high_budget

    @staticmethod
    def _get_utility(agent: ConsumerView, system: SystemView, option: float) -> float:
        """Return the utility of fair food, option 1, or regular food, option 0.

        It is `-inf` for fair food over budget.
        """
        if option == 0:
            return 0.0
        if agent.budget < 1 + agent.premium:
            return -math.inf
        neighbors = [neighbor for neighbor in agent.get_neighbors() if isinstance(neighbor, ConsumerView)]
        share = sum(neighbor.fair for neighbor in neighbors) / len(neighbors) if neighbors else 0.0
        return float(
            agent.ethics_weight * agent.ethics
            - agent.price_weight * agent.premium / agent.budget
            + agent.social_weight * share,
        )

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        space = LatticeSpace(tuple(self.shape), boundary='periodic', capacity=1)
        x, y = np.array([(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]).T
        consumers = ConsumerElement(
            'consumers',
            ethics=rng.random(size),
            budget=rng.uniform(self.low_budget, self.high_budget, size),
            premium=self.premium,
            ethics_weight=self.ethics_weight,
            price_weight=self.price_weight,
            social_weight=self.social_weight,
            values={'x': x, 'y': y},
            n_members=size,
            space=space,
        )
        choice = ChoiceInteraction(
            'shopping',
            target='consumers',
            state='fair',
            options=(0, 1),
            utility=self._get_utility,
            intensity=self.intensity,
            schedule='synchronous',
        )
        self.system_ = System(
            self.label,
            elements=[consumers],
            interactions=[choice],
            space=space,
        )
