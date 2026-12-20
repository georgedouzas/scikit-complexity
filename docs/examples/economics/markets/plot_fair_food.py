"""
# Fair-trade food choice with peer influence

Consumers on a grid choose between fair-trade and regular food from its price, their budget, their ethical concern,
and what their neighbours bought. Fair food spreads in clusters, and its share falls as its price premium rises,
less so when consumers follow their neighbours.
"""

# %%
# Four hundred consumers of uniform ethical concern and budgets between 1 and 3 fill a 20 by 20 torus. Regular food
# costs 1 and fair food `1 + premium`. Every step, all at once, a consumer who can afford fair food buys it with the
# logit probability of the utility `2 ethics - 5 premium / budget + 2 share`, where `share` is the share of its eight
# neighbours who bought it the step before. The agents view shows the buyers of fair food (yellow) and of regular food
# (purple).

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from scipy.special import expit

from shared.checks import check_system, expect_error
from shared.general.agents import ChoiceInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

OBSERVABLES = (Observable('fair_share', group='consumers', variable='fair'),)


@runtime_checkable
class ConsumerView(AgentViewProtocol, Protocol):
    """Consumer as the shopping rule sees it.

    It holds its choice `fair`.
    """

    fair: float


class ConsumerElement(Element):
    """Consumer who buys fair-trade or regular food.

    It holds its choice, and the shopping holds the ethical concern and the budget of every consumer, the premium, and
    the weights of the utility. The utility of fair food is `ethics_weight * ethics - price_weight * premium / budget +
    social_weight * share`, where `share` is the share of neighbours who bought fair food in the last step, and the
    utility of regular food is zero. A consumer whose budget does not cover the price `1 + premium` of fair food buys
    regular food.

    Args:
        label:
            The label of the agent or group.

        fair:
            One when the consumer bought fair food in the last step, zero otherwise.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'fair', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        fair: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.fair = fair


class FairFoodSystem(BaseSystem):
    """The choice between fair-trade and regular food of consumers.

    The consumers influence their neighbours. Every consumer, of uniform ethical concern and budget, sits on a cell of a
    grid and every step buys fair or regular food, all at once from the choices of their neighbours in the last step.
    The share of fair food rises with the weight of ethics and falls with the premium, and social influence raises it.

    The choice is the binary logit choice with social interactions of Brock and Durlauf (2001), with a private utility
    of ethics and price and a social utility of the share of neighbours who buy fair food. Neither Ajani's Choice nor
    the Fair Food Program of Chesney (2021) is this model. The system has the group `consumers`, their logit choice
    `shopping`, which holds the ethical concern `ethics` and the budget `budget` of every consumer, and the share of
    fair food `fair_share`.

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

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Brock and Durlauf 2001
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
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.shape = shape
        self.premium = premium
        self.ethics_weight = ethics_weight
        self.price_weight = price_weight
        self.social_weight = social_weight
        self.intensity = intensity
        self.low_budget = low_budget
        self.high_budget = high_budget

    def _check(self) -> None:
        """Raise an error for a negative premium or weight.

        Raises:
            ValidationError:
                The premium or a weight of the utility is negative, named in the message.
        """
        super()._check()
        weights = (
            ('premium', self.premium),
            ('ethics_weight', self.ethics_weight),
            ('price_weight', self.price_weight),
            ('social_weight', self.social_weight),
        )
        for name, value in weights:
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _get_utility(agent: ConsumerView, system: SystemView, option: float) -> float:
        """Return the utility of fair food, option 1, or regular food, option 0.

        It is `-inf` for fair food over budget.
        """
        if option == 0:
            return 0.0
        premium = system.get_parameter('premium')
        budget = system.get_parameter('budget', agent)
        if budget < 1 + premium:
            return -math.inf
        neighbors = [neighbor for neighbor in agent.get_neighbors() if isinstance(neighbor, ConsumerView)]
        share = sum(neighbor.fair for neighbor in neighbors) / len(neighbors) if neighbors else 0.0
        return float(
            system.get_parameter('ethics_weight') * system.get_parameter('ethics', agent)
            - system.get_parameter('price_weight') * premium / budget
            + system.get_parameter('social_weight') * share,
        )

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        space = LatticeSpace(tuple(self.shape), boundary='periodic', capacity=1)
        x, y = np.array([(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]).T
        ethics = rng.random(size)
        budget = rng.uniform(self.low_budget, self.high_budget, size)
        consumers = ConsumerElement(
            'consumers',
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
            params={
                'premium': self.premium,
                'ethics_weight': self.ethics_weight,
                'price_weight': self.price_weight,
                'social_weight': self.social_weight,
                'ethics': ethics,
                'budget': budget,
            },
            per_member={'ethics': 'target', 'budget': 'target'},
        )

        return System(
            self.label,
            elements=[consumers],
            interactions=[choice],
            space=space,
        )


SYSTEM = 'fair_food'

system = FairFoodSystem(shape=(20, 20), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=30)

# %%
# Price premium and social influence
# ----------------------------------
# Without social influence the consumers choose independently, so the expected share of fair food is the mean over
# consumers of `1(budget >= 1 + premium) / (1 + exp(-(2 ethics - 5 premium / budget)))`, computed from the drawn
# ethics and budgets. Simulations without influence should follow this curve, and with influence the share should be
# higher at every premium, since buyers of fair food make it more attractive to their neighbours.

params = system.system_.get_params()
ethics, budgets = params['shopping__ethics'], params['shopping__budget']
premiums = np.linspace(0.0, 1.0, 5)
fine = np.linspace(0.0, 1.0, 101)
expected = [np.mean((budgets >= 1 + premium) * expit(2 * ethics - 5 * premium / budgets)) for premium in fine]
shares = {}
for social_weight in (0.0, 2.0):
    shares[social_weight] = [
        FairFoodSystem(premium=premium, social_weight=social_weight, random_state=0)
        .prepare()
        .simulate(horizon=15)
        .get_values('fair_share')[-5:]
        .mean()
        for premium in premiums
    ]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(fine, expected, color='black', linestyle='--', label='independent choice, theory')
ax.plot(premiums, shares[0.0], 'o', label='simulation, no influence')
ax.plot(premiums, shares[2.0], 's', label='simulation, social influence 2')
ax.set_xlabel('price premium of fair food')
ax.set_ylabel('share of fair food')
ax.set_title('Fair food loses buyers as its premium rises')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the fair share rises with ethics and influence and falls with the premium,
# the shopping holds the premium and the budgets, and a negative weight is rejected.


def _fair_share(**kwargs):
    """Return the mean share of fair food over the last steps of a run."""
    run = FairFoodSystem(shape=(12, 12), **kwargs, random_state=0).prepare().simulate(horizon=25)
    return run.get_values('fair_share')[-10:].mean()


check_system(FairFoodSystem(shape=(20, 20), random_state=0))

base = _fair_share()
assert _fair_share(ethics_weight=4.0) > base + 0.05
assert _fair_share(premium=0.8) < base - 0.05
assert _fair_share(social_weight=0.0) < base - 0.05

built = FairFoodSystem(shape=(6, 6), random_state=0).prepare().system_
assert built.get_params()['shopping__premium'] == 0.3
assert built.set_params(shopping__premium=100.0).prepare().simulate(horizon=3).get_values('fair_share')[1:].max() == 0

with expect_error(ValidationError, 'social_weight'):
    FairFoodSystem(social_weight=-1.0).prepare()

built = FairFoodSystem(shape=(6, 6), premium=0.5, random_state=0).prepare().system_
assert built.get_params()['shopping__budget'].shape == (36,)
poor = built.set_params(shopping__budget=np.full(36, 1.2)).prepare().simulate(horizon=3)
assert poor.get_values('fair_share')[1:].max() == 0.0
