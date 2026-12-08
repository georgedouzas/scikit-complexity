"""Markets systems: customers who choose between two shops of perishable goods.

They choose by their past satisfaction.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import networkx as nx
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ...general.agents import ChoiceInteraction, MovementInteraction
from ..common.learning import PayoffLearningInteraction

N_SHOPS = 2
PHASE = 'visit'


@runtime_checkable
class CustomerView(AgentViewProtocol, Protocol):
    """Customer as its rules see it.

    It holds its satisfactions `s1` and `s2`, its `shop`, and `freshness`.
    """

    s1: float
    s2: float
    shop: float
    freshness: float


class CustomerElement(Element):
    """Customer who remembers how satisfied it was with each of two shops.

    The satisfaction is with the products of the shops. The customer visits the shop `k` of larger satisfaction `S_k`
    more often, with the logit utility `S_k / temperature` of the temperature the choice holds, and holds the freshness
    of the product it bought last.

    Args:
        label:
            The label of the agent or group.

        s1:
            The satisfaction with the first shop.

        s2:
            The satisfaction with the second shop.

        shop:
            The index of the shop the customer visits, 0 or 1.

        freshness:
            The freshness of the product the customer bought last.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import CustomerElement
        >>> CustomerElement('customers', s1=0.5, s2=0.5, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        s1: object = 0.5,
        s2: object = 0.5,
        shop: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        freshness: Annotated[object, RealSet.closed(0, 1)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.s1 = s1
        self.s2 = s2
        self.shop = shop
        self.freshness = freshness

    @staticmethod
    def get_utility(agent: CustomerView, system: SystemView, option: float) -> float:
        """Return the utility `S_k / temperature` of visiting shop `k`.

        Args:
            agent:
                The customer.

            system:
                The system view of the choice, whose parameter `temperature` divides the satisfaction.

            option:
                The index of the shop.

        Returns:
            utility:
                The satisfaction with the shop divided by the temperature.
        """
        return (agent.s1 if option == 0 else agent.s2) / system.get_parameter('temperature')

    @staticmethod
    def get_destination(agent: AgentViewProtocol, system: SystemViewProtocol) -> int | None:
        """Return the node of the shop the customer chose.

        Args:
            agent:
                The customer.

            system:
                The system view of the movement.

        Returns:
            node:
                The node of the shop, or `None` to stay for an agent that is not a customer.
        """
        return int(agent.shop) if isinstance(agent, CustomerView) else None

    @staticmethod
    def get_payoff(agent: CustomerView, system: SystemView, option: int) -> float:
        """Return the freshness of the product the customer bought last.

        It is the payoff of the shop it visited.

        Args:
            agent:
                The customer.

            system:
                The system view of the reinforcement.

            option:
                The index of the shop the customer visited.

        Returns:
            freshness:
                The freshness of the product.
        """
        return agent.freshness

    @staticmethod
    def get_preference(agent: SimpleNamespace) -> float:
        """Return `p_1 - p_2 = tanh((S_1 - S_2) / 2T)`.

        It is how much more likely the customer visits the first shop.

        Args:
            agent:
                The values of the customer, beside the system, whose choice holds the temperature `T`.

        Returns:
            preference:
                The difference of the probabilities of visiting the first and the second shop.
        """
        return float(np.tanh((agent.s1 - agent.s2) / (2 * agent.choice.temperature)))


OBSERVABLES = (Observable('m', group='customers', expression=CustomerElement.get_preference),)


@runtime_checkable
class ProductView(AgentViewProtocol, Protocol):
    """Product as the purchase sees it, with the time it was `shelved`."""

    shelved: float


class ProductElement(Element):
    """Product on the shelf of a shop, which ages from the time it was shelved.

    Its freshness is `exp(-age / tau_a)`, with the time `tau_a` over which it ages, which the purchase holds.

    Args:
        label:
            The label of the agent or group.

        shelved:
            The time at which the product was put on the shelf.

        values:
            Further values by name, such as the `node` of the shop of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The network whose nodes are the shops, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.markets import ProductElement
        >>> ProductElement('products', values={'node': [0, 0, 1, 1]}, n_members=4).n_members
        4
    """

    def __init__(
        self,
        label: str,
        *,
        shelved: object = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.shelved = shelved


class PerishableGoodsDuopolySystem(BaseSystem):
    """Customers who choose between two shops of perishable goods.

    They prefer the one that sold fresher goods. Each shop holds `stock` products per customer, and every sale replaces
    a product with a fresh one, so the shop with more customers sells fresher goods and attracts more customers. With
    the control parameter `R = 2 stock / tau_a`, the symmetric state `m = p_1 - p_2 = 0` loses its stability below the
    temperature `T_c = R / (1 + R)^2`, and one shop takes most customers. The transition is continuous for
    `R > sqrt(3) - 1` and discontinuous below. One unit of time is `N` visits by customers drawn with replacement. A
    visited customer chooses a shop with the probability `1 / (1 + exp(-(S_1 - S_2) / temperature))` for the first
    one, moves to it, buys a random product of age `tau`, of freshness `h = exp(-tau / tau_a)`, which the shop
    replaces with a fresh one, and updates its satisfaction with that shop alone to `alpha S + (1 - alpha) h`. The
    shops are the two nodes of a network on which their products stand.

    The system has the groups `customers` and `products`, and the asymmetry `m` of the probabilities of visiting the two
    shops.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        n_customers:
            The number of customers `N`.

        stock:
            The number of products of each shop per customer.

        temperature:
            The temperature of the choice, the randomness of the customers.

        alpha:
            The memory of the satisfaction, between 0 and 1.

        tau_a:
            The time over which the products age.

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
        - Bertin 2021
        - Bouchaud 2013

    Examples:
        >>> from skcomplex.systems.economics.markets import PerishableGoodsDuopolySystem
        >>> PerishableGoodsDuopolySystem(n_customers=20).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 300.0

    _topics = ('agents', 'discrete choice', 'symmetry breaking', 'phase transition', 'retail')

    def __init__(
        self,
        *,
        n_customers: int = 200,
        stock: float = 0.5,
        temperature: float = 0.1,
        alpha: float = 0.9,
        tau_a: float = 1.0,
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
        self.n_customers = n_customers
        self.stock = stock
        self.temperature = temperature
        self.alpha = alpha
        self.tau_a = tau_a

    def _check(self) -> None:
        """Raise an error for a temperature that is not positive.

        Raises:
            ValidationError:
                The temperature is not positive.
        """
        super()._check()
        if not self.temperature > 0:
            error_msg = (
                f'The temperature of PerishableGoodsDuopolySystem {self.label!r} is {self.temperature!r}. '
                'Give a positive number.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _buy(customer: CustomerView, system: SystemView) -> None:
        """Buy a random product of the shop of a customer, which the shop replaces with a fresh one.

        The customer takes the freshness `exp(-(t - shelved) / tau_a)` of the product, and the shelving time of the
        product is reset to the time of the sale.
        """
        groups = set(system.get_groups('products'))
        products = [other for other in customer.get_agents_here() if other.group in groups]
        if len(products) > 1:
            products = [products[int(index)] for index in system.random_state.permutation(len(products))[:1]]
        for product in products:
            if customer.alive and product.alive and isinstance(product, ProductView):
                restock = float(product.shelved - system.time)
                ageing = system.get_parameter('tau_a')
                fresh = float(np.exp(-(system.time - product.shelved) / ageing)) - customer.freshness
                product.shelved -= restock
                customer.freshness += fresh

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        shelf = max(round(self.stock * self.n_customers), 1)
        space = NetworkSpace(nx.empty_graph(N_SHOPS))
        satisfaction = 0.5 + 0.01 * rng.standard_normal((N_SHOPS, self.n_customers))
        choice = ChoiceInteraction(
            'choice',
            target='customers',
            state='shop',
            options=tuple(float(shop) for shop in range(N_SHOPS)),
            utility=CustomerElement.get_utility,
            schedule='member',
            phase=PHASE,
            params={'temperature': self.temperature},
        )
        movement = MovementInteraction(
            'movement',
            target='customers',
            step=CustomerElement.get_destination,
            schedule='member',
            phase=PHASE,
        )
        purchase = Interaction(
            'purchase',
            roles={'target': 'customers', 'products': 'products'},
            params={'tau_a': self.tau_a},
            laws=lambda s: [UpdateLaw(s.target, PerishableGoodsDuopolySystem._buy, phase=PHASE)],
        )
        satisfaction_update = PayoffLearningInteraction(
            'satisfaction',
            target='customers',
            scores=('s1', 's2'),
            payoff=CustomerElement.get_payoff,
            rate=1 - self.alpha,
            chosen='shop',
            schedule='member',
            phase=PHASE,
        )
        return System(
            self.label,
            elements=[
                CustomerElement(
                    'customers',
                    s1=satisfaction[0],
                    s2=satisfaction[1],
                    n_members=self.n_customers,
                ),
                ProductElement(
                    'products',
                    values={'node': np.repeat(np.arange(N_SHOPS), shelf)},
                    n_members=N_SHOPS * shelf,
                    space=space,
                ),
            ],
            interactions=[choice, movement, purchase, satisfaction_update],
            space=space,
            solver=MesaSolver(phases={PHASE: {'activation': 'visits', 'groups': ('customers',)}}),
        )
