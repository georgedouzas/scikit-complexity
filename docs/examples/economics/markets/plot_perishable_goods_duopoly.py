"""
# Perishable goods duopoly

The asymmetry `m = p_1 - p_2` of the shares of two shops of perishable goods grows from zero until one shop takes most
of the 200 customers: below the critical temperature the shop with more customers sells fresher goods and draws even
more customers.
"""

# %%
# The example builds `PerishableGoodsDuopolySystem` with half a product per customer in each shop and products that age
# over one unit of time, so the control parameter is `R = 1` and the critical temperature `T_c = R / (1 + R)^2 = 0.25`.
# The customers choose at the temperature 0.1. The two shops are the isolated nodes of a network, so the customers are
# not drawn in space: the blueprint shows the time series of `m` and, below it, the shares of customers at each shop,
# which the example computes from the trajectory and logs after the run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.economics.learning import PayoffLearningInteraction
from shared.general.agents import ChoiceInteraction, MovementInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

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
        super().__init__(label)
        self.n_members = n_members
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
                The system view of the choice, whose constant `temperature` divides the satisfaction.

            option:
                The index of the shop.

        Returns:
            utility:
                The satisfaction with the shop divided by the temperature.
        """
        return (agent.s1 if option == 0 else agent.s2) / system.get_constant('temperature')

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

        states:
            The values the rules change, the time `shelved` at which the product was put on the shelf.

        constants:
            Further values by name, such as the `node` of the shop of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The network whose nodes are the shops, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        states: Mapping[str, object] | None = None,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, constants=constants, space=space)
        self.n_members = n_members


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
    """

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
                ageing = system.get_constant('tau_a')
                fresh = float(np.exp(-(system.time - product.shelved) / ageing)) - customer.freshness
                product.shelved -= restock
                customer.freshness += fresh

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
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
            constants={'temperature': self.temperature},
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
            constants={'tau_a': self.tau_a},
            laws=lambda s: [
                DynamicLaw(target=s.get_value('customers'), update=PerishableGoodsDuopolySystem._buy, label=PHASE),
            ],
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
            components=[
                CustomerElement(
                    'customers',
                    s1=satisfaction[0],
                    s2=satisfaction[1],
                    n_members=self.n_customers,
                ),
                ProductElement(
                    'products',
                    states={'shelved': 0.0},
                    constants={'node': np.repeat(np.arange(N_SHOPS), shelf)},
                    n_members=N_SHOPS * shelf,
                    space=space,
                ),
                choice,
                movement,
                purchase,
                satisfaction_update,
            ],
            space=space,
            solver=MesaSolver(phases={PHASE: {'laws': [PHASE], 'activation': 'visits', 'groups': ('customers',)}}),
        )


SYSTEM = 'perishable_goods_duopoly'
CONTROL = 1.0
CRITICAL = CONTROL / (1 + CONTROL) ** 2
SHOPS = (0, 1)
COLORS = ((31, 119, 180), (255, 127, 14))


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/m', name='asymmetry m', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(origin='/shares', name='shares of customers', axis_x=rrb.TimeAxis(view_range=whole_run)),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = PerishableGoodsDuopolySystem(n_customers=200, stock=0.5, tau_a=1.0, temperature=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=300, observers=[observer])
shops = np.array([trajectory.get_agents('customers', frame).values['shop'] for frame in range(len(trajectory.times))])
for shop, color in zip(SHOPS, COLORS, strict=True):
    observer.recording_.log(
        f'shares/shop_{shop + 1}',
        rr.SeriesLines(colors=[color], names=f'shop {shop + 1}'),
        static=True,
    )
    observer.recording_.send_columns(
        f'shares/shop_{shop + 1}',
        indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
        columns=rr.Scalars.columns(scalars=(shops == shop).mean(axis=1)),
    )
observer.recording_.flush()

# %%
# Symmetry breaking against the temperature
# -----------------------------------------
# The mean-field equation of the representative customer, `dm/dt ~ T ln((1 - m) / (1 + m)) + h_1 - h_2` with the
# freshness `h_j = 1 / (1 + R / (1 +- m))`, has the stable root `m = 0` above `T_c` and a pair of roots `+-m*` below
# it, which grow continuously from zero since `R > sqrt(3) - 1`. The stationary asymmetry of runs of 100 customers at a
# range of temperatures should follow `m*`, slightly below it from the noise of the finite number of customers, and
# further below it slightly under `T_c`, where the slow growth of `m` has not ended within a run.


def mean_field_asymmetry(temperature):
    """Return the stable asymmetry of the mean-field equation at a temperature."""
    if temperature >= CRITICAL:
        return 0.0

    def drift(m):
        return temperature * np.log((1 - m) / (1 + m)) + 1 / (1 + CONTROL / (1 + m)) - 1 / (1 + CONTROL / (1 - m))

    return brentq(drift, 1e-6, 1 - 1e-12)


temperatures = np.linspace(0.3, 1.6, 6) * CRITICAL
asymmetries = []
for temperature in temperatures:
    system_system = PerishableGoodsDuopolySystem(n_customers=100, temperature=temperature, random_state=1)
    run = system_system.prepare().simulate(horizon=300)
    asymmetries.append(np.abs(run.get_values('m')[-100:]).mean())
grid = np.linspace(0.2, 1.7, 200) * CRITICAL

fig, (series, transition) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('m'))
series.axhline(mean_field_asymmetry(0.1), color='black', linestyle='--', label='+-m* of mean field')
series.axhline(-mean_field_asymmetry(0.1), color='black', linestyle='--')
series.set_xlabel('time')
series.set_ylabel('asymmetry m')
series.set_title('One shop takes the customers at T = 0.1')
series.legend()
transition.plot(temperatures / CRITICAL, asymmetries, 'o', label='simulated')
transition.plot(grid / CRITICAL, [mean_field_asymmetry(value) for value in grid], color='black', label='mean field')
transition.set_xlabel('T / T_c')
transition.set_ylabel('stationary |m|')
transition.set_title('Continuous symmetry breaking at R = 1')
transition.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, one shop takes most customers below `T_c = R / (1 + R)^2` at the asymmetry
# of the mean field and both share them above it, and the asymmetry reads the temperature of the choice.

check_system(PerishableGoodsDuopolySystem(n_customers=200, stock=0.5, tau_a=1.0, temperature=0.1, random_state=0))


def _asymmetry_at_mean_field(temperature, control):
    """Return the stable asymmetry of the mean-field equation (4.48) of the perishable goods system."""

    def drift(m):
        return temperature * np.log((1 - m) / (1 + m)) + 1 / (1 + control / (1 + m)) - 1 / (1 + control / (1 - m))

    return brentq(drift, 1e-6, 1 - 1e-12)


control = 1.0
critical = control / (1 + control) ** 2
for ratio in (0.5, 2.0):
    duopoly = (
        PerishableGoodsDuopolySystem(
            n_customers=200,
            stock=0.5,
            tau_a=1.0,
            temperature=ratio * critical,
            random_state=0,
        )
        .prepare()
        .system_
    )
    asymmetry = np.abs(duopoly.set_params(random_state=0).prepare().simulate(horizon=300).get_values('m')[-50:]).mean()
    if ratio < 1:
        assert abs(asymmetry - _asymmetry_at_mean_field(ratio * critical, control)) <= 0.1
    else:
        assert asymmetry < 0.05

built = PerishableGoodsDuopolySystem(n_customers=50, temperature=0.1, random_state=0).prepare().system_
for temperature in (0.1, 0.01):
    chosen = built.set_params(choice__temperature=temperature).prepare().simulate(horizon=1)
    customers = chosen.get_agents('customers', 0).values
    expected = np.mean(np.tanh((customers['s1'] - customers['s2']) / (2 * temperature)))
    assert math.isclose(chosen.get_values('m')[0], expected, rel_tol=1e-6)

with expect_error(ValidationError, 'temperature'):
    PerishableGoodsDuopolySystem(temperature=0.0).prepare()
