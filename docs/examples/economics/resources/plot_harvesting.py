"""
# Harvesting

A socio-ecological co-simulation: a village of farmer agents harvests a resource that regrows logistically, coupled
to it through the size of the village. Each farmer takes a fixed share of the stock, so the stock settles where
regrowth balances the harvest, lower the more farmers there are, and collapses once the total effort exceeds the
growth rate. The sustained harvest peaks at an intermediate village size, the maximum sustainable yield.
"""

# %%
# Ten farmers each harvest 5 percent of the stock a year from a resource with growth rate `r = 1` and carrying
# capacity `K = 1000`. The total effort `0.5 = r / 2` is the effort of the maximum sustainable yield, and the
# blueprint shows the stock falling from its carrying capacity to the equilibrium `K (1 - E / r) = 500`.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import BaseSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class StockElement(Element):
    """Renewable stock `n`.

    `StockGrowthInteraction` grows it logistically, with the growth rate `r` and the carrying capacity `K` it holds.

    Args:
        label:
            The label of the stock.

        n:
            The initial stock.
    """

    def __init__(self, label: str, *, n: Annotated[object, RealSet.closed_open(0, oo)] = 1000.0) -> None:
        super().__init__(label)
        self.n = n


class StockGrowthInteraction(Interaction):
    """Logistic growth of a renewable stock, `n' = r n (1 - n / K)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the stock.

        r:
            The intrinsic growth rate.

        K:
            The carrying capacity.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.open(0, oo)] = 1000.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r
        self.K = K

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic growth of the stock.

        Args:
            context:
                The namespace of the stock.
        """
        super()._prepare(context)
        stock = context.get_value(self.target)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=stock.n, rate=context.get_value('r') * stock.n * (1 - stock.n / context.get_value('K'))),
        ]


class FarmerView(AgentViewProtocol, Protocol):
    """Farmer as its catch rule sees it: its `wealth`."""

    wealth: float


class FarmerElement(Element):
    """Farmer who adds the catch of every step to its wealth, by `CatchInteraction`.

    Args:
        label:
            The label of the agent or group.

        wealth:
            The initial wealth.

        constants:
            Further values by name, or `None` for none.

        n_members:
            The number of farmers, or `None` for one.

        space:
            The space of the farmers, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        wealth: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.wealth = wealth


class CatchInteraction(Interaction):
    """Catch of every farmer, who adds the effort times the resource stock to its wealth.

    The farmers read the stock from another subsystem at its last synchronisation point.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of farmers.

        resource:
            The dotted name of the resource stock.

        effort:
            The dotted name of the harvest effort per farmer.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        resource: str = 'land/stock.n',
        effort: str = 'harvest.effort',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.resource = resource
        self.effort = effort

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the catch rule of every farmer.

        Args:
            context:
                The namespace of the farmers.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=context.get_value(self.target), update=self._catch)]

    def _catch(self, agent: FarmerView, system: SystemView) -> None:
        """Add the effort times the resource stock to the wealth.

        The stock is read at the last synchronisation point.

        Args:
            agent:
                The farmer.

            system:
                The system.
        """
        stock = system.inputs.get(self.resource, 0.0)
        if not isinstance(stock, int | float | np.number):
            error_msg = f'The input {self.resource!r} of the farmers is {stock!r}, not a number.'
            raise ValidationError(error_msg)
        agent.wealth += system.constants[self.effort] * float(stock)


class HarvestInteraction(Interaction):
    """Harvest of a stock proportional to the stock and to the number of harvesters.

    The rate is `-effort * N * n`, a rate on the state `n` of the target whose coefficient counts the members of the
    group of harvesters, which may live in another subsystem.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the harvested stock.

        harvesters:
            The path of the group of harvesters, which the harvest counts.

        effort:
            The harvest rate per harvester and unit of stock.

        state:
            The name of the state of the target that holds the stock.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        harvesters: Role,
        effort: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        state: str = 'n',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.harvesters = harvesters
        self.effort = effort
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the harvest `-effort * N * n` of the stock.

        Args:
            context:
                The namespace of the stock, the harvesters, and the effort.
        """
        super()._prepare(context)
        stock = getattr(context.get_value(self.target), self.state)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=stock,
                rate=-context.get_value('effort')
                * reduction(1, kind='count', over=context.get_value(self.harvesters))
                * stock,
            ),
        ]


class HarvestingSystem(BaseSystem):
    """A socio-ecological system of farmer agents harvesting a resource.

    The resource regrows logistically. The resource settles at `K * (1 - effort * farmers / r)` when
    `effort * farmers < r`, and collapses otherwise. The system has the ODE subsystem `land` and the agent subsystem
    `village`.

    Args:
        n_farmers:
            The number of farmers.

        effort:
            The harvest rate per farmer and unit of stock.

        r:
            The growth rate of the resource.

        K:
            The carrying capacity of the resource.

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
        - Hamill and Gilbert 2016 ch. 10
    """

    _topics = ('socio-ecological', 'agents', 'ode', 'co-simulation')

    def __init__(
        self,
        *,
        n_farmers: int = 10,
        effort: float = 0.05,
        r: float = 1.0,
        K: float = 1000.0,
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
        self.n_farmers = n_farmers
        self.effort = effort
        self.r = r
        self.K = K

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        land = System(
            'land',
            components=[
                StockElement('stock', n=self.K),
                StockGrowthInteraction('growth', target='stock', r=self.r, K=self.K),
            ],
        )
        village = System(
            'village',
            components=[
                FarmerElement('farmers', n_members=self.n_farmers),
                CatchInteraction('catch', target='farmers'),
            ],
        )
        harvest = HarvestInteraction('harvest', target='land/stock', harvesters='village/farmers', effort=self.effort)
        return System(self.label, components=[harvest, land, village])


SYSTEM = 'harvesting'
EFFORT, R, K, UNTIL = 0.05, 1.0, 1000.0, 20

system = HarvestingSystem(n_farmers=10, effort=EFFORT, r=R, K=K)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=UNTIL)

# %%
# Equilibrium stock and sustainable yield
# ---------------------------------------
# With the total effort `E = e F` of `F` farmers, the logistic stock settles at `K (1 - E / r)` while `E < r` and dies
# out otherwise, and the sustained harvest `E K (1 - E / r)` is largest at `E = r / 2`, ten farmers here. The final
# stock and harvest of villages of every size should follow these curves.

villages = np.arange(1, 26, 2)
stocks = np.array(
    [
        HarvestingSystem(n_farmers=int(farmers), effort=EFFORT, r=R, K=K)
        .prepare()
        .simulate(horizon=200)
        .get_values('land/stock.n')[-1]
        for farmers in villages
    ],
)
grid = np.linspace(0, 25, 200)
equilibrium = K * np.maximum(1 - EFFORT * grid / R, 0)
fig, (stock, harvest) = plt.subplots(1, 2, figsize=(10, 4))
stock.plot(villages, stocks, 'o', label='simulation after 200 years')
stock.plot(grid, equilibrium, 'k', lw=0.8, label='K (1 - e F / r)')
stock.set_xlabel('number of farmers F')
stock.set_ylabel('final stock')
stock.set_title('More farmers, a smaller stock')
stock.legend()
harvest.plot(villages, EFFORT * villages * stocks, 'o', label='simulation')
harvest.plot(grid, EFFORT * grid * equilibrium, 'k', lw=0.8, label='e F K (1 - e F / r)')
harvest.axvline(R / (2 * EFFORT), color='C3', linestyle='--', label='maximum sustainable yield')
harvest.set_xlabel('number of farmers F')
harvest.set_ylabel('sustained harvest per year')
harvest.set_title('The yield peaks at E = r / 2')
harvest.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, a high effort collapses the stock, and a sustainable one settles at
# `K (1 - effort farmers / r)`, which follows the capacity set on the growth.

check_system(HarvestingSystem(n_farmers=10, effort=EFFORT, r=R, K=K))

collapsing = HarvestingSystem(n_farmers=10, effort=0.15).prepare().simulate(horizon=100)
assert collapsing.get_values('land/stock.n')[-1] < 1e-3

sustained = HarvestingSystem(n_farmers=10, effort=0.05).prepare().simulate(horizon=100)
assert np.isclose(sustained.get_values('land/stock.n')[-1], 500.0, rtol=1e-3, atol=0)
assert sustained.get_agents('village/farmers', 100).values['wealth'].min() > 0

grown = HarvestingSystem(n_farmers=10, effort=0.05).prepare().system_
assert grown.get_params()['land__growth__K'] == 1000.0
doubled = grown.set_params(land__growth__K=2000.0).prepare().simulate(horizon=100)
assert np.isclose(doubled.get_values('land/stock.n')[-1], 1000.0, rtol=1e-3, atol=0)
