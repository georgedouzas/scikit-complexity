"""Natural resources systems: harvesting renewable stocks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.components.spaces import BaseSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class StockElement(Element):
    """Renewable stock `n`.

    `StockGrowthInteraction` grows it logistically, with the growth rate `r` and the carrying capacity `K` it holds.

    Args:
        label:
            The label of the stock.

        n:
            The initial stock.

    Examples:
        >>> from skcomplex.systems.economics.resources import StockElement
        >>> StockElement('stock', n=500.0).n
        500.0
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

    Examples:
        >>> from skcomplex.systems.economics.resources import StockGrowthInteraction
        >>> StockGrowthInteraction('growth', target='stock', K=500.0).K
        500.0
    """

    _law_classes = (RateLaw,)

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
        stock = context.target
        self.laws_: list[BaseLaw] = [RateLaw(stock.n, context.r * stock.n * (1 - stock.n / context.K))]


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

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of farmers, or `None` for one.

        space:
            The space of the farmers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.resources import FarmerElement
        >>> FarmerElement('farmers', n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        wealth: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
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

    Examples:
        >>> from skcomplex.systems.economics.resources import CatchInteraction
        >>> CatchInteraction('catch', target='farmers').resource
        'land/stock.n'
    """

    _law_classes = (UpdateLaw,)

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
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._catch)]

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
        agent.wealth += system.parameters[self.effort] * float(stock)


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

    Examples:
        >>> from skcomplex.systems.economics.resources import HarvestInteraction
        >>> HarvestInteraction('harvest', target='land/stock', harvesters='village/farmers', effort=0.05).effort
        0.05
    """

    _law_classes = (RateLaw,)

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
        stock = getattr(context.target, self.state)
        self.laws_: list[BaseLaw] = [
            RateLaw(stock, -context.effort * reduction(1, kind='count', over=context.harvesters) * stock),
        ]


class HarvestingSystem(BaseSystem):
    """A socio-ecological system of farmer agents harvesting a resource.

    The resource regrows logistically. The resource settles at `K * (1 - effort * farmers / r)` when
    `effort * farmers < r`, and collapses otherwise. The system has the ODE subsystem `land` and the agent subsystem
    `village`.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.resources import HarvestingSystem
        >>> [subsystem.label for subsystem in HarvestingSystem().prepare().system_.systems]
        ['land', 'village']
    """

    _horizon = 50.0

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
        """Return the system of the components built from the model parameters."""
        land = System(
            'land',
            elements=[StockElement('stock', n=self.K)],
            interactions=[StockGrowthInteraction('growth', target='stock', r=self.r, K=self.K)],
        )
        village = System(
            'village',
            elements=[FarmerElement('farmers', n_members=self.n_farmers)],
            interactions=[CatchInteraction('catch', target='farmers')],
        )
        harvest = HarvestInteraction('harvest', target='land/stock', harvesters='village/farmers', effort=self.effort)
        return System(self.label, interactions=[harvest], systems=[land, village])
