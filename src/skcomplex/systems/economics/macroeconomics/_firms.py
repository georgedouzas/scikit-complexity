"""Macroeconomics systems: heterogeneous firms that invest out of their profits."""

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
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

OBSERVABLES = (Observable('production', group='firms', kind='sum', variable='Y'),)


class InvestingFirmView(AgentViewProtocol, Protocol):
    """Firm as its rule sees it.

    It holds its states `A`, `K`, `Z`, `B`, `Y`, and `P`.
    """

    A: float
    K: float
    Z: float
    B: float
    Y: float
    P: float


class InvestingFirmElement(Element):
    """Firm of the toy business-cycle system.

    It invests a share of its last profit and sells at a random price. Every period the firm invests `I = gamma * Z`,
    accumulates capital `K = K + I`, produces `Y = phi * K`, borrows `B = max(K - A, 0)`, sells at the price
    `P = pbar + 2 U(0, 1)`, earns `Z = P * Y - r * K`, and adds the profit to its net worth `A`. A firm whose net worth
    turns negative is replaced by an entrant with `A = K = 1` and `Z = 0`. The investment holds `gamma`, `phi`, `r`,
    and `pbar`.

    Args:
        label:
            The label of the agent or group.

        A:
            The initial net worth.

        K:
            The initial capital.

        Z:
            The initial profit.

        B:
            The initial debt.

        Y:
            The initial production.

        P:
            The initial price.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import InvestingFirmElement
        >>> InvestingFirmElement('firms', K=2.0, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        A: object = 1.0,
        K: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        Z: object = 0.0,
        B: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        Y: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        P: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.A = A
        self.K = K
        self.Z = Z
        self.B = B
        self.Y = Y
        self.P = P


class InvestmentInteraction(Interaction):
    """Investment rule of the firms of the toy business-cycle system.

    Every period a firm invests `I = gamma * Z`, accumulates capital `K = K + I`, produces `Y = phi * K`, borrows
    `B = max(K - A, 0)`, sells at the random price `P = pbar + 2 U(0, 1)`, earns `Z = P * Y - r * K`, and adds the
    profit to its net worth `A`. A firm whose net worth turns negative is replaced by an entrant with `A = K = 1` and
    `Z = 0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of firms.

        gamma:
            The investment accelerator.

        phi:
            The productivity of capital.

        r:
            The interest rate.

        pbar:
            The constant part of the price.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import InvestmentInteraction
        >>> InvestmentInteraction('investment', target='firms', gamma=1.2).gamma
        1.2
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.1,
        phi: Annotated[float, RealSet.open(0, oo)] = 0.1,
        r: Annotated[float, RealSet.open(0, oo)] = 0.1,
        pbar: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.phi = phi
        self.r = r
        self.pbar = pbar

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the period of every firm as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._invest)]

    def _invest(self, agent: InvestingFirmView, system: SystemView) -> None:
        """Run one period of a firm, and replace it by an entrant when its net worth turns negative.

        Args:
            agent:
                The firm.

            system:
                The system view of the rule.
        """
        agent.K = agent.K + system.get_parameter('gamma') * agent.Z
        agent.Y = system.get_parameter('phi') * agent.K
        agent.B = max(agent.K - agent.A, 0.0)
        agent.P = system.get_parameter('pbar') + 2.0 * float(system.random_state.random())
        agent.Z = agent.P * agent.Y - system.get_parameter('r') * agent.K
        agent.A = agent.A + agent.Z
        if agent.A < 0:
            agent.Z = 0.0
            agent.K = 1.0
            agent.A = 1.0


class ToyFirmInvestmentSystem(BaseSystem):
    """Heterogeneous firms that invest out of past profits and sell at random prices.

    Firms enter and exit. The firms start with net worth and capital 1 and a profit drawn from `pbar + 2 U(0, 1)`, as in
    the toy system of Bargigli et al. in Caiani et al. (2016, sect. 2.1). Aggregate production fluctuates as bankrupt
    firms are replaced. The system has the group `firms` and the aggregate production `production`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_firms:
            The number of firms.

        gamma:
            The investment accelerator.

        phi:
            The productivity of capital.

        r:
            The interest rate.

        pbar:
            The constant part of the price.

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
        - Caiani et al. 2016
        - Delli Gatti et al. 2010

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import ToyFirmInvestmentSystem
        >>> ToyFirmInvestmentSystem(n_firms=20).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 100.0

    _topics = ('business cycle', 'agents', 'firms')

    def __init__(
        self,
        *,
        n_firms: int = 100,
        gamma: float = 1.1,
        phi: float = 0.1,
        r: float = 0.1,
        pbar: float = 0.01,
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
        self.n_firms = n_firms
        self.gamma = gamma
        self.phi = phi
        self.r = r
        self.pbar = pbar

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        profits = self.pbar + 2.0 * check_random_state(self.random_state).random(self.n_firms)
        firms = InvestingFirmElement(
            'firms',
            Z=profits,
            n_members=self.n_firms,
        )
        investment = InvestmentInteraction(
            'investment',
            target='firms',
            gamma=self.gamma,
            phi=self.phi,
            r=self.r,
            pbar=self.pbar,
        )
        return System(
            self.label,
            elements=[firms],
            interactions=[investment],
            solver=MesaSolver(activation='sequential'),
        )
