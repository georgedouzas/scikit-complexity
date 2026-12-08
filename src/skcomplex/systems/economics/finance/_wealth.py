"""Finance systems: wealth that grows by random returns and flows between agents.

The agents are connected.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw
from ....core.components.laws.utils import reduction
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable

OBSERVABLES = (Observable('mean_wealth', group='agents', variable='W'),)


class NetworkSaverElement(Element):
    """Saver of Bouchaud and Mezard, whose wealth earns random returns.

    The wealth flows to and from its exchange partners. The returns and the exchange of `BouchaudMezardWealthSystem`
    hold the volatility and the exchange rate.

    Args:
        label:
            The label of the saver.

        W:
            The wealth.

        n_members:
            The number of savers, or `None` for one or one per node of the space.

        space:
            The network whose nodes hold the savers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.economics.finance import NetworkSaverElement
        >>> NetworkSaverElement('saver', W=2.0).W
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        W: Annotated[object, RealSet.open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.W = W


class BouchaudMezardWealthSystem(BaseSystem):
    """Bouchaud and Mezard's wealth dynamics.

    Returns are random and multiplicative, with exchange between neighbours. Agent `i` follows the Stratonovich equation
    `dW_i = sigma W_i dB_i + (J / c) sum_j (W_j - W_i) dt` over its neighbours `j` on a network of mean degree `c`.
    Without a graph, the agents are the members of a group and every agent exchanges with every other, `c = N - 1`, the
    complete graph at a cost linear in the number of agents. A given graph keeps the agents on a field over its edges.
    Exchange conserves the total wealth, and on the complete graph the relative wealth `W_i / <W>` approaches a
    stationary distribution with the Pareto tail `P(W_i / <W> > w) ~ w^-mu` of exponent `mu = 1 + 2 J / sigma^2`.

    The system has the wealth `agents.W` and the mean wealth `mean_wealth`. The returns hold `sigma`, and the
    exchange holds `J` and the mean degree `degree`.

    `simulate()` runs to time 1 in frames 0.1 apart by default.

    Args:
        n_agents:
            The number of agents, used when no graph is given.

        graph:
            The NetworkX graph of the exchanges, or `None` for exchange with every other of `n_agents` agents.

        J:
            The exchange rate between agents.

        sigma:
            The volatility of the returns.

        wealth:
            The initial wealth of every agent, or one value per agent.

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
        - Yakovenko and Rosser 2009
        - Bouchaud and Mezard 2000

    Examples:
        >>> from skcomplex.systems.economics.finance import BouchaudMezardWealthSystem
        >>> BouchaudMezardWealthSystem(n_agents=10).prepare().system_.get_params()['exchange__J']
        1.0
    """

    _horizon = np.arange(11) * 0.1

    _topics = ('wealth', 'sde', 'network', 'pareto')

    def __init__(
        self,
        *,
        n_agents: int = 20,
        graph: object = None,
        J: float = 1.0,
        sigma: float = 0.5,
        wealth: float | Sequence[float] = 1.0,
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
        self.n_agents = n_agents
        self.graph = graph
        self.J = J
        self.sigma = sigma
        self.wealth = wealth

    @staticmethod
    def _get_flow(s: SimpleNamespace, member: SimpleNamespace, other: SimpleNamespace) -> Expression:
        """Return the flow `(J / c) (W_j - W_i)` from saver `j` to saver `i`, at the rate and degree of `s`."""
        return s.J / s.degree * (other.W - member.W)

    @staticmethod
    def _get_returns(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the random returns `sigma W dB` of every saver, in the Stratonovich sense."""
        return [NoiseLaw(s.target.W, s.sigma * s.target.W, convention='stratonovich')]

    @staticmethod
    def _get_exchange(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the exchange of every saver with every other saver."""
        saver = s.target
        flow = BouchaudMezardWealthSystem._get_flow(s, saver, saver.other)
        return [RateLaw(saver.W, reduction(flow, over=saver.other))]

    @staticmethod
    def _get_edge_exchange(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the exchange of both ends of a link."""
        flow = BouchaudMezardWealthSystem._get_flow
        return [RateLaw(s.target.W, flow(s, s.target, s.source)), RateLaw(s.source.W, flow(s, s.source, s.target))]

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        returns = Interaction(
            'returns',
            roles={'target': 'agents'},
            params={'sigma': self.sigma},
            laws=self._get_returns,
        )
        if self.graph is None:
            agents = NetworkSaverElement('agents', W=self.wealth, n_members=self.n_agents)
            exchange = Interaction(
                'exchange',
                roles={'target': 'agents'},
                params={'J': self.J, 'degree': self.n_agents - 1},
                laws=self._get_exchange,
            )
        else:
            degree = 2 * nx.number_of_edges(self.graph) / nx.number_of_nodes(self.graph)
            agents = NetworkSaverElement('agents', W=self.wealth, space=NetworkSpace(self.graph))
            exchange = Interaction(
                'exchange',
                among='agents',
                along='edges',
                params={'J': self.J, 'degree': degree},
                laws=self._get_edge_exchange,
            )
        return System(self.label, elements=[agents], interactions=[exchange, returns])
