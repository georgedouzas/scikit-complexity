"""
# Bouchaud-Mezard wealth

Every agent's wealth earns random multiplicative returns, and the agents exchange wealth with each other at a fixed
rate. The returns spread the wealth, the exchange pulls it back towards the mean, and the balance between them is a
stationary distribution of relative wealth with a Pareto tail, whose exponent `1 + 2 J / sigma^2` falls as the
returns become more volatile.
"""

# %%
# Five hundred agents start with one unit each and exchange with the mean at the rate `J = 0.5`, while their returns
# have the volatility `sigma = 1`. The total wealth grows without bound, so the blueprint shows the Gini coefficient of
# the wealth, an observable added to the system, which rises from zero and settles once the relative wealth is
# stationary.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from scipy import stats

from shared.checks import check_system
from skcomplex.analysis import distribution
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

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
    """

    def __init__(
        self,
        label: str,
        *,
        W: Annotated[object, RealSet.open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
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
    """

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
        return s.get_value('J') / s.get_value('degree') * (other.W - member.W)

    @staticmethod
    def _get_returns(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the random returns `sigma W dB` of every saver, in the Stratonovich sense."""
        return [
            DynamicLaw(
                target=s.get_value('agents.W'),
                noise=s.get_value('sigma') * s.get_value('agents.W'),
                noise_params={'convention': 'stratonovich'},
            ),
        ]

    @staticmethod
    def _get_exchange(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the exchange of every saver with every other saver."""
        saver, other = s.get_value('agents'), s.get_value('agents.other')
        flow = BouchaudMezardWealthSystem._get_flow(s, saver, other)
        return [DynamicLaw(target=s.get_value('agents.W'), rate=reduction(flow, over=other))]

    @staticmethod
    def _get_edge_exchange(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the exchange of both ends of a link."""
        flow = BouchaudMezardWealthSystem._get_flow
        target, source = s.get_value('agents', at='target'), s.get_value('agents', at='source')
        return [
            DynamicLaw(target=target.W, rate=flow(s, target, source)),
            DynamicLaw(target=source.W, rate=flow(s, source, target)),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        returns = Interaction(
            'returns',
            constants={'sigma': self.sigma},
            laws=self._get_returns,
        )
        if self.graph is None:
            agents = NetworkSaverElement('agents', W=self.wealth, n_members=self.n_agents)
            exchange = Interaction(
                'exchange',
                constants={'J': self.J, 'degree': self.n_agents - 1},
                laws=self._get_exchange,
            )
        else:
            degree = 2 * nx.number_of_edges(self.graph) / nx.number_of_nodes(self.graph)
            agents = NetworkSaverElement('agents', W=self.wealth, space=NetworkSpace(self.graph))
            exchange = Interaction(
                'exchange',
                space=CellSpace(kind='edges'),
                constants={'J': self.J, 'degree': degree},
                laws=self._get_edge_exchange,
            )
        return System(self.label, components=[agents, exchange, returns])


SYSTEM = 'bouchaud_mezard_wealth'
N_AGENTS, J, SIGMA, DT, UNTIL = 500, 0.5, 1.0, 0.01, 30.0


def gini(wealth: np.ndarray) -> float:
    """Return the Gini coefficient of the wealth."""
    return distribution(wealth, kind='gini').gini


system = BouchaudMezardWealthSystem(n_agents=N_AGENTS, J=J, sigma=SIGMA)
observables = [
    *system.prepare().observables_,
    Observable('gini', group='agents', variable='W', kind=gini),
]
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/gini', name='Gini coefficient', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = (
    system.set_params(observables=observables, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(round(UNTIL / DT) + 1) * DT, observers=[observer])
)

# %%
# Stationary distribution
# -----------------------
# On the complete graph, the relative wealth `w = W / <W>` has the stationary density
# `P(w) ~ exp(-(mu - 1) / w) / w^(1 + mu)`, an inverse gamma distribution of shape `mu` and scale `mu - 1`. Bouchaud and
# Mezard write the noise with variance `2 sigma^2`, which gives `mu = 1 + J / sigma^2`, so with the standard Brownian
# motion of this system `mu = 1 + 2 J / sigma^2 = 2`. Pooling the relative wealth after a transient of ten time units,
# the histogram should follow it, and the complementary cumulative distribution should fall as `w^-mu`.

wealth = trajectory.get_values('agents.W')
relative = (wealth / wealth.mean(axis=1, keepdims=True))[trajectory.times > 10][::10].ravel()
mu = 1 + 2 * J / SIGMA**2
law = stats.invgamma(mu, scale=mu - 1)
grid = np.logspace(-1.5, 1.5, 200)
ccdf = distribution(relative, kind='ccdf')
values, probabilities = ccdf.support, ccdf.survival
fig, (density, tail) = plt.subplots(1, 2, figsize=(10, 4))
density.hist(relative, bins=np.logspace(-1.5, 1.5, 50), density=True, alpha=0.5, label='simulation')
density.plot(grid, law.pdf(grid), 'k', label=f'inverse gamma, mu = {mu:.0f}')
density.set_xscale('log')
density.set_xlabel('relative wealth w')
density.set_ylabel('density')
density.set_title('Stationary distribution of relative wealth')
density.legend()
tail.loglog(values, probabilities, label='simulation')
tail.loglog(values, law.sf(values), 'k--', lw=0.8, label='inverse gamma')
tail.set_ylim(probabilities.min(), 1.5)
tail.set_xlabel('relative wealth w')
tail.set_ylabel('P(W / <W> > w)')
tail.set_title(f'Pareto tail w^-{mu:.0f}')
tail.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. Exchange alone conserves and equalizes the wealth at rate `J N / (N - 1)`, the
# exchange with the mean is the complete-graph Laplacian, and the rates are constants of the interactions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt=None, observables=(), invariants=None):
    """Return the trajectory of a system with its observables and invariants, seeded with 0 unless it holds a seed."""
    settings = {name: value for name, value in {'observables': observables, 'invariants': invariants}.items() if value}
    if system.get_params(deep=False).get('random_state') is None:
        settings['random_state'] = 0
    return system.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(BouchaudMezardWealthSystem(n_agents=N_AGENTS, J=J, sigma=SIGMA))

observables = BouchaudMezardWealthSystem().prepare().observables_
start = np.linspace(0.5, 1.5, 20)
built = BouchaudMezardWealthSystem(n_agents=20, sigma=0.0, wealth=start).prepare().system_
final = _run(built, 1.0, dt=0.1, observables=observables).get_values('agents.W')[-1]
assert math.isclose(final.sum(), 20.0, rel_tol=1e-6)
assert np.allclose(final - 1.0, (start - 1.0) * np.exp(-20 / 19), atol=2e-3)
noisy = _run(BouchaudMezardWealthSystem(n_agents=20).prepare().system_, 1.0, dt=0.1, observables=observables)
assert np.all(noisy.get_values('agents.W') > 0)

start = np.random.default_rng(0).uniform(0.5, 1.5, 50)
built = BouchaudMezardWealthSystem(n_agents=50, sigma=0.0, wealth=start).prepare().system_
mean_field = PassCompiler(observables=observables).prepare(built).apply().problem_
built = BouchaudMezardWealthSystem(n_agents=50, graph=nx.complete_graph(50), sigma=0.0, wealth=start).prepare().system_
complete = PassCompiler(observables=observables).prepare(built).apply().problem_
exchange = mean_field.drift(0.0, mean_field.initial_state, mean_field.initial_constants)
np.testing.assert_allclose(
    exchange,
    complete.drift(0.0, complete.initial_state, complete.initial_constants),
    atol=1e-12,
)
assert abs(exchange.sum()) < 1e-12

built = BouchaudMezardWealthSystem(n_agents=5, J=2.0, sigma=0.0, random_state=0).prepare().system_
params = built.get_params()
assert (params['returns__sigma'], params['exchange__J'], params['exchange__degree']) == (0.0, 2.0, 4)
assert 'agents__J' not in params
still = built.set_params(exchange__J=0.0).prepare().simulate(horizon=np.arange(2.0)).get_values('agents.W')
assert np.allclose(still[-1], still[0])
