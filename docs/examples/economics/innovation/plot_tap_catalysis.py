"""
# TAP growth and autocatalytic sets

Hordijk and Kauffman's combination of the theory of the adjacent possible with autocatalytic sets: goods are made from
combinations of existing goods, so their number grows slowly for a long time and then explodes, the hockey stick of
the TAP equation. Every good catalyses the production of other goods at random, and once the catalysis is frequent
enough the production functions form an autocatalytic set, a RAF, that tends to hold most of the economy.
"""

# %%
# From 10 goods, new goods of up to four parents appear at the rates `alpha^i C(M, i)` with `alpha = 0.01`, until the
# economy holds 1250 goods. The production function of every good is a hyperedge of its parents and the good, and
# the catalysis is a directed edge from the catalyst to the good whose production it catalyses. The observable `n_goods`
# counts the goods, and its time series view shows their number.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.checks import check_system
from skcomplex.analysis import autocatalytic_sets
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, hyperedge, reduction, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable


class TapCatalysisSystem(BaseSystem):
    """The TAP growth of goods from combinations of goods.

    Their production functions are catalysed at random. The TAP model with catalysis of Hordijk and Kauffman (2022,
    Algorithm 1), in continuous time. From `m0` goods, new goods made from `i` parents drawn uniformly among the `M`
    goods appear at the rate `alpha^i C(M, i)`, for every `i` up to `parents`, until there are `goods` goods. The
    production function of a new good is a hyperedge of its parents and the good, its last member. A new good catalyses
    the production of every other good, and every other good catalyses its production, each with the probability `pc`,
    as directed edges from the catalyst to the good. Algorithm 1 draws a Poisson number of goods of every order per step
    from the rates at its start, and the process here draws them one at a time from the rates at that time. The initial
    goods are the food set, and `autocatalytic_sets` finds the largest autocatalytic set of the production functions,
    which exists in about half the runs at `pc = 0.0044` and then tends to hold most of the network.

    The system has the goods `goods`, the catalysis `catalysis`, and the production functions `functions`.

    Args:
        m0:
            The number of initial goods, the food set.

        parents:
            The largest number of parents of a good, `K`.

        alpha:
            The base of the probabilities `alpha^i` that a combination of `i` goods makes a new one.

        goods:
            The number of goods at which the growth stops, `M`.

        pc:
            The catalysis probability.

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
        - Hordijk and Kauffman 2022
    """

    _topics = ('innovation', 'adjacent possible', 'autocatalytic sets', 'hypergraph', 'jump process')

    def __init__(
        self,
        *,
        m0: int = 10,
        parents: int = 4,
        alpha: float = 0.01,
        goods: int = 1250,
        pc: float = 0.0044,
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
        self.m0 = m0
        self.parents = parents
        self.alpha = alpha
        self.goods = goods
        self.pc = pc

    def _get_combination_laws(self, order: int) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
        """Return the jump of new goods of `i` parents at the rate `alpha^i C(M, i)`.

        A new good forms a production function with its parents and catalyses every other good, and every other good
        catalyses it, each with the probability `pc`.
        """

        def laws(s: SimpleNamespace) -> list[DynamicLaw]:
            present = reduction(1, kind='count', over=s.target)
            combinations = math.prod(present - parent for parent in range(order)) / math.factorial(order)
            rate = where(present < self.goods, self.alpha**order * combinations, 0)
            change = {hyperedge(s.created, s.j, size=order + 1): 1, edge(s.created, s.j): 1, edge(s.j, s.created): 1}
            jump = {'frequency': rate, 'change': change, 'weight': self.pc, 'draw': 'each'}
            return [DynamicLaw(jumps={'combine': jump})]

        return laws

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        growth = [
            Interaction(
                f'order_{order}',
                roles={'target': 'goods', 'created': 'goods'},
                along='pairs',
                laws=self._get_combination_laws(order),
            )
            for order in range(1, self.parents + 1)
        ]
        space = NetworkSpace(nx.empty_graph(self.m0, create_using=nx.DiGraph))
        return System(
            self.label,
            elements=[
                Element('goods', space=space),
                Element('catalysis', space=space, on='edges'),
                Element('functions', space=space, on='hyperedges'),
            ],
            interactions=growth,
            space=space,
        )


SYSTEM = 'tap_catalysis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
count = Observable('n_goods', group='goods', kind='count')
system = TapCatalysisSystem(random_state=0, observables=[count])
trajectory = system.prepare().simulate(horizon=400, observers=[observer])

# %%
# Hockey stick and the probability of a RAF
# -----------------------------------------
# The number of goods should stay near its start for most of the run and then shoot up within a short time. The
# largest RAF of the final production function network, found by the algorithm of Hordijk and Steel, should be absent
# or tiny at a low catalysis probability and present and close to the whole network at a high one, with about even
# chances near `pc = 0.0044` (Hordijk and Kauffman 2022, Fig. 2).

goods = [len(trajectory.get_network(frame).nodes) for frame in range(len(trajectory.times))]
probabilities = [0.002, 0.003, 0.0044, 0.006, 0.008]
shares = []
for pc in probabilities:
    runs = [TapCatalysisSystem(pc=pc, random_state=seed).prepare().simulate(horizon=400) for seed in range(4)]
    found = [autocatalytic_sets(run, frames=[-1]).fractions[0] for run in runs]
    shares.append(found)
fig, (growth, rafs) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(trajectory.times, goods)
growth.set_xlabel('time')
growth.set_ylabel('number of goods M')
growth.set_title('Hockey stick of TAP growth')
rafs.plot(probabilities, [np.mean(np.asarray(found) > 0.5) for found in shares], 'o-', label='Pr[large RAF]')
rafs.plot(probabilities, [np.mean(found) for found in shares], 's--', label='mean RAF share')
rafs.set_xlabel('catalysis probability pc')
rafs.set_ylabel('share of runs or of the network')
rafs.set_title('Autocatalytic sets of the final network')
rafs.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. The goods grow one production function each from older parents, the
# catalysis joins about a share `pc` of the ordered pairs, and large RAFs appear only at a high catalysis probability.

check_system(TapCatalysisSystem(random_state=0, observables=[count]))


def _final(seed, **arguments):
    """Return the network of the last frame of a TAP run."""
    return TapCatalysisSystem(**arguments, random_state=seed).prepare().simulate(horizon=400).get_network(-1)


network = _final(0, goods=200, parents=3)
functions = network.hyperedges
sizes = (functions >= 0).sum(axis=1)
products = functions[np.arange(len(functions)), sizes - 1]
assert len(network.nodes) == 200
assert functions.shape == (190, 4)
assert set(sizes.tolist()) <= {2, 3, 4}
assert sorted(products.tolist()) == list(range(10, 200))
assert all((row[: size - 1] < row[size - 1]).all() for row, size in zip(functions, sizes, strict=True))

network = _final(1, goods=300, pc=0.02)
assert 0.017 < len(network.sources) / (300 * 299 - 10 * 9) < 0.023

low = [autocatalytic_sets(_final(seed, goods=300, pc=0.004)) for seed in range(4)]
high = [autocatalytic_sets(_final(seed, goods=300, pc=0.04)) for seed in range(4)]
assert max(analysis.fractions[0] for analysis in low) < 0.5
assert min(analysis.fractions[0] for analysis in high) > 0.9
