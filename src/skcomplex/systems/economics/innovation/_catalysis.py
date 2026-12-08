"""Innovation systems: combinatorial growth of goods.

Their production functions catalyse each other.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import JumpLaw
from ....core.components.laws.utils import reduction, where
from ....core.components.spaces import NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable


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

    `simulate()` runs to time 400 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.innovation import TapCatalysisSystem
        >>> [element.label for element in TapCatalysisSystem(goods=50).prepare().system_.elements]
        ['goods', 'catalysis', 'functions']
    """

    _horizon = 400.0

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

    def _get_combination_laws(self, order: int) -> Callable[[SimpleNamespace], list[JumpLaw]]:
        """Return the jump of new goods of `i` parents at the rate `alpha^i C(M, i)`.

        A new good forms a production function with its parents and catalyses every other good, and every other good
        catalyses it, each with the probability `pc`.
        """
        request = {'toward': lambda node: self.pc, 'hyperedge': order + 1, 'independent': True, 'direction': 'both'}

        def laws(namespace: SimpleNamespace) -> list[JumpLaw]:
            present = reduction(1, kind='count', over=namespace.target)
            combinations = math.prod(present - parent for parent in range(order)) / math.factorial(order)
            rate = where(present < self.goods, self.alpha**order * combinations, 0)
            return [JumpLaw(rate, request='add-node', request_params=request)]

        return laws

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        growth = [
            Interaction(f'order_{order}', roles={'target': 'goods'}, laws=self._get_combination_laws(order))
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
