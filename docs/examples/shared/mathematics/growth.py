"""Growing networks.

The module covers preferential attachment, fitness, triad formation, copying, graphlets, and hyperbolic growth.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.mathematics.networks import VertexElement
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, edge, neighbors
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

ATTACHMENTS = ('preferential', 'uniform')


class FitnessVertexElement(VertexElement):
    """Node of a growing network with an intrinsic fitness.

    The fitness scales its chance to win new edges.

    A new edge joins the node with probability proportional to its fitness times its degree, as in the model of
    Bianconi and Barabási. The fitness is drawn when the node joins and stays fixed.

    Args:
        label:
            The label of the node group.

        age:
            The number of steps since the node joined.

        degree:
            The number of edges of the node.

        fitness:
            The fitness of the node.

        space:
            The network whose nodes hold one member each, or `None` for one node.
    """

    def __init__(
        self,
        label: str,
        *,
        age: float = 0.0,
        degree: float = 0.0,
        fitness: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, age=age, degree=degree, space=space)
        self.fitness = fitness


class BarabasiAlbertSystem(BaseSystem):
    """Barabási-Albert growth.

    By preferential attachment the degrees follow a power law `P(k) ~ k^-3`.

    The network starts complete on `seed_nodes` nodes, and every step one node joins with `edges` edges to nodes
    drawn with probability proportional to their degree, so after `t` steps it holds `seed_nodes + t` nodes. By default
    `simulate` runs 300 steps, so the network ends with `seed_nodes + 300` nodes.

    With `fitness`, every node draws a fitness `eta` uniformly in `[0, 1]` and new edges join nodes with probability
    proportional to `eta k`, the model of Bianconi and Barabási (2001) that Raman (2021, section 3.2.4) describes. The
    degree of a node then grows as `t^beta(eta)` with an exponent that rises with its fitness, so a fit late node
    overtakes older ones. The system has the groups `nodes` and `links` and the arrival `growth`, and with `fitness` the
    state `nodes.fitness`.

    With `offset` a new edge joins a node with probability proportional to `k + offset`, times `eta` with `fitness`,
    and the degrees follow `P(k) ~ (k + offset)^-(3 + offset / edges)`. With `attachment='uniform'` the ends of a new
    node are drawn uniformly among the nodes present, the Model A of Barabási (2016), and the degrees fall
    exponentially. Uniform attachment reads neither `offset` nor the fitness.

    Args:
        edges:
            The number of edges of every new node.

        seed_nodes:
            The number of nodes of the complete seed network.

        fitness:
            Whether the nodes draw a fitness that scales their attachment, the Bianconi-Barabási model.

        offset:
            The constant `C` added to the degree in the weight `k + C` of preferential attachment.

        attachment:
            `'preferential'` to draw the ends of a new node by weight, or `'uniform'` to draw them uniformly.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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

    Raises:
        ValidationError:
            The attachment is unknown, or the offset leaves `k + offset` not positive for the smallest degree.

    References:
        - Barabási and Albert 1999
        - Bianconi and Barabási 2001
        - Argun et al. 2021
        - Gros 2015
        - Thurner et al. 2018
        - Raman 2021
    """

    _topics = ('network', 'growth', 'preferential attachment', 'scale-free')

    @staticmethod
    def _get_bookkeeping() -> list[Interaction]:
        """Return the updates that age every node and read its degree from the edges.

        The updates run at the start of a step.
        """
        return [
            Interaction(
                'ageing',
                laws=lambda s: [DynamicLaw(target=s.get_value('nodes.age'), increment=s.get_value('nodes.age') + 1)],
            ),
            Interaction(
                'degree',
                laws=lambda s: [DynamicLaw(target=s.get_value('nodes.degree'), update=neighbors(1))],
            ),
        ]

    @staticmethod
    def _get_grown(
        nodes: VertexElement,
        growth: Interaction,
        interactions: Sequence[BaseInteraction] = (),
        *,
        label: str,
    ) -> System:
        """Return a growing network of a group on its nodes.

        The groups on the nodes and the edges grow with the network, and the maps age the nodes and read their degrees.
        """
        space = nodes.space
        links = Element('links', space=space.get_cells('edges'))
        return System(
            label,
            components=[nodes, links, growth, *BarabasiAlbertSystem._get_bookkeeping(), *interactions],
            space=space,
        )

    def __init__(
        self,
        *,
        edges: int = 2,
        seed_nodes: int = 3,
        fitness: bool = False,
        offset: float = 0.0,
        attachment: str = 'preferential',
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
        self.edges = edges
        self.seed_nodes = seed_nodes
        self.fitness = fitness
        self.offset = offset
        self.attachment = attachment

    def _check_attachment(self) -> None:
        """Raise an error for an unknown attachment or an offset that leaves a weight not positive.

        Raises:
            ValidationError:
                The attachment is unknown, or `k + offset` is not positive for the smallest degree a node holds when it
                can be drawn.
        """
        if self.attachment not in ATTACHMENTS:
            error_msg = f'Unknown attachment {self.attachment!r}. Use one of {", ".join(ATTACHMENTS)}.'
            raise ValidationError(error_msg)
        smallest = min(self.edges, self.seed_nodes - 1)
        if self.attachment == 'preferential' and self.offset <= -smallest:
            error_msg = (
                f'The offset {self.offset!r} leaves the weight k + offset of the smallest degree {smallest} not '
                f'positive. Give an offset above {-smallest}.'
            )
            raise ValidationError(error_msg)

    def _get_weight(self, s: SimpleNamespace) -> object:
        """Return the weight of a candidate node `s.j` for a new edge, or `None` for uniform attachment.

        It is `k + offset`, with the offset `s.offset` of the growth, times the fitness of the node with `fitness`.
        """
        if self.attachment == 'uniform':
            return None
        if self.fitness:
            return s.get_value('nodes.fitness', at='j') * (s.get_value('nodes.degree', at='j') + s.get_value('offset'))
        return s.get_value('nodes.degree', at='j') + s.get_value('offset')

    def _get_arrival(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the arrival of a node of age 0 that joins `edges` nodes its weight draws."""
        reset = {s.get_value('nodes.age', at='created'): 0}
        if self.fitness:
            reset[s.get_value('nodes.fitness', at='created')] = draw('fitness', 'uniform', loc=0.0, scale=1.0)
        jump = {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): self.edges},
            'reset': reset,
        }
        weight = self._get_weight(s)
        return [DynamicLaw(jumps={'arrive': jump if weight is None else {**jump, 'weight': weight}})]

    def _get_growth(self) -> Interaction:
        """Return the growth that adds a node with its values and edges, holding the offset of the weight."""
        return Interaction(
            'growth',
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            constants={'offset': self.offset},
            laws=self._get_arrival,
        )

    def _build_system(self) -> System:
        """Return Barabási-Albert growth, whose degrees follow a power law `P(k) ~ k^-3`."""
        self._check_attachment()
        space = NetworkSpace(nx.complete_graph(self.seed_nodes))
        if not self.fitness:
            nodes = VertexElement('nodes', age=1.0, space=space)
            growth = self._get_growth()
            return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)
        seed_fitness = check_random_state(self.random_state).uniform(0.0, 1.0, self.seed_nodes)
        nodes = FitnessVertexElement('nodes', age=1.0, fitness=seed_fitness, space=space)
        growth = self._get_growth()
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


__all__: list[str] = [
    'ATTACHMENTS',
    'BarabasiAlbertSystem',
    'FitnessVertexElement',
]
