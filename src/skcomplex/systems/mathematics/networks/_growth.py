"""Growing networks.

The module covers preferential attachment, fitness, triad formation, copying, graphlets, and hyperbolic growth.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, ln, oo, pi, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import logistic, neighbors, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ..common.networks import VertexElement

SMALLEST_DEGREE = 1e-9
JOINING_AGE = 0.5
SMALLEST_ANGLE = 1e-12
MIN_EXPONENT = 2.0
ATTACHMENTS = ('preferential', 'uniform')


class CopyingVertexElement(VertexElement):
    """Node of a vertex-copying network.

    The node holds the inverse of its degree for the copying of its edges.

    Args:
        label:
            The label of the node group.

        age:
            The number of steps since the node joined.

        degree:
            The number of edges of the node.

        inverse:
            The inverse of the degree, which only the neighbours of the node read.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import CopyingVertexElement
        >>> CopyingVertexElement('nodes').inverse
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        age: float = 0.0,
        degree: float = 0.0,
        inverse: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, age=age, degree=degree, space=space)
        self.inverse = inverse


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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import FitnessVertexElement
        >>> FitnessVertexElement('nodes', fitness=0.5).fitness
        0.5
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


class SimilarityVertexElement(VertexElement):
    """Node of a popularity-similarity network.

    The node has an angle on the circle next to its age and degree.

    Args:
        label:
            The label of the node group.

        age:
            The number of steps since the node joined.

        degree:
            The number of edges of the node.

        angle:
            The angle of the node on the circle, its similarity coordinate.

        space:
            The network whose nodes hold one member each, or `None` for one node.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import SimilarityVertexElement
        >>> SimilarityVertexElement('nodes', angle=1.5).angle
        1.5
    """

    def __init__(
        self,
        label: str,
        *,
        age: object = 0.0,
        degree: float = 0.0,
        angle: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, age=age, degree=degree, space=space)
        self.angle = angle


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

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> trajectory = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=10)
        >>> int(trajectory.get_network(-1).sources.size)
        23
    """

    _horizon = 300

    _topics = ('network', 'growth', 'preferential attachment', 'scale-free')

    @staticmethod
    def _get_degree(node: SimpleNamespace) -> object:
        """Return the degree of a candidate node, its weight under preferential attachment."""
        return neighbors(1)

    @staticmethod
    def _get_bookkeeping() -> list[Interaction]:
        """Return the updates that age every node and read its degree from the edges.

        The updates run at the start of a step.
        """
        return [
            Interaction(
                'ageing',
                roles={'target': 'nodes'},
                laws=lambda s: [UpdateLaw(s.target.age, s.target.age + 1, increment=True)],
            ),
            Interaction(
                'degree',
                roles={'target': 'nodes'},
                laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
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
        links = Element('links', space=space, on='edges')
        return System(
            label,
            elements=[nodes, links],
            interactions=[growth, *BarabasiAlbertSystem._get_bookkeeping(), *interactions],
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

    def _get_weight(self, s: SimpleNamespace) -> Callable[[SimpleNamespace], object] | None:
        """Return the weight of a candidate node for a new edge, or `None` for uniform attachment.

        It is `k + offset`, with the offset `s.offset` of the growth, times the fitness of the node with `fitness`.
        """
        if self.attachment == 'uniform':
            return None
        if self.fitness:
            return lambda node: node.fitness * (neighbors(1) + s.offset)
        return lambda node: neighbors(1) + s.offset

    def _get_growth(self, values: tuple[tuple[str, object], ...]) -> Interaction:
        """Return the growth that adds a node with its values and edges, holding the offset of the weight."""
        return Interaction(
            'growth',
            params={'offset': self.offset},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={'edges': self.edges, 'values': values, 'toward': self._get_weight(s)},
                ),
            ],
        )

    def _build_system(self) -> System:
        """Return Barabási-Albert growth, whose degrees follow a power law `P(k) ~ k^-3`."""
        self._check_attachment()
        space = NetworkSpace(nx.complete_graph(self.seed_nodes))
        if not self.fitness:
            nodes = VertexElement('nodes', age=1.0, space=space)
            growth = self._get_growth((('age', 0.0),))
            return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)
        seed_fitness = check_random_state(self.random_state).uniform(0.0, 1.0, self.seed_nodes)
        nodes = FitnessVertexElement('nodes', age=1.0, fitness=seed_fitness, space=space)
        growth = self._get_growth((('age', 0.0), ('fitness', lambda rng: rng.uniform(0.0, 1.0))))
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


class HolmeKimSystem(BaseSystem):
    """Holme-Kim growth.

    The network is scale-free like Barabási-Albert growth but with clustering that stays high.

    Every step a node joins with one edge by preferential attachment and, in the same step, adds `edges - 1` more, each
    to a neighbour of its first contact drawn uniformly with probability `triad`, closing a triangle, and by
    preferential attachment otherwise, so every node holds its `edges` edges from the frame after it joins. The triad
    formation follows Holme and Kim (2002). It differs from `nx.powerlaw_cluster_graph`, which closes triangles on the
    most recent target in place of the first contact and gives a lower clustering. After `t` steps the network holds
    `seed_nodes + t` nodes, and by default `simulate` runs 300 steps, so it ends with `seed_nodes + 300` nodes. The
    system has the groups `nodes` and `links` and the arrival `growth`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        edges:
            The number of edges of every new node.

        triad:
            The probability that an added edge closes a triangle.

        seed_nodes:
            The number of nodes of the complete seed network.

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

    References:
        - Holme and Kim 2002
        - Downey 2018

    Examples:
        >>> from skcomplex.systems.mathematics.networks import HolmeKimSystem
        >>> type(HolmeKimSystem().prepare().system_.elements[0]).__name__
        'VertexElement'
    """

    _horizon = 300

    _topics = ('network', 'growth', 'preferential attachment', 'clustering', 'triad formation')

    def __init__(
        self,
        *,
        edges: int = 3,
        triad: float = 0.8,
        seed_nodes: int = 4,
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
        self.triad = triad
        self.seed_nodes = seed_nodes

    def _build_system(self) -> System:
        """Return Holme-Kim growth, scale-free like Barabási-Albert growth with clustering that stays high."""
        space = NetworkSpace(nx.complete_graph(self.seed_nodes))
        nodes = VertexElement('nodes', age=1.0, space=space)
        attachment = {
            'values': (('age', 0.0),),
            'toward': BarabasiAlbertSystem._get_degree,
            'further': self.edges - 1,
            'closing': self.triad,
        }
        growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node', request_params=attachment)])
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


class VertexCopyingSystem(BaseSystem):
    """Vertex-copying growth.

    New nodes copy the edges of existing nodes and make a heavy-tailed degree.

    Every step a node joins with `edges` edges, each to a random node with probability `randomness` and otherwise to a
    random neighbour of a random prototype, which favours nodes of high degree without reading degrees. After `t` steps
    the network holds `seed_nodes + t` nodes, and by default `simulate` runs 300 steps, so it ends with
    `seed_nodes + 300` nodes. The system has the groups `nodes` and `links` and the arrival `growth`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        edges:
            The number of edges of every new node.

        randomness:
            The probability that an edge joins a random node instead of copying.

        seed_nodes:
            The number of nodes of the complete seed network.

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

    References:
        - Kleinberg et al. 1999
        - Krapivsky and Redner 2005
        - Ramasco 2020

    Examples:
        >>> from skcomplex.systems.mathematics.networks import VertexCopyingSystem
        >>> VertexCopyingSystem(randomness=0.3).prepare().system_.get_params()['growth__randomness']
        0.3
    """

    _horizon = 300

    _topics = ('network', 'growth', 'copying', 'scale-free')

    def __init__(
        self,
        *,
        edges: int = 3,
        randomness: float = 0.2,
        seed_nodes: int = 4,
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
        self.randomness = randomness
        self.seed_nodes = seed_nodes

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        nodes = CopyingVertexElement('nodes', age=1.0, space=NetworkSpace(nx.complete_graph(self.seed_nodes)))
        growth = Interaction(
            'growth',
            params={'randomness': self.randomness},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={
                        'edges': self.edges,
                        'values': (('age', 0.0),),
                        'toward': lambda node: s.randomness + (1 - s.randomness) * neighbors(node.other.inverse),
                    },
                ),
            ],
        )
        inverse = Interaction(
            'inverse',
            roles={'target': 'nodes'},
            laws=lambda s: [UpdateLaw(s.target.inverse, 1 / (neighbors(1) + SMALLEST_DEGREE))],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, [inverse], label=self.label)


class PopularitySimilarityNetworkSystem(BaseSystem):
    """Popularity-similarity growth, scale-free and clustered.

    Its nodes attach by hyperbolic distance.

    Every step a node joins at a uniform angle on the circle and the radius `2 ln t`, every other node `s` moves to the
    radius `b 2 ln s + (1 - b) 2 ln t` with `b = 1 / (exponent - 1)`, and the new node joins `edges` nodes drawn in
    proportion to the Fermi-Dirac probability of their hyperbolic distance `x = r_s + r_t + 2 ln(theta / 2)`, at the
    temperature `temperature`. The degrees follow a power law of the given exponent, and the clustering falls as the
    temperature rises (Papadopoulos et al. 2012). The network starts complete on `edges + 1` nodes and gains one node
    per step, and by default `simulate` runs 297 steps, so with two edges it ends with 300 nodes. The system has the
    groups `nodes` and `links`, the arrival `growth`, and the states `nodes.angle`, `nodes.age`, and `nodes.degree`.

    `simulate()` runs to time 297 by default, in frames at the default spacing of its form.

    Args:
        edges:
            The number of edges of every new node, and one less than the nodes of the complete seed network.

        exponent:
            The exponent of the degree distribution, above 2.

        temperature:
            The temperature of the network, between 0 and 1.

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
            The exponent is not above 2, or the temperature is not between 0 and 1.

    References:
        - Papadopoulos et al. 2012, arXiv 1106.0286
        - Gabrielli, Garlaschelli, Patil, and Serrano 2024, arXiv 2412.12988

    Examples:
        >>> from skcomplex.systems.mathematics.networks import PopularitySimilarityNetworkSystem
        >>> trajectory = PopularitySimilarityNetworkSystem(random_state=0).prepare().simulate(horizon=10)
        >>> int(trajectory.get_network(-1).sources.size)
        23
    """

    _horizon = 297

    _topics = ('network', 'growth', 'hyperbolic', 'popularity-similarity', 'scale-free', 'clustering')

    def __init__(
        self,
        *,
        edges: int = 2,
        exponent: float = 2.5,
        temperature: float = 0.2,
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
        self.exponent = exponent
        self.temperature = temperature

    @staticmethod
    def _get_similarity_weight(
        node: SimpleNamespace,
        arrivals: int,
        *,
        edges: int,
        fading: Expression,
        temperature: Expression,
    ) -> object:
        """Return the Fermi-Dirac probability of a candidate node's hyperbolic distance.

        The distance is that between the candidate node and the new node.
        """
        now = node.t + arrivals
        radius = 2 * ln(now)
        candidate = fading * 2 * ln(now - node.age) + (1 - fading) * radius
        angle = pi - abs(pi - abs(node.angle - node.source.angle))
        distance = candidate + radius + 2 * ln(angle / 2 + SMALLEST_ANGLE)
        spread = (
            2 * temperature * (1 - exp(-(1 - fading) * radius / 2)) / (sin(temperature * pi) * edges * (1 - fading))
        )
        return 1 - logistic(distance, radius - 2 * ln(spread), 2 * temperature)

    def _build_system(self) -> System:
        """Return popularity-similarity growth, scale-free and clustered, by hyperbolic distance.

        Returns:
            system:
                The system of the popularity-similarity growth.

        Raises:
            ValidationError:
                The exponent is not above 2, or the temperature is not between 0 and 1.
        """
        if self.exponent <= MIN_EXPONENT:
            error_msg = (
                f'The degree exponent of the growth is {self.exponent!r}. Give an exponent above {MIN_EXPONENT}.'
            )
            raise ValidationError(error_msg)
        if not 0 < self.temperature < 1:
            error_msg = f'The temperature of the growth is {self.temperature!r}. Give a temperature between 0 and 1.'
            raise ValidationError(error_msg)
        seed_nodes = self.edges + 1
        angles = check_random_state(self.random_state).uniform(0.0, 2 * np.pi, seed_nodes)
        ages = np.arange(seed_nodes - 1, -1, -1, dtype=float)
        nodes = SimilarityVertexElement(
            'nodes',
            age=ages,
            angle=angles,
            space=NetworkSpace(nx.complete_graph(seed_nodes)),
        )
        growth = Interaction(
            'growth',
            params={'exponent': self.exponent, 'temperature': self.temperature},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={
                        'edges': self.edges,
                        'values': (('age', 0.0), ('angle', lambda rng: rng.uniform(0.0, 2 * np.pi))),
                        'toward': lambda node: self._get_similarity_weight(
                            node,
                            seed_nodes + 1,
                            edges=self.edges,
                            fading=1 / (s.exponent - 1),
                            temperature=s.temperature,
                        ),
                    },
                ),
            ],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


class GraphletArrivalSystem(BaseSystem):
    """Growth by the arrival of three-node graphlets.

    The tree has a degree exponent that rises with `alpha`.

    The network starts from one edge, and every step a graphlet of a central node and two peripheral nodes joined to it
    arrives and merges one of its nodes with an existing node drawn with probability proportional to its degree: a
    peripheral node with probability `alpha`, so the existing node gains the central node, which carries the other
    peripheral node, and the central node otherwise, so the existing node gains both peripheral nodes (Filkov et al.
    2009, as Raman 2021, section 3.2.4.2, describes). Every step adds two nodes and two edges, and the shares of nodes
    of degree 1 and 2 are `2 (2 - alpha) / 5` and `alpha (7 - alpha) / 15`. After `t` steps the tree holds `2 + 2 t`
    nodes, and by default `simulate` runs 300 steps, so it ends with 602 nodes. The system has the groups `nodes` and
    `links` and the arrivals `growth` and `graphlet`.

    `simulate()` runs to time 300 by default, in frames at the default spacing of its form.

    Args:
        alpha:
            The probability that the graphlet attaches by a peripheral node.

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

    References:
        - Filkov et al. 2009
        - Raman 2021

    Examples:
        >>> from skcomplex.systems.mathematics.networks import GraphletArrivalSystem
        >>> trajectory = GraphletArrivalSystem(random_state=0).prepare().simulate(horizon=10)
        >>> int(trajectory.get_network(-1).nodes.size), int(trajectory.get_network(-1).sources.size)
        (22, 21)
    """

    _horizon = 300

    _topics = ('network', 'growth', 'graphlet', 'preferential attachment', 'tree')

    def __init__(
        self,
        *,
        alpha: float = 0.3,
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
        self.alpha = alpha

    def _build_system(self) -> System:
        """Return growth by the arrival of three-node graphlets, a tree of exponent rising with alpha."""
        nodes = VertexElement('nodes', age=1.0, space=NetworkSpace(nx.path_graph(2)))
        attachment = {'values': (('age', 0.0),), 'toward': BarabasiAlbertSystem._get_degree}
        growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node', request_params=attachment)])
        graphlet = Interaction(
            'graphlet',
            params={'alpha': self.alpha},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    1,
                    request='add-node',
                    request_params={
                        'values': (('age', 0.0),),
                        'toward': lambda node: (
                            s.alpha * where(node.age < JOINING_AGE, 1, 0)
                            + (1 - s.alpha)
                            * where(node.age > JOINING_AGE, 1, 0)
                            * neighbors(where(node.other.age < JOINING_AGE, 1, 0))
                        ),
                    },
                ),
            ],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, [graphlet], label=self.label)
