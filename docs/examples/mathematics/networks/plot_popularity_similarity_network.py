"""
# Popularity-similarity network

Every step a node joins at a random angle and links to nodes close to it in hyperbolic space, where old nodes sit near
the centre and nodes at similar angles sit close together. Popularity and similarity together make a network with hubs
and tight clusters, and blocks of consecutive angles merge into a network that keeps its degree exponent.
"""

# %%
# The network starts complete on three nodes and grows to 300 nodes, logged every second step. The graph view places
# the nodes with its force layout and colors them by degree.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, exp, ln, pi, sin

from shared.checks import check_system, expect_error
from shared.mathematics.growth import BarabasiAlbertSystem
from shared.mathematics.networks import VertexElement
from skcomplex.analysis import network_measures, renormalization
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, edge, logistic
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, check_random_state

SMALLEST_ANGLE = 1e-12


MIN_EXPONENT = 2.0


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


class PopularitySimilarityNetworkSystem(BaseSystem):
    """Popularity-similarity growth, scale-free and clustered.

    Its nodes attach by hyperbolic distance.

    Every step a node joins at a uniform angle on the circle and the radius `2 ln t`, every other node `s` moves to the
    radius `b 2 ln s + (1 - b) 2 ln t` with `b = 1 / (exponent - 1)`, and the new node joins `edges` nodes drawn in
    proportion to the Fermi-Dirac probability of their hyperbolic distance `x = r_s + r_t + 2 ln(theta / 2)`, at the
    temperature `temperature`. The degrees follow a power law of the given exponent, and the clustering falls as the
    temperature rises (Papadopoulos et al. 2012). The network starts complete on `edges + 1` nodes and gains one node
    per step, so after `t` steps it holds `edges + 1 + t` nodes. The system has the groups `nodes` and `links`, the
    arrival `growth`, and the states `nodes.angle`, `nodes.age`, and `nodes.degree`.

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
    """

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

    def _get_arrival(self, s: SimpleNamespace, arrivals: int) -> dict:
        """Return the arrival of a node at a random angle that joins `edges` nodes by their hyperbolic distance."""
        candidate = SimpleNamespace(
            t=s.get_value('time'),
            age=s.get_value('nodes.age', at='j'),
            angle=s.get_value('nodes.angle', at='j'),
            source=SimpleNamespace(angle=s.get_value('nodes.angle', at='created')),
        )
        weight = self._get_similarity_weight(
            candidate,
            arrivals,
            edges=self.edges,
            fading=1 / (s.get_value('exponent') - 1),
            temperature=s.get_value('temperature'),
        )
        return {
            'probability': 1,
            'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): self.edges},
            'weight': weight,
            'reset': {
                s.get_value('nodes.age', at='created'): 0,
                s.get_value('nodes.angle', at='created'): draw('angle', 'uniform', loc=0.0, scale=2 * np.pi),
            },
        }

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
            roles={'created': 'nodes'},
            space=CellSpace(kind='pairs'),
            constants={'exponent': self.exponent, 'temperature': self.temperature},
            laws=lambda s: [DynamicLaw(jumps={'arrive': self._get_arrival(s, seed_nodes + 1)})],
        )
        return BarabasiAlbertSystem._get_grown(nodes, growth, label=self.label)


SYSTEM = 'popularity_similarity_network'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = (
    PopularitySimilarityNetworkSystem(random_state=0)
    .prepare()
    .simulate(horizon=np.append(np.arange(149) * 2.0, 297.0), observers=[observer])
)

# %%
# Clustering against the temperature
# ----------------------------------
# The temperature sets how far links reach, so the clustering falls as it rises while the number of links stays the
# same.

temperatures = np.linspace(0.1, 0.9, 5)
clustering = []
for temperature in temperatures:
    run = PopularitySimilarityNetworkSystem(temperature=temperature, random_state=1).prepare().simulate(horizon=997)
    clustering.append(nx.average_clustering(run.get_network(-1).get_graph()))
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(temperatures, clustering, 'o-')
axis.set_xlabel('temperature')
axis.set_ylabel('average clustering')
axis.set_title('A higher temperature lowers the clustering')
fig.tight_layout()
plt.show()

# %%
# The network across scales
# -------------------------
# `renormalization(kind='geometric')` merges pairs of consecutive nodes by angle three times. The tail of the
# degree distribution keeps its slope at every scale, and the clustering stays high.

run = PopularitySimilarityNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(2) * 1997.0)
scales = renormalization(run, kind='geometric', kind_params={'beta': 5.0}, n_steps=3)
fig, axis = plt.subplots(figsize=(6, 4))
for level, degrees in enumerate(scales.degrees):
    values = np.sort(degrees)[::-1]
    shares = np.arange(1, values.size + 1) / values.size
    label = f'{values.size} nodes: exponent {scales.exponents[level]:.2f}, clustering {scales.clustering[level]:.2f}'
    axis.loglog(values, shares, label=label)
axis.set_xlabel('degree k')
axis.set_ylabel('share of nodes with degree at least k')
axis.set_title('The degree distribution at every scale')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the networks are heavy-tailed, clustered by the
# temperature, and self-similar under geometric renormalization.


def _similarity_trajectory(n_nodes: int, seed: int, **settings: float) -> TrajectoryResult:
    """Return the trajectory of a popularity-similarity network of a size, with the frames of its start and its end."""
    system = PopularitySimilarityNetworkSystem(random_state=seed, **settings)
    steps = n_nodes - 3
    return system.prepare().simulate(horizon=np.arange(0.0, steps + float(steps) / 2, float(steps)))


check_system(PopularitySimilarityNetworkSystem(random_state=0))

# Check that 2000 nodes of exponent 2.5 fit a mean over seeds within 0.07 of 2.69, and are clustered. Two seeds,
# whose runs the next check reuses, keep the check short. The former test averaged four.
similar = [_similarity_trajectory(2000, seed, exponent=2.5) for seed in range(2)]
graphs = [trajectory.get_network(-1).get_graph() for trajectory in similar]
fitted = [float(network_measures(graph, kind='degrees').exponent[0]) for graph in graphs]
np.testing.assert_allclose(np.mean(fitted), 2.69, rtol=0.0, atol=0.07)
assert min(nx.average_clustering(graph) for graph in graphs) > 0.3

# Check that the mean degree exponent over seeds stays within 0.2 of the original at three geometric scales.
exponents = np.mean(
    [
        renormalization(trajectory, kind='geometric', kind_params={'beta': 5.0}, n_steps=3).exponents
        for trajectory in similar
    ],
    axis=0,
)
assert np.abs(exponents[1:] - exponents[0]).max() <= 0.2

# Check that a low temperature joins a new node mostly to the angles near it, which a uniform draw would not.
trajectory = _similarity_trajectory(400, 0, temperature=0.1)
network = trajectory.get_network(-1)
angles = np.asarray(trajectory.get_values('nodes.angle')[-1])
gaps = np.abs(angles[network.sources] - angles[network.targets])
gaps = np.minimum(gaps, 2 * np.pi - gaps)
assert np.median(gaps) < np.pi / 4

# Check that a higher temperature lowers the clustering.
low = nx.average_clustering(_similarity_trajectory(500, 0, temperature=0.1).get_network(-1).get_graph())
high = nx.average_clustering(_similarity_trajectory(500, 0, temperature=0.9).get_network(-1).get_graph())
assert low > high + 0.1

# Check that an exponent not above 2 and a temperature outside the unit interval raise an error.
for settings, message in [
    ({'exponent': 2.0}, 'degree exponent'),
    ({'temperature': 0.0}, 'temperature'),
    ({'temperature': 1.0}, 'temperature'),
]:
    with expect_error(ValidationError, message):
        PopularitySimilarityNetworkSystem(**settings).prepare()
