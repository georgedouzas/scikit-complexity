"""
# Hegselmann-Krause

Every step every agent moves at once to the mean opinion of the agents within its confidence `ε = 0.15`. Uniform
opinions contract within a few steps into three frozen clusters, the three bars of the histogram, more than `ε`
apart.
"""

# %%
# The 200 agents sit on the complete graph. The histogram of the opinions comes first, followed by their mean and
# spread over time.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import neighbors, where
from skcomplex.core.components.spaces import BaseSpace, Neighborhood, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class ConfidentElement(Element):
    """Agent of the Hegselmann-Krause system.

    It holds an opinion. `ConfidenceCouplingInteraction` moves every agent each step to the mean opinion of the
    neighbours, itself included, whose opinions differ from its own by less than the confidence it holds.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The opinion, between 0 and 1.

        space:
            The space with one member per site, or `None` for one member.
    """

    _visual = ('histograms', {'color_range': (0.0, 1.0), 'histogram_first': True})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.opinion = opinion


class ConfidenceCouplingInteraction(Interaction):
    """Hegselmann-Krause coupling of the opinions of agents.

    Every step every agent takes at once the mean opinion of its neighbours, itself included, whose opinions differ from
    its own by less than the parameter `confidence`. It is the map form of coupling with the normalized mean over the
    neighbours of the network weighted by the indicator of the confidence.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of agents, on the nodes of a network.

        state:
            The name of the state that holds the opinions.

        confidence:
            The largest opinion difference of a neighbour an agent still listens to.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'opinion',
        confidence: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.confidence = confidence

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next opinion, the mean of the trusted opinions of the agent and its neighbours, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        member = context.target
        opinion, other = getattr(member, self.state), getattr(member.other, self.state)
        trust = where(abs(other - opinion) < context.confidence, 1, 0)
        mean = neighbors(
            other,
            kind='normalized-mean',
            neighborhood=Neighborhood('adjacency', {'center': True}),
            weights=trust,
        )
        self.laws_: list[BaseLaw] = [UpdateLaw(opinion, mean)]


class HegselmannKrauseSystem(BaseSystem):
    """The Hegselmann-Krause system.

    Its opinions freeze within a few steps into clusters about `2 ε` apart. Every step every agent moves at once to the
    mean opinion of its neighbours, itself included, whose opinions lie within the confidence `ε` of its own. On the
    complete graph the opinions settle into about `1 / (2 ε)` clusters. The system has the group `people` on the nodes
    of the network.

    Args:
        n_agents:
            The number of agents, the nodes of the complete graph when no graph is given.

        confidence:
            The confidence `ε`.

        graph:
            The network of the agents, or `None` for the complete graph.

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
        - Hegselmann and Krause 2002
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('opinion', 'bounded confidence', 'clusters', 'network', 'synchronous')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        confidence: float = 0.15,
        graph: nx.Graph | None = None,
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
        self.n_agents = n_agents
        self.confidence = confidence
        self.graph = graph

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        space = NetworkSpace(self.graph if self.graph is not None else nx.complete_graph(self.n_agents)).prepare()
        opinions = check_random_state(self.random_state).random(space.size_)
        people = ConfidentElement('people', opinion=opinions, space=space)
        coupling = ConfidenceCouplingInteraction('compromise', target='people', confidence=self.confidence)

        return System(self.label, elements=[people], interactions=[coupling])


SYSTEM = 'hegselmann_krause'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = HegselmannKrauseSystem(random_state=0).prepare().simulate(observers=[observer], horizon=20)
opinions = trajectory.get_values('people.opinion')

# %%
# Trajectories and the number of clusters
# ---------------------------------------
# Every opinion should stop moving after a handful of steps, and the number of clusters should follow about
# `1 / (2 ε)` as the confidence shrinks.

confidences = np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.3])
clusters = []
for confidence in confidences:
    run = HegselmannKrauseSystem(confidence=confidence, random_state=0).prepare().simulate(horizon=40)
    clusters.append(np.unique(np.round(run.get_values('people.opinion')[-1], 6)).size)
fig, (paths, counts) = plt.subplots(1, 2, figsize=(11, 4))
paths.plot(trajectory.times, opinions, lw=0.5, color='C0')
paths.set_xlabel('step')
paths.set_ylabel('opinion')
paths.set_title('Opinions freeze into clusters')
counts.plot(confidences, clusters, 'o', label='simulated')
counts.plot(confidences, 1 / (2 * confidences), 'k--', label=r'$1 / (2\varepsilon)$')
counts.set_xlabel('confidence ε')
counts.set_ylabel('number of clusters')
counts.set_title('Fewer clusters at larger confidence')
counts.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the opinions freeze into clusters of the confidence, each
# the mean of its trusted neighbours.


check_system(HegselmannKrauseSystem(random_state=0))

# The opinions settle into about `1 / (2 ε)` clusters that stop moving.
for confidence, clusters in [(0.3, 1), (0.15, 3), (0.08, 6)]:
    system = HegselmannKrauseSystem(n_agents=300, confidence=confidence, random_state=0).prepare().system_
    opinions = system.set_params(random_state=0).prepare().simulate(horizon=40).get_values('people.opinion')
    found = np.unique(np.round(opinions[-1], 6))
    assert abs(found.size - clusters) <= 1
    assert np.allclose(opinions[-1], opinions[-2], atol=1e-12)
    assert np.all(np.diff(found) > confidence)

# One step gives every agent the mean opinion of the trusted neighbours, itself included.
opinions = np.array([0.1, 0.2, 0.35, 0.9, 0.95])
people = ConfidentElement('people', opinion=opinions, space=NetworkSpace(nx.complete_graph(5)))
system = System(
    elements=[people],
    interactions=[ConfidenceCouplingInteraction('compromise', target='people', confidence=0.2)],
)
values = system.prepare().simulate(horizon=1).get_values('people.opinion')[-1]
close = np.abs(opinions[None, :] - opinions[:, None]) < 0.2
np.testing.assert_allclose(values, (close * opinions).sum(1) / close.sum(1), atol=1e-12)

# The system builds its components with its default parameters.
assert HegselmannKrauseSystem().prepare().system_.elements

# The coupling holds the confidence, and a tiny confidence freezes the opinions.
coupling = HegselmannKrauseSystem(n_agents=30, random_state=0).prepare().system_
assert coupling.get_params()['compromise__confidence'] == 0.15
opinions = coupling.set_params(compromise__confidence=1e-9).prepare().simulate(horizon=3).get_values('people.opinion')
assert np.allclose(opinions[-1], opinions[0])
