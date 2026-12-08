"""Bounded confidence systems: compromise between agents whose opinions are close.

They compromise in pairs or all at once.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.special import expit

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import neighbors, where
from ....core.components.spaces import BaseSpace, Neighborhood, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ._random_pairs import RandomPairsInteraction

PAIR = 2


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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import ConfidentElement
        >>> ConfidentElement('people', opinion=0.1).opinion
        0.1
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


class DiscussantView(AgentViewProtocol, Protocol):
    """View of an agent of the Deffuant bounded confidence system, with its `opinion`."""

    opinion: float


class DiscussantElement(Element):
    """Agent of the Deffuant system, with a continuous opinion.

    The encounters hold the confidence bound and the convergence.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, between 0 and 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import DiscussantElement
        >>> group = DiscussantElement('people', opinion=0.5, n_members=10)
        >>> group.label, type(group).__name__, group.n_members
        ('people', 'DiscussantElement', 10)
    """

    _visual = ('histograms', {'color_by': 'opinion', 'color_range': (0.0, 1.0), 'histogram_first': True})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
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

    Examples:
        >>> import networkx as nx
        >>> import numpy as np
        >>> from skcomplex.core.components.spaces import NetworkSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.social.opinion_dynamics import ConfidenceCouplingInteraction, ConfidentElement
        >>> network = NetworkSpace(nx.complete_graph(3))
        >>> people = ConfidentElement('people', opinion=[0.1, 0.2, 0.9], space=network)
        >>> coupling = ConfidenceCouplingInteraction('compromise', target='people', confidence=0.2)
        >>> system = System(elements=[people], interactions=[coupling])
        >>> opinions = system.prepare().simulate(horizon=1).get_values('people.opinion')
        >>> np.round(opinions[-1], 6).tolist()
        [0.15, 0.15, 0.9]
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


class EncountersInteraction(RandomPairsInteraction):
    """Random binary encounters of the Deffuant system.

    There are as many per step as there are agents. In every encounter two random agents move towards each other by the
    convergence fraction of their difference when a Bernoulli outcome, drawn by the name `outcome`, is 1. Without a
    steepness the outcome is 1 when their opinions differ by less than the confidence bound. With a steepness `rho` it
    is 1 with the probability `1 / (1 + exp(-rho * (confidence - |x_u - x_v|)))` of Lenti et al. (2023), which
    approaches the threshold as `rho` grows. Runs record and replay the outcomes.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of discussants.

        phase:
            The phase of the step the encounters run in, or `None` for the default phase.

        steepness:
            The steepness `rho` of the probability of a compromise, or `None` for the deterministic threshold.

        confidence:
            The largest opinion difference at which two agents still compromise.

        convergence:
            The fraction of the opinion difference by which each agent of a compromising pair moves.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import EncountersInteraction
        >>> EncountersInteraction('meetings', target='people', steepness=20.0).steepness
        20.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
        steepness: float | None = None,
        confidence: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        convergence: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label, target=target, phase=phase)
        self.steepness = steepness
        self.confidence = confidence
        self.convergence = convergence

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Move the opinions of a pair towards each other when their drawn outcome is 1.

        Args:
            members:
                The two discussants of the encounter.

            system:
                The system view of the rule.
        """
        first, second = cast(list[DiscussantView], members)
        difference = second.opinion - first.opinion
        gap = system.get_parameter('confidence') - abs(difference)
        probability = float(gap > 0) if self.steepness is None else float(expit(self.steepness * gap))
        if system.draw('outcome', 'bernoulli', p=probability):
            convergence = system.get_parameter('convergence')
            first.opinion += convergence * difference
            second.opinion -= convergence * difference


class DeffuantSystem(BaseSystem):
    """The Deffuant bounded confidence system.

    Its opinions settle into about `1 / (2 * confidence)` clusters. The system has the group `people`.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        confidence:
            The largest opinion difference at which two agents compromise.

        convergence:
            The fraction of the difference by which each agent of a compromising pair moves.

        steepness:
            The steepness of the probability that a pair compromises, after Lenti et al. (2023), or `None` for the
            deterministic threshold of the confidence.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Deffuant et al. 2000
        - Castellano, Fortunato, and Loreto 2009
        - Gros 2015
        - Lenti et al. 2023

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import DeffuantSystem
        >>> DeffuantSystem(n_agents=20, random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 50

    _topics = ('opinion', 'agents', 'bounded confidence', 'clusters')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        confidence: float = 0.2,
        convergence: float = 0.5,
        steepness: float | None = None,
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
        self.convergence = convergence
        self.steepness = steepness

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        opinions = check_random_state(self.random_state).random(self.n_agents)
        people = DiscussantElement('people', opinion=opinions, n_members=self.n_agents)
        encounters = EncountersInteraction(
            'meetings',
            target='people',
            steepness=self.steepness,
            confidence=self.confidence,
            convergence=self.convergence,
        )
        return System(self.label, elements=[people], interactions=[encounters])


class HegselmannKrauseSystem(BaseSystem):
    """The Hegselmann-Krause system.

    Its opinions freeze within a few steps into clusters about `2 ε` apart. Every step every agent moves at once to the
    mean opinion of its neighbours, itself included, whose opinions lie within the confidence `ε` of its own. On the
    complete graph the opinions settle into about `1 / (2 ε)` clusters. The system has the group `people` on the nodes
    of the network.

    `simulate()` runs to time 30 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.social.opinion_dynamics import HegselmannKrauseSystem
        >>> trajectory = HegselmannKrauseSystem(
        ...     n_agents=50, confidence=0.3, random_state=0).prepare().simulate(horizon=20)
        >>> len(np.unique(np.round(trajectory.get_values('people.opinion')[-1], 6))) <= 3
        True
    """

    _horizon = 30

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
