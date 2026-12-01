"""Opinion dynamics systems: voting and majority rules."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, IntArray, Observable, Role, check_random_state

MAJORITY = 5
UPDATES = ('random-sequential', 'single')
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True})


class MajorityVoterElement(Element):
    """Cell that takes the majority opinion of its Moore neighbourhood.

    The neighbourhood includes the cell itself. The majority rule is a `MajorityRuleInteraction` of the lattice, which
    `MajorityRuleSystem` adds.

    Args:
        label:
            The label of the cell or the lattice group.

        opinion:
            The initial opinion, 0 or 1.

        space:
            The space with one member per site, or `None` for one member.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import MajorityVoterElement
        >>> MajorityVoterElement('cell', opinion=1).opinion
        1
    """

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.opinion = opinion


class VariantVoterView(AgentViewProtocol, Protocol):
    """View of an agent of the voter system variants.

    Its states and parameters are attributes.
    """

    opinion: float
    contrarian: float
    threshold: float


class VariantVoterElement(Element):
    """Agent of the voter system variants.

    It is an imitator, a threshold voter, or a contrarian. With a threshold of 0 the voting copies a random neighbour
    into the agent, as in the voter system. With a positive threshold it gives the agent the opinion opposite to its own
    when the share of neighbours that hold it exceeds the threshold, so a threshold of 0.5 gives the majority rule. A
    contrarian adopts the opposite of what it would otherwise adopt.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        contrarian:
            Whether the agent is a contrarian, 1, or not, 0.

        threshold:
            The share of disagreeing neighbours above which the agent changes its opinion, or 0 to copy a random
            neighbour.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VariantVoterElement
        >>> group = VariantVoterElement('voters', threshold=0.5, n_members=10)
        >>> group.label, type(group).__name__, group.n_members
        ('voters', 'VariantVoterElement', 10)
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        contrarian: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        threshold: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion
        self.contrarian = contrarian
        self.threshold = threshold


class VoterView(AgentViewProtocol, Protocol):
    """View of an agent of the voter system.

    Its states and parameters are attributes.
    """

    opinion: float


class VoterElement(Element):
    """Agent of the voter system on a network.

    The imitation sets its opinion to that of a random neighbour.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VoterElement
        >>> group = VoterElement('voters', opinion=1.0, n_members=20)
        >>> group.label, type(group).__name__, group.n_members
        ('voters', 'VoterElement', 20)
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class VariantVotingInteraction(Interaction):
    """Voting of the voter system variants.

    Every voter in turn takes the opinion of its variant. A voter of threshold 0 copies a random neighbour. A voter of
    positive threshold adopts the opinion opposite to its own when the share of neighbours that hold it exceeds the
    threshold. A contrarian adopts the opposite of what it would otherwise adopt. The voters update one after the other
    in a new random order every step, each reading the opinions the voters before it set, and a voter without a
    neighbouring voter keeps its opinion.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of voters.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VariantVotingInteraction
        >>> VariantVotingInteraction('voting', target='voters').target
        'voters'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of the agents, one after the other in a new random order, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of the agents one after the other in a new random order."""
        agents = cast(list[VariantVoterView], system.get_agents('target'))
        for index in system.random_state.permutation(len(agents)):
            agent = agents[int(index)]
            if agent.alive:
                agent.opinion = float(self._get_opinion(agent, system))

    def _get_choice(
        self,
        agent: VariantVoterView,
        neighbors: list[VariantVoterView],
        system: SystemViewProtocol,
    ) -> float:
        """Return the opinion a voter that conforms would take."""
        if agent.threshold <= 0:
            return float(neighbors[int(system.random_state.integers(len(neighbors)))].opinion)
        disagreeing = sum(neighbor.opinion != agent.opinion for neighbor in neighbors) / len(neighbors)
        return float(1 - agent.opinion) if disagreeing > agent.threshold else float(agent.opinion)

    def _get_opinion(self, agent: VariantVoterView, system: SystemViewProtocol) -> float:
        """Return the opinion of the voter's variant, inverted for a contrarian."""
        neighbors = cast(list[VariantVoterView], [item for item in agent.get_neighbors() if item.group == agent.group])
        if not neighbors:
            return float(agent.opinion)
        choice = self._get_choice(agent, neighbors, system)
        return 1 - choice if agent.contrarian else choice


class VoterImitationInteraction(Interaction):
    """Imitation of the voter system.

    A voter adopts the opinion of a random neighbour. Under the update `'random-sequential'` every voter updates once
    per step, one after the other in a new random order, each reading the opinions the voters before it set. Under
    `'single'` one voter drawn uniformly updates per step, so a step is one update. A voter without a neighbouring voter
    keeps its opinion.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of voters.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step.

    Raises:
        ValidationError:
            The update is unknown.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VoterImitationInteraction
        >>> VoterImitationInteraction('imitation', target='voters', update='single').update
        'single'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role, update: str = 'random-sequential') -> None:
        super().__init__(label)
        self.target = target
        self.update = update

    def _check(self) -> None:
        """Raise an error for an unknown update.

        Raises:
            ValidationError:
                The update is neither `'random-sequential'` nor `'single'`.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r} of {self.label}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of the agents, by the update, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of one voter drawn uniformly, or of every voter one after the other in a new random order."""
        agents = cast(list[VoterView], system.get_agents('target'))
        if self.update == 'single':
            agent = agents[int(system.random_state.integers(len(agents)))]
            agent.opinion = float(self._get_opinion(agent, system))
            return
        for index in system.random_state.permutation(len(agents)):
            agent = agents[int(index)]
            if agent.alive:
                agent.opinion = float(self._get_opinion(agent, system))

    def _get_opinion(self, agent: VoterView, system: SystemViewProtocol) -> float:
        """Return the opinion of a random neighbouring voter.

        Without one, it is the voter's own.
        """
        neighbors = cast(list[VoterView], [item for item in agent.get_neighbors() if item.group == agent.group])
        if not neighbors:
            return float(agent.opinion)
        return float(neighbors[int(system.random_state.integers(len(neighbors)))].opinion)


class MajorityRuleInteraction(Interaction):
    """Majority rule of voters on a lattice: every voter takes the opinion of most of its Moore neighbourhood.

    The neighbourhood holds the voter and its eight neighbours, so it has no ties, and a voter takes opinion 1 when at
    least five of the nine hold it.

    Args:
        label:
            The label of the interaction.

        target:
            The voters whose state `opinion` the rule updates.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import MajorityRuleInteraction
        >>> MajorityRuleInteraction('majority', target='voters').target
        'voters'
    """

    def __init__(self, label: str, *, target: Role = 'voters') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _is_majority(total: IntArray) -> npt.NDArray[np.bool_]:
        """Return whether the opinions 1 of a Moore neighbourhood are a majority.

        The neighbourhood has nine cells.
        """
        return total >= MAJORITY

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the majority rule of the opinions as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        opinion = context.target.opinion
        self.laws_: list[BaseLaw] = [
            UpdateLaw(opinion, self._is_majority, neighborhood=MOORE, rule='totalistic', label=self.label),
        ]


class MajorityRuleSystem(BaseSystem):
    """Voters that take the majority opinion of their neighbourhood.

    The opinions coarsen into domains. Every step every voter takes the opinion of the majority of its eight Moore
    neighbours and keeps its own when they tie, the majority rule of Argun et al. (2021, section 4.3). The system has
    the opinions `voters.opinion`.

    Args:
        shape:
            The number of rows and columns.

        density:
            The probability that a voter starts with opinion 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Argun et al. 2021
        - Gärtner and Zehmakan 2017

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import MajorityRuleSystem
        >>> MajorityRuleSystem(shape=(10, 10), random_state=0).prepare().system_.elements[0].opinion.size
        100
    """

    _topics = ('lattice', 'opinion', 'voting')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        density: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50,
        dt: float | None = 1,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.shape = shape
        self.density = density

    @staticmethod
    def _get_random_cells(
        shape: Sequence[int],
        density: float,
        random_state: int | np.random.Generator | None,
    ) -> Array:
        """Return cells that are 1 with a probability and 0 otherwise."""
        return (check_random_state(random_state).random(tuple(shape)) < density).astype(float)

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components built from the model parameters."""
        super()._prepare(context)
        values = self._get_random_cells(self.shape, self.density, self.random_state)
        self.system_ = System(
            self.label,
            elements=[
                MajorityVoterElement('voters', opinion=values, space=LatticeSpace(tuple(self.shape))),
            ],
            interactions=[
                MajorityRuleInteraction('majority', target='voters'),
            ],
        )


class VoterSystem(BaseSystem):
    """A voter system with one voter per node of a network.

    Under the default update `'random-sequential'` every voter adopts the opinion of a random neighbour once per step,
    in a new random order. Under `'single'` one voter drawn uniformly adopts it per step, so a step is one update and
    the magnetisation weighted by degree is a martingale, which makes the chance of consensus at opinion 1 equal to its
    initial value. The system has the group `voters`, whose opinions are the state `voters.opinion` in node order, so
    `simulate(initial_state={'voters.opinion': x0})` starts them from chosen opinions in place of the drawn ones.

    Args:
        graph:
            The NetworkX graph, or `None` for a ring of 50 nodes each linked to its four nearest neighbours.

        share:
            The share of voters with opinion 1.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    Raises:
        ValidationError:
            The update is unknown.

    References:
        - Holley and Liggett 1975

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.social.opinion_dynamics import VoterSystem
        >>> VoterSystem(graph=nx.cycle_graph(8), random_state=0).prepare().system_.elements[0].n_members
        8
        >>> system = VoterSystem(graph=nx.star_graph(3), random_state=0).prepare()
        >>> trajectory = system.simulate(until=1, initial_state={'voters.opinion': [1.0, 0.0, 0.0, 1.0]})
        >>> trajectory.get_agents('voters', 0).values['opinion'].tolist()
        [1.0, 0.0, 0.0, 1.0]
    """

    _topics = ('opinion', 'agents', 'network')

    def __init__(
        self,
        *,
        graph: object = None,
        share: float = 0.5,
        update: str = 'random-sequential',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 100,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.graph = graph
        self.share = share
        self.update = update

    def _check(self) -> None:
        """Raise an error for an unknown update.

        Raises:
            ValidationError:
                The update is neither `'random-sequential'` nor `'single'`.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r} of {type(self).__name__}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components built from the model parameters."""
        super()._prepare(context)
        graph = self.graph
        rng = check_random_state(self.random_state)
        graph = nx.watts_strogatz_graph(50, 4, 0.0) if graph is None else graph
        size = nx.number_of_nodes(graph)
        opinions = (rng.random(size) < self.share).astype(float)
        self.system_ = System(
            self.label,
            elements=[VoterElement('voters', opinion=opinions, n_members=size)],
            interactions=[VoterImitationInteraction('imitation', target='voters', update=self.update)],
            space=NetworkSpace(graph),
        )


class VoterVariantsSystem(BaseSystem):
    """Voter system variants on a network.

    They have threshold voters and a share of contrarians. The system has the group `voters`.

    Args:
        graph:
            The NetworkX graph, or `None` for a ring of 50 nodes each linked to its four nearest neighbours.

        threshold:
            The share of disagreeing neighbours above which a voter changes its opinion, 0.5 for the majority rule, or
            0 to copy a random neighbour.

        contrarians:
            The share of voters that are contrarians.

        share:
            The share of voters with opinion 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Thurner, Hanel, and Klimek 2018
        - Galam 2004

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.social.opinion_dynamics import VoterVariantsSystem
        >>> VoterVariantsSystem(graph=nx.cycle_graph(8), random_state=0).prepare().system_.elements[0].n_members
        8
    """

    _topics = ('opinion', 'agents', 'network', 'voting', 'contrarians')

    def __init__(
        self,
        *,
        graph: object = None,
        threshold: float = 0.5,
        contrarians: float = 0.1,
        share: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 100,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.graph = graph
        self.threshold = threshold
        self.contrarians = contrarians
        self.share = share

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components built from the model parameters."""
        super()._prepare(context)
        graph = self.graph
        rng = check_random_state(self.random_state)
        graph = nx.watts_strogatz_graph(50, 4, 0.0) if graph is None else graph
        size = nx.number_of_nodes(graph)
        voters = VariantVoterElement(
            'voters',
            opinion=(rng.random(size) < self.share).astype(float),
            contrarian=(rng.random(size) < self.contrarians).astype(float),
            threshold=self.threshold,
            n_members=size,
        )
        self.system_ = System(
            self.label,
            elements=[voters],
            interactions=[VariantVotingInteraction('voting', target='voters')],
            space=NetworkSpace(graph),
        )
