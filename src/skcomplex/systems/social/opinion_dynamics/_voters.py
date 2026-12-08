"""Opinion dynamics systems: voters on networks, majority rules, and coevolving networks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, exp, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, neighbors, where
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, IntArray, Observable, PerMember, Role, check_random_state

MAJORITY = 5
UPDATES = ('random-sequential', 'single')
NETWORKS = ('fixed', 'coevolving')
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True})
OPINION_VISUAL = ('sites', {'states': ['opinion'], 'low': 0.0, 'high': 1.0})
SMALLEST_DEGREE = 1e-9
FIRST_OPINION_SHARE = 0.5
REWIRING = 0.3
ACTIVITY = 0.5
DECIDING = 0.1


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


class VoterView(AgentViewProtocol, Protocol):
    """View of a voter of the voter system.

    Its states are attributes.
    """

    opinion: float


class VoterElement(Element):
    """Voter of the voter system on a network.

    It holds a binary opinion, and the voting holds whether it is a contrarian.

    Args:
        label:
            The label of the voter or group.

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


class VotingInteraction(Interaction):
    """Voting of the voter system on a network.

    With a threshold of 0 a voter adopts the opinion of a random neighbour. With a positive threshold it adopts the
    opinion opposite to its own when the share of neighbours that hold it exceeds the threshold, so a threshold of 0.5
    gives the majority rule. A contrarian adopts the opposite of what it would otherwise adopt. Under the update
    `'random-sequential'` every voter updates once per step, one after the other in a new random order, each reading the
    opinions the voters before it set. Under `'single'` one voter drawn uniformly updates per step, so a step is one
    update. A voter without a neighbouring voter keeps its opinion.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of voters.

        threshold:
            The share of disagreeing neighbours above which a voter changes its opinion, or 0 to copy a random
            neighbour.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step.

        contrarian:
            Whether every voter is a contrarian, 1, or not, 0.

    Raises:
        ValidationError:
            The update is unknown or the threshold is negative.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VotingInteraction
        >>> VotingInteraction('voting', target='voters', update='single').update
        'single'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        threshold: float = 0.0,
        update: str = 'random-sequential',
        contrarian: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.threshold = threshold
        self.update = update
        self.contrarian = contrarian

    def _check(self) -> None:
        """Raise an error for an unknown update or a negative threshold.

        Raises:
            ValidationError:
                The update is neither `'random-sequential'` nor `'single'`, or the threshold is negative.
        """
        super()._check()
        if self.update not in UPDATES:
            error_msg = f'Unknown update {self.update!r} of {self.label}. Use one of {", ".join(UPDATES)}.'
            raise ValidationError(error_msg)
        if self.threshold < 0:
            error_msg = f'The threshold of {self.label} must not be negative, not {self.threshold!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of the voters, by the update, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of one uniformly drawn voter, or of every voter in turn.

        Every voter is updated one after the other in a new random order.
        """
        agents = cast(list[VoterView], system.get_agents('target'))
        if self.update == 'single':
            agent = agents[int(system.random_state.integers(len(agents)))]
            agent.opinion = float(self._get_opinion(agent, system))
            return
        for index in system.random_state.permutation(len(agents)):
            agent = agents[int(index)]
            if agent.alive:
                agent.opinion = float(self._get_opinion(agent, system))

    def _get_choice(self, agent: VoterView, neighbors: list[VoterView], system: SystemViewProtocol) -> float:
        """Return the opinion a voter that conforms would take."""
        if self.threshold <= 0:
            return float(neighbors[int(system.random_state.integers(len(neighbors)))].opinion)
        disagreeing = sum(neighbor.opinion != agent.opinion for neighbor in neighbors) / len(neighbors)
        return float(1 - agent.opinion) if disagreeing > self.threshold else float(agent.opinion)

    def _get_opinion(self, agent: VoterView, system: SystemViewProtocol) -> float:
        """Return the opinion the voter adopts, inverted for a contrarian.

        Without a neighbouring voter, it is the voter's own.
        """
        neighbors = cast(list[VoterView], [item for item in agent.get_neighbors() if item.group == agent.group])
        if not neighbors:
            return float(agent.opinion)
        choice = self._get_choice(agent, neighbors, system)
        return 1 - choice if system.get_parameter('contrarian', agent) else choice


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

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns.

        density:
            The probability that a voter starts with opinion 1.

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
        - Argun et al. 2021
        - Gärtner and Zehmakan 2017

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import MajorityRuleSystem
        >>> MajorityRuleSystem(shape=(10, 10), random_state=0).prepare().system_.elements[0].opinion.size
        100
    """

    _horizon = np.arange(51.0)

    _topics = ('lattice', 'opinion', 'voting')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        density: float = 0.5,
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

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        values = self._get_random_cells(self.shape, self.density, self.random_state)
        return System(
            self.label,
            elements=[
                MajorityVoterElement('voters', opinion=values, space=LatticeSpace(tuple(self.shape))),
            ],
            interactions=[
                MajorityRuleInteraction('majority', target='voters'),
            ],
        )


class CoevolvingVoterElement(Element):
    """Voter of a coevolving network, with a binary opinion and its degree.

    It also holds its number of discordant neighbours. Every step a voter is active with probability `activity` and
    picks a random neighbour. When the neighbour disagrees, the voter copies its opinion with probability
    `1 - rewiring`, and otherwise the interaction `SeparationInteraction` moves the edge to a random voter who agrees
    with it. The copying and the separations of `VoterSystem` hold `activity` and `rewiring`.

    Args:
        label:
            The label of the voter or the group.

        opinion:
            The opinion, 0 or 1.

        degree:
            The number of neighbours, read at the start of every step.

        space:
            The network whose nodes hold the voters, or `None` for one voter.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import CoevolvingVoterElement
        >>> CoevolvingVoterElement('voters', opinion=1.0).opinion
        1.0
    """

    _visual = OPINION_VISUAL

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.opinion = opinion
        self.degree = degree


class ClubMemberElement(Element):
    """Agent that is in a club (spin 1) or out of it (spin 0).

    A heat bath aligns it with the agents it knows. Every step an agent reconsiders with probability `deciding` and then
    joins with probability `1 / (1 + exp(-2 β h))`, where the field `h` counts the acquaintances in the club minus those
    out of it, plus the appeal of the club. The interaction `SeparationInteraction` dissolves acquaintances between a
    member and an outsider and reforms them towards an agent of the same side. The choice and the separations of
    `JoinAClubSystem` hold `beta`, `appeal`, `deciding`, `activity` and `rewiring`.

    Args:
        label:
            The label of the agent or group.

        opinion:
            1 for a member of the club and 0 for an outsider.

        degree:
            The number of acquaintances, read at the start of every step.

        space:
            The network whose nodes hold one agent each, or `None` for one agent.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import ClubMemberElement
        >>> ClubMemberElement('agents', opinion=1.0).opinion
        1.0
    """

    _visual = OPINION_VISUAL

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.opinion = opinion
        self.degree = degree


class SeparationInteraction(Interaction):
    """Rewiring of discordant edges by one end.

    It keeps the edge and moves its other end to a like-minded node, a request to rewire the edges of the voters. The
    end `keep` acts on an edge with probability `activity / degree` per step, and when it holds the opinion `opinion`
    and the other end does not, it rewires the edge with probability `rewiring`, drawing a new end among the voters of
    the opinion `opinion`.

    Args:
        label:
            The label of the interaction.

        among:
            The path of the voters on the nodes, whose edges the laws run on.

        keep:
            The end of an edge that acts and keeps the edge, `'source'` or `'target'`.

        opinion:
            The opinion of the end that acts, 0 or 1.

        activity:
            The probability that an end acts on its edges in a step.

        rewiring:
            The probability that an acting end with a discordant neighbour rewires the edge.

        along:
            The edges the laws run on, `'edges'` for the edges of the network of the voters.

        along_params:
            The settings of `along`, as `along_params` of `Interaction` takes them, or `None`.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import SeparationInteraction
        >>> SeparationInteraction('separation', among='voters', keep='target', opinion=0).keep
        'target'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        among: Role,
        keep: str = 'source',
        opinion: float = 1.0,
        activity: float = ACTIVITY,
        rewiring: float = REWIRING,
        along: str | None = 'edges',
        along_params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.keep = keep
        self.opinion = opinion
        self.activity = activity
        self.rewiring = rewiring

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the request to rewire an edge, with the probability of its acting end, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        request = {'toward': self._get_weight, 'keep': self.keep}
        self.laws_: list[BaseLaw] = [
            UpdateLaw(None, self._get_chance(context), request='rewire', request_params=request),
        ]

    def _get_weight(self, node: SimpleNamespace) -> object:
        """Return the weight of a candidate node as a new end.

        It is 1 when it holds the opinion of the acting end.
        """
        return node.opinion if self.opinion == 1 else 1 - node.opinion

    def _get_chance(self, namespace: SimpleNamespace) -> object:
        """Return the probability that the acting end rewires the edge.

        The edge is rewired when the ends hold different opinions.
        """
        actor, other = (namespace.source, namespace.target)[:: 1 if self.keep == 'source' else -1]
        chance = namespace.activity * namespace.rewiring / (actor.degree + SMALLEST_DEGREE)
        if self.opinion == 1:
            return chance * actor.opinion * (1 - other.opinion)
        return chance * (1 - actor.opinion) * other.opinion


class VoterSystem(BaseSystem):
    """A voter system with one voter per node of a network.

    On a fixed network, `network='fixed'`, every voter adopts the opinion of a random neighbour once per step under the
    default update `'random-sequential'`, in a new random order. Under `'single'` one voter drawn uniformly adopts it
    per step, so a step is one update and the magnetisation weighted by degree is a martingale, which makes the chance
    of consensus at opinion 1 equal to its initial value. A positive `threshold` makes threshold voters, which change
    their opinion when the share of disagreeing neighbours exceeds it, 0.5 for the majority rule, and `contrarians` is
    the share of voters that adopt the opposite of what they would otherwise adopt.

    On a coevolving network, `network='coevolving'`, every voter is active with probability `activity` per step and
    picks a random neighbour. When the neighbour disagrees, the voter copies its opinion with probability
    `1 - rewiring`, and otherwise moves the edge to a random voter who agrees with it. Below a critical rewiring
    probability, near 0.38 for mean degree 4, the network stays connected and discordant edges survive for long times,
    and above it the network splits into components of one opinion. The system then also has the group `ties` and the
    interactions `separation_*`.

    The system has the group `voters`, whose opinions are the state `voters.opinion` in node order, so
    the start data `prepare({'voters.opinion': x0})` starts them from chosen opinions in place of the drawn ones.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        graph:
            The NetworkX graph, or `None` for an Erdős-Rényi graph of `n_voters` nodes and mean degree `mean_degree`.

        n_voters:
            The number of voters of the graph built when `graph` is `None`.

        mean_degree:
            The mean degree of the graph built when `graph` is `None`.

        share:
            The share of voters with opinion 1.

        network:
            `'fixed'` for a network that never changes, or `'coevolving'` for one whose discordant edges rewire.

        threshold:
            The share of disagreeing neighbours above which a voter changes its opinion, or 0 to copy a random
            neighbour. Only a fixed network takes a positive one.

        contrarians:
            The share of voters that are contrarians. Only a fixed network takes a positive one.

        update:
            `'random-sequential'` for a sweep of every voter per step, or `'single'` for one voter drawn per step. Only
            a fixed network takes `'single'`.

        rewiring:
            The probability that an active voter with a discordant neighbour rewires instead of copying, or `None` for
            0.3. Only a coevolving network takes one.

        activity:
            The probability that a voter acts in a step, or `None` for 0.5. Only a coevolving network takes one.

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
            The network or the update is unknown, a share or a probability lies outside `[0, 1]`, or a setting does not
            apply to the network.

    References:
        - Holley and Liggett 1975
        - Galam 2004
        - Holme and Newman 2006
        - Vazquez, Eguíluz, and San Miguel 2008
        - Thurner, Hanel, and Klimek 2018

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.social.opinion_dynamics import VoterSystem
        >>> VoterSystem(graph=nx.cycle_graph(8), random_state=0).prepare().system_.elements[0].n_members
        8
        >>> system = VoterSystem(graph=nx.star_graph(3), random_state=0).prepare()
        >>> trajectory = system.prepare({'voters.opinion': [1.0, 0.0, 0.0, 1.0]}).simulate(horizon=1)
        >>> trajectory.get_agents('voters', 0).values['opinion'].tolist()
        [1.0, 0.0, 0.0, 1.0]
        >>> coevolving = VoterSystem(n_voters=30, network='coevolving', random_state=0).prepare()
        >>> trajectory = coevolving.simulate(horizon=5)
        >>> int(trajectory.get_network(-1).sources.size) == int(trajectory.get_network(0).sources.size)
        True
    """

    _horizon = 100

    _topics = ('opinion', 'agents', 'network', 'voting', 'contrarians', 'adaptive network', 'rewiring')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        n_voters: int = 50,
        mean_degree: float = 4.0,
        share: float = 0.5,
        network: str = 'fixed',
        threshold: float = 0.0,
        contrarians: float = 0.0,
        update: str = 'random-sequential',
        rewiring: float | None = None,
        activity: float | None = None,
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
        self.graph = graph
        self.n_voters = n_voters
        self.mean_degree = mean_degree
        self.share = share
        self.network = network
        self.threshold = threshold
        self.contrarians = contrarians
        self.update = update
        self.rewiring = rewiring
        self.activity = activity

    def _check(self) -> None:
        """Raise an error for an unknown option, a share out of range, or a setting the network does not take.

        Raises:
            ValidationError:
                The network or the update is unknown, a share or a probability lies outside `[0, 1]`, the threshold is
                negative, or a setting does not apply to the network.
        """
        super()._check()
        name = type(self).__name__
        for option, value, allowed in (('network', self.network, NETWORKS), ('update', self.update, UPDATES)):
            if value not in allowed:
                error_msg = f'Unknown {option} {value!r} of {name}. Use one of {", ".join(allowed)}.'
                raise ValidationError(error_msg)
        shares = (
            ('share', self.share),
            ('contrarians', self.contrarians),
            ('rewiring', self.rewiring),
            ('activity', self.activity),
        )
        for parameter, share in shares:
            if share is not None and not 0 <= share <= 1:
                error_msg = f'The {parameter} of {name} must lie in [0, 1], not {share!r}.'
                raise ValidationError(error_msg)
        if self.threshold < 0:
            error_msg = f'The threshold of {name} must not be negative, not {self.threshold!r}.'
            raise ValidationError(error_msg)
        if self.network == 'fixed' and (self.rewiring is not None or self.activity is not None):
            error_msg = f"The rewiring and the activity of {name} need a coevolving network. Give network='coevolving'."
            raise ValidationError(error_msg)
        if self.network == 'coevolving' and (self.threshold or self.contrarians or self.update != UPDATES[0]):
            error_msg = (
                f'The threshold, the contrarians and the update of {name} need a fixed network. '
                "Give network='fixed'."
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _count_neighbors(namespace: SimpleNamespace) -> object:
        """Return the number of neighbours of a voter."""
        return neighbors(1)

    @staticmethod
    def _copy_discordant(namespace: SimpleNamespace) -> object:
        """Return the opinion of a voter after it copies a random discordant neighbour.

        It copies with its probability.
        """
        voter = namespace.target
        discordant = neighbors(abs(voter.other.opinion - voter.opinion))
        copying = namespace.activity * (1 - namespace.rewiring) * discordant / (neighbors(1) + SMALLEST_DEGREE)
        return where(draw('u', 'uniform') < copying, 1 - voter.opinion, voter.opinion)

    @staticmethod
    def _get_coevolving(
        label: str,
        element: type[CoevolvingVoterElement | ClubMemberElement],
        space: NetworkSpace,
        opinions: np.ndarray,
        choice: Interaction,
        *,
        activity: float,
        rewiring: float,
    ) -> System:
        """Return a coevolving network of agents with opinions and its variable ties.

        The ties are rewired by separation at the rates `activity` and `rewiring`, and the degrees start at those of the
        initial network.
        """
        degrees = np.asarray([degree for _, degree in sorted(space.graph.degree())], dtype=float)
        agents = element('voters', opinion=opinions, degree=degrees, space=space)
        ties = Element('ties', space=space, on='edges')
        interactions = [
            Interaction(
                'degree',
                roles={'target': 'voters'},
                laws=lambda s: [UpdateLaw(s.target.degree, VoterSystem._count_neighbors(s))],
            ),
            choice,
            *(
                SeparationInteraction(
                    f'separation_{keep}_{int(opinion)}',
                    among='voters',
                    keep=keep,
                    opinion=opinion,
                    activity=activity,
                    rewiring=rewiring,
                )
                for keep in ('source', 'target')
                for opinion in (1.0, 0.0)
            ),
        ]
        return System(label, elements=[agents, ties], interactions=interactions, space=space)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = self.graph
        if graph is None:
            graph = nx.gnp_random_graph(self.n_voters, self.mean_degree / (self.n_voters - 1), seed=rng)
        size = nx.number_of_nodes(graph)
        opinions = (rng.random(size) < self.share).astype(float)
        if self.network == 'coevolving':
            rewiring = REWIRING if self.rewiring is None else self.rewiring
            activity = ACTIVITY if self.activity is None else self.activity
            copying = Interaction(
                'copying',
                roles={'target': 'voters'},
                params={'activity': activity, 'rewiring': rewiring},
                laws=lambda s: [UpdateLaw(s.target.opinion, self._copy_discordant(s))],
            )
            return self._get_coevolving(
                self.label,
                CoevolvingVoterElement,
                NetworkSpace(graph),
                opinions,
                copying,
                activity=activity,
                rewiring=rewiring,
            )
        voters = VoterElement('voters', opinion=opinions, n_members=size)
        voting = VotingInteraction(
            'voting',
            target='voters',
            threshold=self.threshold,
            update=self.update,
            contrarian=(rng.random(size) < self.contrarians).astype(float),
        )
        return System(self.label, elements=[voters], interactions=[voting], space=NetworkSpace(graph))


class JoinAClubSystem(BaseSystem):
    """Join-a-club spins.

    Agents join a club with their acquaintances while acquaintances follow the club. Agents of an Erdős-Rényi graph are
    in or out of a club, a spin, and choose by a heat bath with the inverse temperature `beta` in the field of their
    acquaintances and of the appeal of the club. Acquaintances across the club boundary dissolve and reform among agents
    on the same side. Without coupling the choices stay random and many acquaintances cross the boundary, and with
    strong coupling the members and the outsiders separate into communities with few acquaintances between them. The
    system has the groups `voters` and `ties`, the choice `choice` with the probability `deciding` that an agent
    reconsiders in a step, and the interaction `separation`.

    `simulate()` runs to time 150 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        mean_degree:
            The mean number of acquaintances.

        beta:
            The inverse temperature of the heat bath.

        appeal:
            The field of the club on every agent.

        rewiring:
            The probability that a reconsidered acquaintance across the club boundary reforms on one side.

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
        - Thurner et al. 2018
        - Biely, Hanel, and Thurner 2009

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import JoinAClubSystem
        >>> type(JoinAClubSystem(n_agents=30, random_state=0).prepare().system_.elements[0]).__name__
        'ClubMemberElement'
    """

    _horizon = 150

    _topics = ('opinion', 'spins', 'clubs', 'adaptive network', 'heat bath')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        mean_degree: float = 6.0,
        beta: float = 0.5,
        appeal: float = 0.0,
        rewiring: float = 0.5,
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
        self.mean_degree = mean_degree
        self.beta = beta
        self.appeal = appeal
        self.rewiring = rewiring

    @staticmethod
    def _choose_club(namespace: SimpleNamespace) -> object:
        """Return the choice of an agent that reconsiders.

        It joins by a heat bath in the field of its acquaintances.
        """
        agent = namespace.target
        field = neighbors(2 * agent.other.opinion - 1) + namespace.appeal
        joining = 1 / (1 + exp(-2 * namespace.beta * field))
        choice = where(draw('u', 'uniform') < joining, 1, 0)
        return where(draw('d', 'uniform') < namespace.deciding, choice, agent.opinion)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        space = NetworkSpace(nx.gnp_random_graph(self.n_agents, self.mean_degree / (self.n_agents - 1), seed=rng))
        opinions = (rng.random(self.n_agents) < FIRST_OPINION_SHARE).astype(float)
        choice = Interaction(
            'choice',
            roles={'target': 'voters'},
            params={'beta': self.beta, 'appeal': self.appeal, 'deciding': DECIDING},
            laws=lambda s: [UpdateLaw(s.target.opinion, self._choose_club(s))],
        )
        return VoterSystem._get_coevolving(
            self.label,
            ClubMemberElement,
            space,
            opinions,
            choice,
            activity=ACTIVITY,
            rewiring=self.rewiring,
        )
