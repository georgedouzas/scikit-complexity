"""Persuasion systems: agreeing pairs, majorities in small groups, and impact.

The impact is social.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, ZZ, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, reduction, where
from ....core.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ._random_pairs import NeighborhoodsInteraction

GROUPS = ('partition', 'sample')


@runtime_checkable
class PersuaderView(AgentViewProtocol, Protocol):
    """View of an agent of the Sznajd system.

    Its states and parameters are attributes.
    """

    opinion: float


class PersuaderElement(Element):
    """Agent of the Sznajd system, who convinces the neighbours of an agreeing pair.

    A step of an agent picks a random neighbour, and when both share an opinion every neighbour of either adopts it.
    On a ring this is the original one-dimensional rule, where the pair convinces the two agents beside it.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import PersuaderElement
        >>> group = PersuaderElement('people', opinion=1.0, n_members=10)
        >>> group.label, type(group).__name__, group.n_members
        ('people', 'PersuaderElement', 10)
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


class CitizenView(AgentViewProtocol, Protocol):
    """View of an agent of the Galam majority system.

    Its states and parameters are attributes.
    """

    opinion: float


class CitizenElement(Element):
    """Agent of the Galam majority system, who holds a binary opinion.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, 0 or 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import CitizenElement
        >>> group = CitizenElement('citizens', opinion=1.0, n_members=10)
        >>> group.label, type(group).__name__, group.n_members
        ('citizens', 'CitizenElement', 10)
    """

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


@runtime_checkable
class InfluenceeView(AgentViewProtocol, Protocol):
    """View of an agent of the social impact system, with its `opinion`."""

    opinion: float


class InfluenceeElement(Element):
    """Agent of the social impact system.

    It holds an opinion of -1 or 1. The impact holds the persuasiveness and the supportiveness of every agent, the decay
    of the distance, and the noise.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, -1 or 1.

        x:
            The column of the cell of the agent on a lattice, one per agent or shared.

        y:
            The row of the cell of the agent on a lattice, one per agent or shared.

        n_members:
            The number of agents, or `None` for one.

        space:
            The lattice the agents live on, whose axes `x` and `y` make `x` and `y` their cell, or `None`.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import InfluenceeElement
        >>> group = InfluenceeElement('people', opinion=-1.0, n_members=4)
        >>> group.label, type(group).__name__, group.n_members
        ('people', 'InfluenceeElement', 4)
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, ZZ] = 1.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.opinion = opinion
        self.x = x
        self.y = y


class DiscussionsInteraction(Interaction):
    """Discussions of the Galam system.

    They split the citizens into random groups that adopt their majority opinion, drawn again at every step. A tie in a
    group of even size goes to opinion 0, the status quo.

    Args:
        label:
            The label of the interaction.

        among:
            The path of the group of citizens.

        size:
            The number of citizens of every random group of the discussions, such as 3, the last group holding the
            remainder.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import DiscussionsInteraction
        >>> DiscussionsInteraction('talks', among='citizens', size=4).along_params
        {'size': 4}
    """

    def __init__(self, label: str, *, among: Role, size: int = 3) -> None:
        super().__init__(label, among=among, along='partition', along_params={'size': size})
        self.size = size

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of every citizen to 1 when most members of its group hold 1, and to 0 otherwise.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        majority = where(reduction(context.members.opinion, kind='mean', over=context.members) > 1 / 2, 1, 0)
        self.laws_ = [UpdateLaw(context.member.opinion, majority)]


class SampledDiscussionsInteraction(Interaction):
    """Discussions of the Galam system in groups sampled with replacement.

    Every citizen draws its own group of citizens uniformly with replacement, possibly itself, and adopts the majority
    opinion of the group, drawn again at every step. Every draw holds opinion 1 with the share `p` of the group, so the
    share of the next step is binomial around the mean-field recursion `R(p)`, such as `3 p^2 - 2 p^3` for groups of
    three. A tie in a group of even size goes to opinion 0, the status quo.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of citizens.

        size:
            The number of citizens each citizen draws.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import SampledDiscussionsInteraction
        >>> SampledDiscussionsInteraction('talks', target='citizens', size=5).size
        5
    """

    def __init__(self, label: str, *, target: Role, size: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.size = size

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the opinion of every citizen to 1 when most of its sampled group holds 1, and to 0 otherwise.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        share = reduction(context.target.opinion, kind='mean', over=context.target)
        votes = sum(where(draw(f'pick_{index}', 'uniform') < share, 1, 0) for index in range(self.size))
        self.laws_ = [UpdateLaw(context.target.opinion, where(votes > self.size / 2, 1, 0))]


class SocialImpactInteraction(Interaction):
    """Synchronous update of the social impact system.

    Every agent takes the opinion of the stronger impact. The impact on agent `i` is
    `I_i = sum_j t_j (1 - o_i o_j) / d_ij^a - sum_j s_j (1 + o_i o_j) / d_ij^a`, with the persuasiveness `t`, the
    supportiveness `s`, and the distance `d` on the grid, where an agent supports itself from distance 1. The impact is
    the net pressure to change, whatever the opinion, so an agent flips its opinion when `I_i + h_i > 0`, with a uniform
    random field `h_i`. Every agent decides from the opinions at the start of the step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        exponent:
            The exponent `a` of the distance by which impact decays.

        noise:
            The half-width of the uniform random field `h_i` added to the impact on every agent and step.

        persuasiveness:
            The strength `t_i` with which every agent persuades agents of the other opinion.

        supportiveness:
            The strength `s_i` with which every agent supports agents of its opinion.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import SocialImpactInteraction
        >>> SocialImpactInteraction('impact', target='people', noise=0.5).noise
        0.5
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        exponent: Annotated[float, RealSet.open(0, oo)] = 2.0,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        persuasiveness: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        supportiveness: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.exponent = exponent
        self.noise = noise
        self.persuasiveness = persuasiveness
        self.supportiveness = supportiveness

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of every opinion, from the opinions at the start of the step, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of every agent from the opinions at the start of the step."""
        agents = cast(list[InfluenceeView], system.get_agents('target'))
        strengths = np.array(
            [[system.get_parameter(name, agent) for name in ('persuasiveness', 'supportiveness')] for agent in agents],
        )
        opinions = [float(self._get_opinion(agent, agents, strengths, system)) for agent in agents]
        for agent, opinion in zip(agents, opinions, strict=True):
            agent.opinion = opinion

    def _get_impact(
        self,
        agent: InfluenceeView,
        agents: list[InfluenceeView],
        strengths: Array,
        system: SystemViewProtocol,
    ) -> float:
        """Return the net pressure to change on an agent from every agent of the group.

        The agent itself counts from distance 1, and the strengths hold the persuasiveness and the supportiveness of
        every agent in a row.
        """
        locations = np.array([item.location for item in agents], dtype=float)
        distances = np.linalg.norm(locations - np.asarray(agent.location, dtype=float), axis=-1)
        distances[[item.id == agent.id for item in agents]] = 1.0
        weights = distances ** -system.get_parameter('exponent')
        agreement = agent.opinion * np.array([item.opinion for item in agents], dtype=float)
        persuasion, support = strengths[:, 0], strengths[:, 1]
        return float((weights * persuasion * (1 - agreement)).sum() - (weights * support * (1 + agreement)).sum())

    def _get_opinion(
        self,
        agent: InfluenceeView,
        agents: list[InfluenceeView],
        strengths: Array,
        system: SystemViewProtocol,
    ) -> float:
        """Return the opposite opinion of an agent under a positive net pressure to change.

        Otherwise it is its own.
        """
        noise = system.get_parameter('noise')
        field = system.random_state.uniform(-noise, noise)
        return (
            -agent.opinion if self._get_impact(agent, agents, strengths, system) + field > 0 else float(agent.opinion)
        )


class PersuasionInteraction(NeighborhoodsInteraction):
    """Persuasion of the Sznajd system.

    An agreeing pair of neighbours convinces the neighbours of both. Every step every agent, in random order, picks a
    random neighbour, and when both share an opinion every neighbour of either adopts it. On a ring this is the original
    one-dimensional rule, where the pair convinces the two agents beside it.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of persuaders.

        phase:
            The phase of the step the persuasion runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import PersuasionInteraction
        >>> PersuasionInteraction('persuasion', target='people').target
        'people'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
    ) -> None:
        super().__init__(label, target=target, phase=phase)

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Convince the neighbours of the first member and of a random neighbour of it.

        This happens when the two agree.

        Args:
            members:
                The persuader, followed by its neighbours.

            system:
                The system view of the rule.
        """
        agent, *neighbors = cast(list[PersuaderView], members)
        if not neighbors:
            return
        partner = neighbors[int(system.random_state.integers(len(neighbors)))]
        if partner.opinion != agent.opinion:
            return
        for other in [*neighbors, *partner.get_neighbors()]:
            if isinstance(other, PersuaderView):
                other.opinion = agent.opinion


class SznajdSystem(BaseSystem):
    """The Sznajd system, where agreeing pairs of agents convince their neighbours.

    The system has the group `people` and the persuasion `persuasion`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        graph:
            The NetworkX graph, or `None` for a ring of 50 agents.

        share:
            The probability that each agent starts with opinion 1, so the share that starts with it fluctuates
            around this value.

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
        - Sznajd-Weron and Sznajd 2000
        - Castellano, Fortunato, and Loreto 2009

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.social.opinion_dynamics import SznajdSystem
        >>> SznajdSystem(graph=nx.cycle_graph(8), random_state=0).prepare().system_.elements[0].n_members
        8
    """

    _horizon = 100

    _topics = ('opinion', 'agents', 'network', 'consensus')

    @staticmethod
    def _get_shares(size: int, share: float, random_state: int | np.random.Generator | None) -> Array:
        """Return opinions that are 1 with a probability and 0 otherwise."""
        return (check_random_state(random_state).random(size) < share).astype(float)

    def __init__(
        self,
        *,
        graph: object = None,
        share: float = 0.5,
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
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        graph = self.graph
        graph = nx.cycle_graph(50) if graph is None else graph
        size = nx.number_of_nodes(graph)
        people = PersuaderElement(
            'people',
            opinion=SznajdSystem._get_shares(size, self.share, self.random_state),
            n_members=size,
        )
        return System(
            self.label,
            elements=[people],
            interactions=[PersuasionInteraction('persuasion', target='people')],
            space=NetworkSpace(graph),
        )


class GalamMajoritySystem(BaseSystem):
    """The Galam majority system.

    Random groups adopt their majority until one opinion wins. With `groups='partition'`, the agents split into
    disjoint groups at every step. With `groups='sample'`, every agent draws its own group with replacement, possibly
    itself, so the number of agents with opinion 1 is binomial around the mean-field recursion. The system has the
    group `citizens`.

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        group_size:
            The number of agents in each discussion group.

        groups:
            How the groups form, `'partition'` for disjoint random groups or `'sample'` for a group per agent drawn
            with replacement.

        share:
            The share of agents with opinion 1.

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
        - Galam 2002
        - Castellano, Fortunato, and Loreto 2009

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import GalamMajoritySystem
        >>> GalamMajoritySystem(n_agents=30, random_state=0).prepare().system_.elements[0].n_members
        30
    """

    _horizon = 20

    _topics = ('opinion', 'agents', 'majority', 'consensus')

    def __init__(
        self,
        *,
        n_agents: int = 300,
        group_size: int = 3,
        groups: str = 'partition',
        share: float = 0.4,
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
        self.group_size = group_size
        self.groups = groups
        self.share = share

    def _check(self) -> None:
        """Raise an error for groups that are neither `'partition'` nor `'sample'`.

        Raises:
            ValidationError:
                The groups are unknown.
        """
        super()._check()
        if self.groups not in GROUPS:
            error_msg = f'{type(self).__name__} has no groups {self.groups!r}. Use one of {", ".join(GROUPS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        citizens = CitizenElement(
            'citizens',
            opinion=SznajdSystem._get_shares(self.n_agents, self.share, self.random_state),
            n_members=self.n_agents,
        )
        return System(self.label, elements=[citizens], interactions=[self._get_discussions()])

    def _get_discussions(self) -> Interaction:
        """Return the discussions of the groups the system forms.

        Returns:
            discussions:
                The interaction that sets every agent to the majority of its group.
        """
        if self.groups == 'partition':
            return DiscussionsInteraction('talks', among='citizens', size=self.group_size)
        return SampledDiscussionsInteraction('talks', target='citizens', size=self.group_size)


class SocialImpactSystem(BaseSystem):
    """The social impact system on a full grid.

    The persuasiveness and the supportiveness are random. The system has the group `people`.

    `simulate()` runs to time 20 by default, in frames at the default spacing of its form.

    Args:
        shape:
            The number of columns and rows of the grid.

        share:
            The share of agents with opinion 1, the others holding -1.

        exponent:
            The exponent of the distance by which impact decays.

        noise:
            The half-width of the uniform random field.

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
        - Nowak, Szamrej, and Latané 1990
        - Castellano, Fortunato, and Loreto 2009

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import SocialImpactSystem
        >>> SocialImpactSystem(shape=(4, 5), random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 20

    _topics = ('opinion', 'agents', 'grid', 'clusters')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (15, 15),
        share: float = 0.5,
        exponent: float = 2.0,
        noise: float = 0.0,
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
        self.share = share
        self.exponent = exponent
        self.noise = noise

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        people = InfluenceeElement(
            'people',
            opinion=2 * SznajdSystem._get_shares(size, self.share, rng) - 1,
            x=np.arange(size) // self.shape[1],
            y=np.arange(size) % self.shape[1],
            n_members=size,
            space=LatticeSpace((self.shape[0], self.shape[1]), boundary='fixed', capacity=1),
        )
        return System(
            self.label,
            elements=[people],
            interactions=[
                SocialImpactInteraction(
                    'impact',
                    target='people',
                    exponent=self.exponent,
                    noise=self.noise,
                    persuasiveness=rng.random(size),
                    supportiveness=rng.random(size),
                ),
            ],
        )
