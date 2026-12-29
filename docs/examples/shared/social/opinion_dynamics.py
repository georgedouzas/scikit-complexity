"""Components that several opinion dynamics scripts share.

They cover the random meetings of agents, the opinion shares of the persuasion systems, and the coevolving networks of
the voter systems.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, neighbors
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.solvers import SystemView
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Array, Role, check_random_state

PAIR = 2


class MeetingsInteraction(Interaction):
    """Rule of the system that lets groups of agents act together at every step.

    Every step the groups that `_get_groups` returns act in random order through `_act_on`, which a subclass overrides,
    such as the pairs of a naming game or the neighbourhoods of Axelrod's cultures.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group whose agents meet.

        phase:
            The label of the law of the meetings, which the `phases` of a solver name, or `None` for none.
    """

    _draws = True

    def __init__(self, label: str, *, target: Role, phase: str | None = None) -> None:
        super().__init__(label)
        self.target = target
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the encounters of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=context, update=self._run_meetings, label=self.phase or '')]

    def _run_meetings(self, system: SystemView) -> None:
        """Act on every group of one step in random order."""
        groups = self._get_groups(system)
        for index in system.random_state.permutation(len(groups)):
            self._act_on(groups[int(index)], system)

    def _get_groups(self, system: SystemView) -> list[list[AgentViewProtocol]]:
        """Return the groups of one step, every agent alone unless a subclass says otherwise."""
        return [[agent] for agent in system.get_agents(self.target) if agent.alive]

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Act on the members of one group, which a subclass does.

        Args:
            members:
                The agents of the group.

            system:
                The system view of the rule.

        Raises:
            ValidationError:
                The class does not override `_act_on`.
        """
        del members, system
        error_msg = f'The interaction {self.label!r} has no action. Override `_act_on` in a subclass.'
        raise ValidationError(error_msg)


class RandomPairsInteraction(MeetingsInteraction):
    """Rule of the system that draws random ordered pairs of distinct agents.

    It draws as many pairs per step as there are agents. The pairs are drawn independently, so an agent can meet several
    partners in one step, and every pair acts in random order through `_act_on`, which a subclass overrides. One unit of
    time holds one encounter per agent, as in the random sequential encounters of mean-field opinion and convention
    systems.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group whose agents meet in pairs.

        phase:
            The label of the law of the encounters, which the `phases` of a solver name, or `None` for none.
    """

    def _get_groups(self, system: SystemView) -> list[list[AgentViewProtocol]]:
        """Return one random ordered pair of distinct agents per agent."""
        agents = [agent for agent in system.get_agents(self.target) if agent.alive]
        if len(agents) < PAIR:
            return []
        draws = [system.random_state.choice(len(agents), size=PAIR, replace=False) for _ in agents]
        return [[agents[int(first)], agents[int(second)]] for first, second in draws]


class NeighborhoodsInteraction(MeetingsInteraction):
    """Rule of the system that groups every agent with the agents in the cells or nodes around it.

    Every step the groups act in random order through `_act_on`, which a subclass overrides, with the agent first and
    its neighbours after it, as in the cultural influence of Axelrod or the persuasion of social impact.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group whose agents meet their neighbours.

        phase:
            The label of the law of the encounters, which the `phases` of a solver name, or `None` for none.
    """

    def _get_groups(self, system: SystemView) -> list[list[AgentViewProtocol]]:
        """Return every agent followed by the agents in the cells or nodes around it."""
        agents = [agent for agent in system.get_agents(self.target) if agent.alive]
        located: dict[object, list[AgentViewProtocol]] = {}
        for agent in agents:
            located.setdefault(agent.location_key, []).append(agent)
        return [
            [agent, *(other for cell in agent.get_neighbor_cells() for other in located.get(cell, []))]
            for agent in agents
        ]


def get_shares(size: int, share: float, random_state: int | np.random.Generator | None) -> Array:
    """Return opinions that are 1 with a probability and 0 otherwise."""
    return (check_random_state(random_state).random(size) < share).astype(float)


OPINION_VISUAL = ('sites', {'states': ['opinion'], 'low': 0.0, 'high': 1.0})
SMALLEST_DEGREE = 1e-9
REWIRING = 0.3
ACTIVITY = 0.5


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

    It keeps the edge and moves its other end to a like-minded node, a jump that rewires the edges of the voters. The
    end `keep` acts on an edge with probability `activity / degree` per step, and when it holds the opinion `opinion`
    and the other end does not, it rewires the edge with probability `rewiring`, drawing a new end among the voters of
    the opinion `opinion`.

    Args:
        label:
            The label of the interaction.

        group:
            The label of the group the laws read at the positions of a cell.

        keep:
            The end of an edge that acts and keeps the edge, `'source'` or `'target'`.

        opinion:
            The opinion of the end that acts, 0 or 1.

        activity:
            The probability that an end acts on its edges in a step.

        rewiring:
            The probability that an acting end with a discordant neighbour rewires the edge.

        space:
            The cells the laws run over, or `None` for `CellSpace(kind='edges')`.
    """

    def __init__(
        self,
        label: str,
        *,
        group: str,
        keep: str = 'source',
        opinion: float = 1.0,
        activity: float = ACTIVITY,
        rewiring: float = REWIRING,
        space: CellSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.group = group
        self.keep = keep
        self.opinion = opinion
        self.activity = activity
        self.rewiring = rewiring

    def _get_cells(self) -> CellSpace | None:
        """Return the cells the laws run over."""
        return self.space if self.space is not None else CellSpace(kind='edges')

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the jump that rewires an edge, with the probability of its acting end, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        kept = (
            context.get_value(self.group, at='source')
            if self.keep == 'source'
            else context.get_value(self.group, at='target')
        )
        rewire = {
            'probability': self._get_chance(context),
            'change': {
                edge(context.get_value(self.group, at='source'), context.get_value(self.group, at='target')): -1,
                edge(kept, context.get_value(self.group, at='j')): 1,
            },
            'weight': self._get_weight(context.get_value(self.group, at='j')),
        }
        self.laws_: list[DynamicLaw] = [DynamicLaw(jumps={'rewire': rewire})]

    def _get_weight(self, node: SimpleNamespace) -> object:
        """Return the weight of a candidate node as a new end.

        It is 1 when it holds the opinion of the acting end.
        """
        return node.opinion if self.opinion == 1 else 1 - node.opinion

    def _get_chance(self, namespace: SimpleNamespace) -> object:
        """Return the probability that the acting end rewires the edge.

        The edge is rewired when the ends hold different opinions.
        """
        ends = (namespace.get_value(self.group, at='source'), namespace.get_value(self.group, at='target'))
        actor, other = ends[:: 1 if self.keep == 'source' else -1]
        chance = namespace.get_value('activity') * namespace.get_value('rewiring') / (actor.degree + SMALLEST_DEGREE)
        if self.opinion == 1:
            return chance * actor.opinion * (1 - other.opinion)
        return chance * (1 - actor.opinion) * other.opinion


def count_neighbors(namespace: SimpleNamespace) -> object:
    """Return the number of neighbours of a voter."""
    return neighbors(1)


def get_coevolving(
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
    ties = Element('ties', space=space.get_cells('edges'))
    interactions = [
        Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('voters.degree'), update=count_neighbors(s))],
        ),
        choice,
        *(
            SeparationInteraction(
                f'separation_{keep}_{int(opinion)}',
                group='voters',
                keep=keep,
                opinion=opinion,
                activity=activity,
                rewiring=rewiring,
            )
            for keep in ('source', 'target')
            for opinion in (1.0, 0.0)
        ),
    ]
    return System(label, components=[agents, ties, *interactions], space=space)
