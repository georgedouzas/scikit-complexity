"""Define the result of the agents of one group at one frame."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass, field

from ...types import AnyArray, IntArray


@dataclass(frozen=True)
class AgentSnapshotResult:
    """A result of the agents of one group alive at one frame.

    It holds the ids of the agents, such as `[1, 2, 3, 4, 5]` for five traders, their values by name, their places, and
    the members their roles name. `TrajectoryResult.get_agents` returns one, for the traders of a market, the birds of a
    flock, and the residents of a city.

    Read more in the user guide, under Agents.

    Args:
        ids:
            The unique id of every agent.

        values:
            A mapping from state name to one value per agent.

        locations:
            One row per agent: grid coordinates, a network node, or a continuous position, or `None` without a space.

        roles:
            A mapping from the name of a state with a role to its role, `'position'`, `'direction'`, or `'velocity'`.

        members:
            The place of every agent among the members its group starts with, the entry it reads of a parameter per
            member, -1 for an agent created during the run, or `None` when unknown.

    See Also:
        TrajectoryResult: Returns it from `get_agents`.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> rest = Interaction('rest', roles={'target': 'traders'}, laws=lambda s: [DynamicLaw(target=s,
        ...     update=lambda system: None)])
        >>> system = System(elements=[Element('traders', values={'wealth': 1.0}, n_members=5)], interactions=[rest])
        >>> trajectory = system.prepare().simulate(horizon=1)
        >>> trajectory.get_agents('traders', 1).ids.tolist()
        [1, 2, 3, 4, 5]
    """

    ids: IntArray
    values: Mapping[str, AnyArray]
    locations: AnyArray | None = None
    roles: Mapping[str, str] = field(default_factory=dict)
    members: IntArray | None = None
