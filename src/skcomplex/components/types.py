"""Define the types of the core, such as targets of laws and agent protocols."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement
from shapely import Polygon

from ..types import Declaration
from .spaces import Neighborhood

__all__: list[str] = [
    'AgentViewProtocol',
    'Feasibility',
    'NamespaceFunction',
    'PairPotential',
    'Pairing',
    'RequirementsResult',
    'SystemViewProtocol',
    'Target',
]

type Target = Expression | FreeModuleElement
type Process = str | tuple[str, ...] | Expression | FreeModuleElement | None
type Feasibility = Callable[[AgentViewProtocol, AgentViewProtocol], bool]
type Pairing = Callable[[Sequence[object], Sequence[object], np.random.Generator, int], list[tuple[object, object]]]
type NamespaceFunction = Callable[[SimpleNamespace], Target]
type PairPotential = Callable[[SimpleNamespace, Expression], Expression]
type Combination = Callable[[SimpleNamespace, Target], Target]


@dataclass(frozen=True)
class RequirementsResult:
    """A result of `get_requirements`, what an interaction needs of its roles.

    It names the role of every name of an interaction, with the states each reads, and the law classes the interaction
    may return, so a system can bind it before any law exists. The times and spaces its laws run in are in the tags of
    the laws, read with `get_tags`. A chemical reaction binds its reactants, a voter model its voters, and a flock its
    birds.

    Read more in the user guide, under Laws.

    Args:
        roles:
            The role of every name of an interaction, whose `states` hold the names of the states it reads.

        laws:
            The law classes an interaction may return, or empty when only running the interaction shows them.

    See Also:
        BaseInteraction: Returns the result of its roles and laws from `get_requirements`.

    Examples:
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> growth = Interaction('growth', roles={'target': 'rabbits'}, laws=lambda s: [DynamicLaw(target=s.target.n,
        ...     rate=1.0)])
        >>> list(growth.get_requirements().roles), growth.get_requirements().laws
        (['target'], ())
    """

    roles: Mapping[str, Declaration] = field(default_factory=dict)
    laws: tuple[type, ...] = ()


@runtime_checkable
class AgentViewProtocol(Protocol):
    """A protocol of an agent as the agent rules of an interaction see it.

    An agent rule is a Python function `rule(agent, system)` that runs for each member of a group at each step, and the
    agent it receives gives its id, its group, its place, its neighbours, and its values, and lets the rule move it,
    remove it, or create new agents, such as `agent.move_to(cell)`. Values are plain attributes, such as `agent.x`, and
    a primed value is read with `agent.get_value("x'")`. It describes a trader in a market, an animal in a flock, and a
    voter in a network.

    Read more in the user guide, under Agents.

    See Also:
        SystemViewProtocol: The system as agent rules see it.
        UpdateTerm: Runs an agent rule.

    Examples:
        >>> from skcomplex.components.types import AgentViewProtocol
        >>> hasattr(AgentViewProtocol, 'move_to'), hasattr(AgentViewProtocol, 'get_neighbors')
        (True, True)
    """

    @property
    def id(self) -> int:
        """Unique id of the agent."""

    @property
    def member(self) -> int | None:
        """Place of the agent among the starting members of its group, or `None`.

        It is `None` for an agent created during the run.
        """

    @property
    def group(self) -> str:
        """Path of the group of the agent."""

    @property
    def group_label(self) -> str:
        """Label of the agent's group, the last part of its path."""

    @property
    def location(self) -> object:
        """Grid coordinates, network node, or position of the agent."""

    @property
    def location_key(self) -> Hashable:
        """Location of the agent as a key.

        It equals the coordinates `neighbor_cells` gives for its cell or node.
        """

    @property
    def alive(self) -> bool:
        """Whether the agent has not been removed."""

    def get_neighbor_cells(self) -> list[object]:
        """Return the coordinates of the cells or nodes around the agent's cell or node.

        They are hashable as location keys.
        """

    def get_agents_here(self, group: str | None = None) -> Sequence[AgentViewProtocol]:
        """Return the other agents of the agent's cell or node.

        They are of every group or of the group of a path.
        """

    def get_displacement_to(self, other: AgentViewProtocol | object) -> npt.NDArray[np.float64]:
        """Return the vector from the agent to another agent or a location.

        On a torus it is the shortest one.
        """

    def get_distance_to(self, other: AgentViewProtocol | object) -> float:
        """Return the distance to another agent or a location.

        On a network it is the number of hops.
        """

    def get_neighbors(
        self,
        radius: float | None = None,
        layer: str | None = None,
        group: str | None = None,
        over: Neighborhood | None = None,
    ) -> Sequence[AgentViewProtocol]:
        """Return the other agents in the neighbouring cells or nodes, or nearby in space.

        They are of every group or of the group of a path.
        """

    def get_regions_here(self, layer: str) -> list[int]:
        """Return the indices of the regions of a continuous space layer with the agent."""

    def move_to(self, location: object) -> None:
        """Move the agent to a cell, a node, or a position.

        It can also move to a uniform point inside a polygon.
        """

    def remove(self) -> None:
        """Remove the agent from the system."""

    def create(self, group: str | None = None, location: object = None, **values: object) -> AgentViewProtocol:
        """Create an agent of a group.

        By default it is the agent's own group at the agent's location.
        """

    def get_referenced(self, state: str) -> AgentViewProtocol | None:
        """Return the member of another group that a reference state of the agent names.

        The result is `None` when there is none.
        """

    def get_lags(self, state: str, window: int | None = None) -> npt.NDArray[np.float64]:
        """Return the past values of a state of the agent at the ends of the last steps.

        The last one comes last.
        """

    def get_value(self, name: str) -> object:
        """Return a value of the agent by the name users read, such as `x'`."""

    def set_value(self, name: str, value: object) -> None:
        """Set a state of the agent by the name users read, such as `x'`."""


@runtime_checkable
class SystemViewProtocol(Protocol):
    """A protocol of a system as the agent rules of an interaction see it.

    An agent rule is a Python function `rule(agent, system)`, and the system it receives gives the agents of every
    group, the random numbers of the run, a storage that lasts the whole run, the constants, the time, and the fields
    of a space, such as `system.get_agents('sheep')` or `system.random_state.random()`. It describes the market of the
    traders, the pasture of a flock, and the network of the voters.

    Read more in the user guide, under Agents.

    See Also:
        AgentViewProtocol: An agent as agent rules see it.
        UpdateTerm: Runs an agent rule.

    Examples:
        >>> from skcomplex.components.types import SystemViewProtocol
        >>> hasattr(SystemViewProtocol, 'get_agents'), hasattr(SystemViewProtocol, 'random_state')
        (True, True)
    """

    @property
    def random_state(self) -> np.random.Generator:
        """Random number generator of the system."""

    def draw(self, name: str, distribution: str, **arguments: npt.ArrayLike) -> float:
        """Return a value drawn by name from a distribution, which runs record and replay.

        The distribution and its keywords are those of `draw` of the laws, the name of a distribution of `scipy.stats`
        with its parameters, such as `'norm'` with `loc` and `scale`, or `'categorical'` with `weights`.
        """

    @property
    def storage(self) -> MutableMapping[str, object]:
        """Mutable mapping private to the owner of the rule.

        It persists across the steps of one run.
        """

    def get_agents(self, name: str) -> Sequence[AgentViewProtocol]:
        """Return the agents of a group bound to a role of the owner or of a group by path."""

    @property
    def dimensions(self) -> tuple[float, ...] | None:
        """Extent of the agent space per axis.

        It counts cells of a lattice or lengths of a continuous space, and is `None` otherwise.
        """

    @property
    def torus(self) -> bool:
        """Whether the agent space wraps around at its edges."""

    def get_groups(self, name: str) -> list[str]:
        """Return the paths of the groups a role of the owner binds, or of a group by path."""

    def get_regions(self, layer: str) -> int:
        """Return the number of regions of a layer of the continuous space."""

    def get_region(self, layer: str, index: int) -> Polygon:
        """Return the polygon of a region of a layer of the continuous space."""

    def get_value(self, path: str, *, member: int | None = None, agent: AgentViewProtocol | None = None) -> object:
        """Return a value by path as a number, as a law reads it.

        The path is `<group>.<value>` of a member of a group, `<label>.<constant>`, a constant of the owner by its name,
        or `time`.
        """

    def get_constant(self, name: str, agent: AgentViewProtocol | None = None) -> float:
        """Return the current value of a constant of the owner or of another interaction.

        Given an agent, a constant per member gives the value of that agent, and one component of a vector per member
        is read as `name[j]`.
        """

    @property
    def constants(self) -> dict[str, float]:
        """Current values of every constant by dotted name."""

    def set_constant(self, name: str, value: float, agent: AgentViewProtocol | None = None) -> None:
        """Set a constant of any group or interaction during the run.

        The change is recorded in the trajectory. Given an agent, it sets the value of that agent of a constant per
        member, and one component of a vector per member is set as `name[j]`.
        """

    @property
    def inputs(self) -> Mapping[str, object]:
        """Values of the states of other partitions at the last synchronisation point.

        They are keyed by dotted name.
        """

    @property
    def round(self) -> int:
        """Index of the current round of a repeated phase, `0` outside repeated phases."""

    def count(self, name: str) -> int:
        """Return the number of agents of a group, a role of the owner or a path."""

    def get_random_empty_cell(self) -> object:
        """Return the coordinates of a random empty cell of the grid or network."""

    def get_observable(self, name: str) -> object:
        """Return the current value of an observable of the system.

        An example is an aggregate of a group.
        """

    def get_field(self, name: str, cell: object) -> float:
        """Return the value of a field state at a cell or node.

        The state is given by path or as `<role>.<state>`.
        """

    def deposit(self, name: str, cell: object, amount: float) -> None:
        """Add an amount to a field state at a cell or node.

        The state is given by path or as `<role>.<state>`.
        """

    def create(self, group: str, location: object = None, **values: object) -> AgentViewProtocol:
        """Create an agent of a group, a role of the owner or a path.

        It is created at a location, or by default at a random place.
        """

    @property
    def time(self) -> float:
        """Time of the system.

        It includes the fraction of the step that the visits of a phase reached.
        """

    def get_history(self, name: str, window: int | None = None) -> npt.NDArray[np.float64]:
        """Return the past values of a reporter or of an observable.

        The values of an observable are those at the end of every earlier step.
        """

    def get_composition(self, name: str, state: str) -> dict[Hashable, int]:
        """Return the number of agents by value of a state.

        The agents are those of a group, a role of the owner or a path.
        """

    def get_occupancy(self, name: str) -> dict[Hashable, int]:
        """Return the number of agents by the key of their location.

        The agents are those of a group, a role of the owner or a path.
        """

    def report(self, name: str, value: float) -> None:
        """Publish a value of the owner as the reporter `<owner>.<name>`."""
