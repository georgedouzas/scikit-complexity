"""Define the base problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression
from sage.modules.free_module_element import FreeModuleElement

from ..._tags import Tags
from ...components.elements import Element
from ...components.interactions import BaseInteraction
from ...components.laws.terms import BaseTerm
from ...components.spaces import BaseSpace
from ...enums import FormKind
from ...types import Array, Observable, Visual
from ._compiled_element import CompiledElement, _Variable
from ._composite_system import CompositeSystem
from ._group_element import GroupElement
from ._layout import Layout
from ._renewal_kernel import RenewalKernel
from ._topology_kernel import TopologyKernel
from ._transfer_network import TransferNetwork


@dataclass(frozen=True)
class _CompiledAgents:
    """A record of an agent element or agent group of an agent-based problem.

    The states of its agents live in the Mesa model that runs them.

    Args:
        path:
            The slash-separated path of the agents in the system tree.

        element:
            The agent element or the agent group.

        n_members:
            The initial number of agents.

        states:
            The names of the states every agent holds.

        values:
            A mapping from state name to its initial per-agent array or shared value.

        parameters:
            A mapping from parameter name to dotted name in the parameter vector.

        rules:
            The rules every agent runs each step, in declaration order.

        objects:
            The names of the states that hold hashable objects.

        roles:
            A mapping from the name of a state with a role in a snapshot to its role.
    """

    path: str
    element: Element | GroupElement
    n_members: int
    states: tuple[str, ...]
    values: Mapping[str, object]
    parameters: Mapping[str, str]
    rules: tuple[BaseTerm, ...]
    visual: Visual
    objects: tuple[str, ...] = ()
    roles: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _CompiledInteraction:
    """A record of an interaction of a compiled problem, with the paths its roles bind.

    Args:
        path:
            The slash-separated path of the interaction in the system tree.

        interaction:
            The interaction.

        roles:
            A mapping from role name to the path of the element, group, or observable bound to it, or to the paths
            of the elements of an element set.
    """

    path: str
    interaction: BaseInteraction
    roles: Mapping[str, str | tuple[str, ...]]


@dataclass(frozen=True)
class BaseProblem:
    """An abstract problem that a system compiles to.

    It holds what every solver, observer, and visual reads of a problem, such as the names of the states and their
    starting values, with empty defaults for what a form does not have, and its readers answer the questions of the run.
    A form that brings its own solver adds the fields that solver reads. It is the base of the problems of a growing
    population, a quantum circuit, and a market of agents.

    Read more in the user guide, under Extend the library.

    Args:
        form:
            The mathematical form.

        states:
            The layout of the state vector.

        parameters:
            The layout of the parameter vector.

        initial_state:
            The initial state vector.

        initial_parameters:
            The initial parameter vector.

        time:
            The time symbol.

        symbols:
            A mapping from dotted name to the symbol of a scalar or the column of symbols of a vector. The symbols
            of a group stand for one member.

        elements:
            The compiled elements and groups.

        interactions:
            The compiled interactions in tree order.

        system:
            The system the problem was compiled from, or `None`.

        agents:
            The agent elements and groups of an agent-based problem.

        agent_space:
            The space the agents of an agent-based problem live in, or `None`.

        companions:
            A mapping from the name of every companion state to its kind, `'derivative'` or `'lag'`, the name of the
            state it belongs to, and the order of the derivative or the number of steps back.

        renewals:
            The renewal laws, whose members renew on their own clocks.

        transfer_network:
            The quantities, flows, objectives, and feedback terms of the system, or `None` without them.

        topology:
            The topology requests of the laws and the networks they change, or `None` for a problem without them.

        observables:
            The observables of the system tree, each with the path of the system that declares it, empty for the
            root, which the compiler collects.

        random_state:
            The seed or the generator of the random numbers of the run the problem is solved in, or `None` for fresh
            entropy. A seed starts a stream spawned from `np.random.SeedSequence(random_state)`, so the dynamics never
            repeat the numbers that `check_random_state(random_state)` gives a system for what it draws when it is
            built. A generator is used as it is. The simulation sets it from the `random_state` of the system.

        until:
            The end time of the run the problem is solved in, infinite for a run that goes on until it is stopped,
            which solvers that plan or draw a whole run read. The simulation sets it for every run.

        tags:
            The tags of the system with what its compile learned, such as the kinds of its laws and its randomness, or
            `None` before a simulation compiles it. Analyses read them to check a trajectory.

    See Also:
        Problem: The problem of the general compiler.
        OperatorProblem: The problem of operator systems.

    Examples:
        >>> from skcomplex.engine.problems import BaseProblem
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> problem = system.prepare().simulate(horizon=0).problem
        >>> isinstance(problem, BaseProblem), problem.states.names
        (True, ['population.x'])
    """

    form: FormKind | str
    states: Layout
    parameters: Layout
    initial_state: Array
    initial_parameters: Array
    time: Expression
    _: KW_ONLY
    symbols: Mapping[str, Expression | FreeModuleElement] = field(default_factory=dict, repr=False)
    elements: tuple[CompiledElement, ...] = ()
    interactions: tuple[_CompiledInteraction, ...] = ()
    system: CompositeSystem | None = field(default=None, repr=False)
    agents: tuple[_CompiledAgents, ...] = ()
    agent_space: BaseSpace | None = None
    companions: Mapping[str, tuple[str, str, int]] = field(default_factory=dict)
    renewals: tuple[RenewalKernel, ...] = field(default=(), repr=False)
    transfer_network: TransferNetwork | None = field(default=None, repr=False)
    topology: TopologyKernel | None = field(default=None, repr=False)
    observables: tuple[tuple[str, Observable], ...] = field(default=(), repr=False)
    random_state: int | np.random.Generator | None = field(default=None, repr=False)
    until: float = math.inf
    tags: Tags | None = field(default=None, repr=False)

    @property
    def partition_problems(self) -> tuple[BaseProblem, ...]:
        """Problems of the partitions of a co-simulation problem.

        A problem of one form has none.
        """
        return ()

    @property
    def stochastic(self) -> bool:
        """Whether the problem draws random values.

        A problem that draws them has a solver that takes the random number generator.
        """
        return False

    @property
    def adaptive_parameters(self) -> dict[str, _Variable]:
        """Declarations of the adaptive parameters, by dotted state name.

        Adaptive parameters are states that a schedule may set.
        """
        return {}

    def get_namespace(self, scope: str = '', group: str | None = None) -> SimpleNamespace:
        """Return the namespace of the symbols that observables read.

        The symbols are those of the states and parameters of its single elements and interactions. The namespace nests
        them by their dotted names, so `s.plant.x` is the state `plant.x`, and `s.forest.foxes.n` the state
        `forest/foxes.n`. It also holds the time `s.t`. For the observable of a group it also holds the parameters per
        member of the interactions whose role binds the group, so `s.growth.r` of one member is its own rate.

        Args:
            scope:
                The path of the nested system whose symbols the namespace holds, empty for the root.

            group:
                The path of the group whose members read the namespace, or `None` for the system.

        Returns:
            namespace:
                The namespace.
        """
        prefix = f'{scope}/' if scope else ''
        entries = {entry.name: entry for layout in (self.states, self.parameters) for entry in layout.entries}
        names = [name for name in self.symbols if name in entries and entries[name].members is None]
        names.extend(self.get_member_parameters(group) if group is not None else ())
        items: dict[str, object] = {
            name[len(prefix) :]: self.symbols[name] for name in names if name.startswith(prefix)
        }
        return self._get_tree(items, t=self.time)

    def get_member_parameters(self, group: str) -> tuple[str, ...]:
        """Return the dotted names of the parameters per member read by a group.

        They are the parameters shaped by one role, such as `growth.r` of `PerMember('target')`, of the interactions
        whose role binds the group.
        """
        names = []
        for record in self.interactions:
            for name, fields in record.interaction.get_declarations().items():
                shape = fields.get('shape')
                if fields['kind'] == 'parameter' and shape and len(shape) == 1:
                    dotted = f'{record.path}.{name}'
                    if record.roles.get(str(shape[0])) == group and dotted in self.symbols:
                        names.append(dotted)
        return tuple(names)

    @staticmethod
    def _get_tree(items: Mapping[str, object], **root: object) -> SimpleNamespace:
        """Return nested namespaces from paths such as `forest/foxes.n` mapped to values."""
        systems: dict[str, dict[str, object]] = {}
        elements: dict[str, dict[str, object]] = {}
        for path, value in items.items():
            head, slash, rest = path.partition('/')
            if slash:
                systems.setdefault(head, {})[rest] = value
                continue
            element, _, variable = path.partition('.')
            elements.setdefault(element, {})[variable] = value
        namespaces = {name: SimpleNamespace(**values) for name, values in elements.items()}
        namespaces.update({name: BaseProblem._get_tree(values) for name, values in systems.items()})
        return SimpleNamespace(**namespaces, **root)

    def get_lattice_shape(self, name: str) -> tuple[int, ...] | None:
        """Return the lattice shape of a state that lives on the sites of a lattice.

        Other states return `None`.

        Args:
            name:
                The dotted name of the state.

        Returns:
            shape:
                The number of sites along every dimension, or `None`. No state is on a lattice by default.
        """
        del name
        return None
