"""Find the elements and groups that run as agents."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import dataclasses
import re

from ...components.elements import BaseElement
from ...components.interactions import BaseInteraction
from ...enums import VariableKind
from .._utils import binding_of, bound_labels, declarations_of, probe_laws
from ..problems._group_element import GroupElement
from ._base import BasePass
from ._compilation import Compilation, _Node
from ._laws import _RuleLaw

MEMBER_SUFFIX = re.compile(r'\[-?\d+\]$')


class AgentsPass(BasePass):
    """A pass that finds the elements and groups that run as agents.

    An agent is a member of a group that runs rules, such as a trader that gives a coin to another trader. Groups that
    the rules only read and change are agents too, as passive agents. A single element, or a group on the sites or edges
    of a space, is never a passive agent.

    Read more in the user guide, under Extend the library.

    See Also:
        AgentsProblemPass: Adds the agents to the problem.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.components.laws.utils import transfer
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> def give(view):
        ...     traders = list(view.get_agents('target'))
        ...     for giver in traders:
        ...         if giver.wealth > 0:
        ...             transfer(giver, traders[view.random_state.integers(len(traders))], 1.0, 'wealth')
        >>> gifts = Interaction('gifts', roles={'target': 'traders'}, laws=lambda s: [UpdateLaw(s, give)])
        >>> traders = Element('traders', values={'wealth': 1.0}, n_members=10)
        >>> system = System(elements=[traders], interactions=[gifts])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [node.path for node in compilation.nodes if node.agent]
        ['traders']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('nodes',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('nodes',)

    def _apply(self, inputs: object = None) -> None:
        """Mark the agent nodes."""
        compilation = self.compilation_
        nodes = Compilation._get_required(compilation.nodes, 'nodes')
        agents = self._get_agent_paths(nodes)
        compilation.nodes = [dataclasses.replace(node, agent=node.path in agents) for node in nodes]

    @staticmethod
    def _get_agent_paths(nodes: list[_Node]) -> set[str]:
        """Return the paths of the rule-running components and the passive groups read."""
        agents = {node.path for node in nodes if AgentsPass._runs_rules(node.component) and node.active is None}
        passive = [
            node
            for node in nodes
            if node.path not in agents
            and isinstance(node.component, GroupElement)
            and node.component.on is None
            and probe_laws(node.component) == []
        ]
        if not passive:
            return agents
        interactions = [
            (node, probe_laws(node.component)) for node in nodes if isinstance(node.component, BaseInteraction)
        ]
        has_rules = bool(agents) or any(any(_RuleLaw._is_stated(law) for law in laws or ()) for _, laws in interactions)
        if not has_rules:
            return agents
        bound = {
            MEMBER_SUFFIX.sub('', f'{node.scope}{item}')
            for node, laws in interactions
            if laws is None or not all(_RuleLaw._is_stated(law) for law in laws)
            for name in declarations_of(node.component, VariableKind.ROLE)
            for item in bound_labels(binding_of(node.component, name))
        }
        return agents | {node.path for node in passive if node.path not in bound}

    @staticmethod
    def _runs_rules(component: object) -> bool:
        """Check whether a component runs rules of its own."""
        if isinstance(component, GroupElement) and component.variable:
            return True
        if not isinstance(component, BaseElement):
            return False
        return any(_RuleLaw._is_stated(law) for law in probe_laws(component) or [])
