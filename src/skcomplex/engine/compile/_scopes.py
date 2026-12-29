"""Tie the symbols of the laws of every component to the places of their values."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import RR, SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.interactions import BaseInteraction
from ...components.laws.utils import neighbors
from ...components.laws.utils._reductions import MAX_NEIGHBOR_HYPEREDGE_SIZE
from ...components.spaces import (
    BaseSpace,
    CellComplexSpace,
    ContinuousSpace,
    LatticeSpace,
    NetworkSpace,
    PhaseSpace,
)
from ...enums import VariableKind
from ...errors import LabelError, RoleError, ValidationError
from ...types import Indices
from .._enums import ReadKind
from .._utils import _WienerProcess, binding_of, bound_labels, declarations_of, domain_of, symbol, vector
from ..problems import Entry, Problem
from ..problems._declared_element import DeclaredElement
from ..problems._field_element import FieldElement
from ..problems._group_element import GroupElement
from ..problems._kernel_scope import KernelScope, _SetSymbol
from ..problems._neighbor_search import NeighborSearch
from ..problems._reference import Reference, _NeighborRead
from ._base import BasePass
from ._compilation import ACTIVE, ENDS, MEMBERS, Compilation, _Block, _Declarations, _Node
from ._hyperedges import MEMBER_LAWS, HyperedgeTables, Tables
from ._layout import LayoutPass
from ._observables import ObservableEvaluator
from ._observer import Observer

END_SUFFIXES = ('__source', '__target')
MEMBER_REFERENCE = re.compile(r'^(?P<path>.+)\[(?P<index>-?\d+)\]$')
EDGE_NAMES = ('source', 'target', 'edge')
HYPEREDGE_NAMES = ('member', 'others', 'members', 'hyperedge', 'edge', 't')
MAX_HYPEREDGE_ROLES = 2
SECOND_PARTS = ('edges', 'hyperedges')


class ScopesPass(BasePass):
    """A pass that ties the symbols of the laws of every component to their values.

    For every component it records where each symbol of its laws, such as `x_prey`, finds its value among the states and
    constants, and the groups the laws run over. An interaction that binds several sets of elements gets one record per
    set.

    Read more in the user guide, under Extend the library.

    See Also:
        LayoutPass: Places the states and constants.
        CollectPass: Gathers the laws of every component.

    Examples:
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems import Element, Interaction, System
        >>> from skcomplex.components.laws import DynamicLaw
        >>> prey, predators = Element('prey', states={'x': 40.0}), Element('predators', states={'x': 9.0})
        >>> growth = Interaction('growth', laws=lambda s: [DynamicLaw(target=(x := s.get_value('prey.x')), rate=x)])
        >>> predation = Interaction('predation', constants={'a': 0.1, 'b': 0.02}, laws=lambda s: [
        ...     DynamicLaw(target=(x := s.get_value('prey.x')),
        ...                rate=-s.get_value('a') * x * s.get_value('predators.x')),
        ...     DynamicLaw(target=(y := s.get_value('predators.x')), rate=s.get_value('b') * x * y)])
        >>> system = System(components=[prey, predators, growth, predation])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [scope.owner for scope, _ in compilation.scopes]
        ['prey', 'predators', 'growth', 'predation']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('layout', 'nodes')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('scopes',)

    def _apply(self, inputs: object = None) -> None:
        """Build the kernel scopes of the declared components."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        blocks = list(declarations.blocks.values())
        elements = {block.node.path: block for block in blocks if not block.node.interaction}
        elements.update(declarations.processes)
        nodes = Compilation._get_required(compilation.nodes, 'nodes')
        live = ObservableEvaluator._get_lowerable_observables(compilation.system, nodes)
        observer = Observer(declarations, live).prepare()
        compilation.scopes = []
        for block in blocks:
            scopes, declarations = self._get_scopes_of(block, elements, declarations, observer)
            compilation.scopes += [(scope, block) for scope in scopes]
        compilation.layout = declarations

    @staticmethod
    def _copy_with_interactions(scope: KernelScope, block: _Block, blocks: Sequence[_Block]) -> KernelScope:
        """Return a scope of an interaction that reads the other interactions too."""
        names = vars(scope.namespace)
        added: dict[str, SimpleNamespace] = {}
        references = dict(scope.references)
        for other in blocks:
            node = other.node
            label = node.component.label if isinstance(node.component, BaseInteraction) else None
            if label is None or other is block or node.scope != block.node.scope or label in names:
                continue
            members = ScopesPass._get_members_of_group(other, scope.group)
            single = [variable for variable, entry in other.entries.items() if entry.members is None]
            added[label] = SimpleNamespace(**{variable: other.symbols[variable] for variable in single + members})
            for variable in single + members:
                for item in Problem.get_real_components_of(other.symbols[variable]):
                    reference = other.references[item]
                    read = replace(reference, source=ReadKind.MEMBER) if variable in members else reference
                    references.setdefault(item, read)
        if not added:
            return scope
        return replace(scope, namespace=SimpleNamespace(**names, **added), references=references)

    @staticmethod
    def _get_members_of_group(block: _Block, group: str | None) -> list[str]:
        """Return the constants per member of an interaction whose role binds a group."""
        if group is None:
            return []
        variables = declarations_of(block.node.component, VariableKind.CONSTANT)
        return [variable for variable in variables if ScopesPass._get_group_of(block, variable) == group]

    @staticmethod
    def _get_group_of(block: _Block, variable: str) -> str | None:
        """Return the group a constant per member has its values for, or `None`."""
        component = block.node.component
        declaration = declarations_of(component, VariableKind.CONSTANT).get(variable)
        shape = (declaration.shape if declaration is not None else None) or ()
        entry = block.entries.get(variable)
        if entry is None or entry.members is None or len(shape) != 1:
            return None
        if shape[0] not in declarations_of(component, VariableKind.ROLE):
            return None
        return f'{block.node.scope}{binding_of(component, shape[0])}'

    @staticmethod
    def _copy_with_constants(block: _Block, elements: dict[str, _Block]) -> dict[str, _Block]:
        """Return the element blocks with the constants per member on their groups."""
        component = block.node.component
        if not isinstance(component, BaseInteraction):
            return elements
        paths = {
            f'{block.node.scope}{label}'
            for role in declarations_of(component, VariableKind.ROLE)
            if isinstance(label := binding_of(component, role), str)
        }
        copied = dict(elements)
        for path in sorted(paths & set(elements)):
            group = elements[path]
            names = ScopesPass._get_members_of_group(block, path) if group.node.members is not None else []
            if not names:
                continue
            clashes = sorted(set(names) & set(group.symbols))
            if clashes:
                error_msg = (
                    f'Interaction {block.node.path} has the constants per member {", ".join(clashes)}, but the group '
                    f'{path} holds values of these names. Rename the constants or the values.'
                )
                raise LabelError(error_msg)
            items = [item for name in names for item in Problem.get_real_components_of(block.symbols[name])]
            copied[path] = replace(
                group,
                symbols={**group.symbols, **{name: block.symbols[name] for name in names}},
                entries={**group.entries, **{name: block.entries[name] for name in names}},
                references={**group.references, **{item: block.references[item] for item in items}},
            )
        return copied

    @staticmethod
    def _get_namespace(
        block: _Block,
        source: ReadKind,
        alias: str = '',
    ) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of the symbols of a block and their references."""
        mapping = {item: symbol(f'{item}{alias}', domain_of(item)) for item in block.references}
        references = {
            mapping[item]: Reference(reference.entry, reference.is_state, reference.column, source)
            for item, reference in block.references.items()
        }
        return ScopesPass._get_renamed_namespace(block, mapping), references

    @staticmethod
    def _read_per_member(references: dict[Expression, Reference]) -> dict[Expression, Reference]:
        """Return the references of the constants of an interaction, read per member."""
        return {
            item: replace(reference, source=ReadKind.MEMBER) if reference.entry.members is not None else reference
            for item, reference in references.items()
        }

    @staticmethod
    def _get_member_namespace(block: _Block, index: int) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of one member of a group and its symbol references."""
        mapping = {item: symbol(f'{item}__m{index}', domain_of(item)) for item in block.references}
        references = {
            mapping[item]: Reference(
                reference.entry,
                reference.is_state,
                index * reference.entry.columns + reference.column,
                ReadKind.SINGLE,
            )
            for item, reference in block.references.items()
        }
        return ScopesPass._get_renamed_namespace(block, mapping), references

    @staticmethod
    def _get_renamed_namespace(block: _Block, mapping: dict[Expression, Expression]) -> SimpleNamespace:
        """Return the namespace of the variables of a block in renamed symbols."""
        symbols: dict[str, object] = {}
        for name, value in block.symbols.items():
            if not isinstance(value, FreeModuleElement):
                symbols[name] = ScopesPass._get_renamed(value, mapping)
            elif name in block.per:
                symbols[name] = tuple(ScopesPass._get_renamed(item, mapping) for item in value)
            elif name in block.entries and (tensor := block.entries[name].tensor) is not None:
                symbols[name] = tensor.get_matrix_of(ScopesPass._get_renamed(item, mapping) for item in value)
            else:
                symbols[name] = vector(ScopesPass._get_renamed(item, mapping) for item in value)
        return SimpleNamespace(**symbols)

    @staticmethod
    def _get_renamed(value: Expression, mapping: dict[Expression, Expression]) -> Expression:
        """Return the renamed symbol of a variable, or a renamed complex value."""
        return mapping.get(value, value) if value.operator() is None else value.subs(mapping)

    @staticmethod
    def _get_group_space(block: _Block) -> BaseSpace | None:
        """Return the space of a group, its own or the enclosing one."""
        return block.node.space

    @staticmethod
    def _get_space_period(node: _Node) -> float | None:
        """Return the side of the periodic box of a pair interaction, or `None`."""
        space = node.space
        if not isinstance(space, ContinuousSpace) or not space.periodic_:
            return None
        if len(set(space.extent_)) > 1:
            error_msg = (
                f'Pair interaction {node.path} lives in the periodic box {space.extent_}, whose sides differ. Pair '
                'searches measure minimum image distances in boxes with equal sides.'
            )
            raise ValidationError(error_msg)
        return space.extent_[0]

    @staticmethod
    def _set_symbols(members: list[_Block], index: int) -> dict[Expression, _SetSymbol]:
        """Return the symbols of one element of a set, the same for every element."""
        label = ', '.join(member.node.path for member in members)
        symbols = {}
        for variable, value in members[index].symbols.items():
            for column, item in enumerate(Problem.get_real_components_of(value)):
                references = tuple(
                    member.references[Problem.get_real_components_of(member.symbols[variable])[column]]
                    for member in members
                )
                symbols[item] = _SetSymbol(
                    Problem.get_real_components_of(members[0].symbols[variable])[column],
                    references,
                    label,
                )
        return symbols

    @staticmethod
    def _get_reached_path(scope: str, name: str, elements: Mapping[str, _Block]) -> str:
        """Return the path of a label in the innermost system that holds it.

        A nested system reads its own components first, so its `rabbits` hides one of the same label further out.
        """
        parts = scope.rstrip('/').split('/') if scope else []
        for depth in range(len(parts), -1, -1):
            prefix = ''.join(f'{part}/' for part in parts[:depth])
            if f'{prefix}{name}' in elements:
                return f'{prefix}{name}'
        return f'{scope}{name}'

    @staticmethod
    def _resolve_path(node: _Node, role: str, label: object, elements: dict[str, _Block]) -> _Block:
        """Return the block a role of an interaction binds to by label."""
        name = label.label if isinstance(label, _WienerProcess) else label
        path = ScopesPass._get_reached_path(node.scope, name, elements) if isinstance(name, str) else None
        if path not in elements:
            where = node.scope.rstrip('/') or 'the root system'
            error_msg = (
                f'Interaction {node.path} binds the role {role!r} to {label!r}, which is not an element or group path '
                f'relative to {where}.'
            )
            raise RoleError(error_msg)
        return elements[path]

    @staticmethod
    def _resolve_role(node: _Node, role: str, elements: dict[str, _Block]) -> _Block:
        """Return the block of the element or group bound to a role of an interaction."""
        return ScopesPass._resolve_path(node, role, binding_of(node.component, role), elements)

    @staticmethod
    def _get_end_names(node: _Node, ends: Sequence[str]) -> tuple[str, ...]:
        """Return the names the laws of an interaction give edge ends or pair members."""
        component = node.as_interaction
        return tuple(component._get_role(end) for end in ends)

    @staticmethod
    def _resolve_set(
        node: _Node,
        role: str,
        labels: Sequence[str],
        elements: dict[str, _Block],
    ) -> list[_Block]:
        """Return the blocks of the single elements a role binds to as an element set."""
        blocks = [ScopesPass._resolve_path(node, role, label, elements) for label in labels]
        grouped = [block.node.path for block in blocks if block.node.members is not None]
        if grouped or not blocks:
            error_msg = (
                f'Interaction {node.path} binds the role {role!r} to a set that holds the groups {", ".join(grouped)}. '
                'An element set lists single elements of one type, and a role binds to a group by its path.'
            )
            raise RoleError(error_msg)
        types = list(dict.fromkeys(ScopesPass._get_type_name(block.node.component) for block in blocks))
        if len(types) > 1:
            error_msg = (
                f'Interaction {node.path} binds the role {role!r} to elements of the types {" and ".join(types)}. An '
                'element set holds elements of one type.'
            )
            raise RoleError(error_msg)
        return blocks

    @staticmethod
    def _get_type_name(component: object) -> str:
        """Return the name of the class of an element, or of its plain element."""
        origin = component.origin if isinstance(component, DeclaredElement) else None
        return (origin or type(component)).__name__

    @staticmethod
    def _resolve_member(
        node: _Node,
        role: str,
        reference: str,
        elements: dict[str, _Block],
    ) -> tuple[_Block, int] | None:
        """Return the group block and member index of a member reference."""
        match = MEMBER_REFERENCE.match(reference)
        if match is None or f'{node.scope}{reference}' in elements:
            return None
        block = ScopesPass._resolve_path(node, role, match['path'], elements)
        index, size = int(match['index']), block.node.members
        if size is None or not 0 <= index < size:
            component = node.component
            read = isinstance(component, BaseInteraction) and component._get_participant_label(role) is not None
            reads = f'The laws of {node.path} read {reference!r}'
            binds = f'Interaction {node.path} binds {reference!r} to its role {role!r}'
            error_msg = (
                f'{reads if read else binds}, but {block.node.path} holds {size or "no"} members. Give a member index '
                'from 0 to the group size minus 1.'
            )
            raise RoleError(error_msg)
        return block, index

    @staticmethod
    def _resolve_entry(
        node: _Node,
        role: str,
        entry: object,
        elements: dict[str, _Block],
    ) -> tuple[_Block, int | None]:
        """Return the block of one entry of a variadic role."""
        member = ScopesPass._resolve_member(node, role, entry, elements) if isinstance(entry, str) else None
        if member is not None:
            return member
        return ScopesPass._resolve_path(node, role, entry, elements), None

    @staticmethod
    def _resolve_entries(
        node: _Node,
        role: str,
        entries: object,
        elements: dict[str, _Block],
    ) -> list[tuple[_Block, int | None]]:
        """Return the blocks and member indices of the entries of a variadic role."""
        if entries is None:
            return []
        labels = bound_labels(entries)
        if isinstance(entries, Mapping):
            entries = [entry for entry in entries if not isinstance(entry, str)]
        if not isinstance(entries, list | tuple) or len(labels) != len(entries):
            error_msg = (
                f'Interaction {node.path} binds its variadic role {role!r} to {entries!r}. Bind a list of element '
                'paths and group member references, or of pairs of one of them and a state name.'
            )
            raise RoleError(error_msg)
        return [ScopesPass._resolve_entry(node, role, label, elements) for label in labels]

    @staticmethod
    def _get_entry_namespace(
        block: _Block,
        index: int | None,
    ) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of an entry of a variadic role."""
        if index is None and block.node.members is not None:
            return SimpleNamespace(), {}
        if index is None:
            return ScopesPass._get_namespace(block, ReadKind.SINGLE)
        return ScopesPass._get_member_namespace(block, index)

    @staticmethod
    def _get_source_namespace(
        block: _Block,
        index: int | None,
        bound: Mapping[str, _Block],
    ) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of a source of an interaction."""
        if index is None and block.node.members is not None and isinstance(block.node.space, CellComplexSpace):
            return ScopesPass._get_namespace(block, ReadKind.MEMBER)
        place = block.node.component
        targets = [item.node.component for item in bound.values() if isinstance(item.node.component, FieldElement)]
        if index is not None or not isinstance(place, FieldElement) or not targets:
            return ScopesPass._get_entry_namespace(block, index)
        space, target = place.space, targets[0].space
        if isinstance(space, PhaseSpace) and not isinstance(target, PhaseSpace):
            return ScopesPass._get_namespace(block, ReadKind.MEMBER, alias='__across')
        if isinstance(target, PhaseSpace) and not isinstance(space, PhaseSpace):
            return ScopesPass._broadcast_namespace(block, target)
        return ScopesPass._get_entry_namespace(block, index)

    @staticmethod
    def _broadcast_namespace(
        block: _Block,
        target: PhaseSpace,
    ) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of a field over a position lattice on a phase space."""
        target.prepare()
        if block.rows != target.position_size_:
            error_msg = (
                f'{block.node.path} has {block.rows} sites, but it is read by a field on a phase space of '
                f'{target.position_size_} positions. Give the field the position lattice of the phase space.'
            )
            raise ValidationError(error_msg)
        table = np.repeat(np.arange(block.rows), target.size_ // target.position_size_)
        read = _NeighborRead(table, None, None, None, 0)
        namespace, references = ScopesPass._get_namespace(block, ReadKind.NEIGHBOR, alias='__broadcast')
        return namespace, {item: replace(reference, neighbor=read) for item, reference in references.items()}

    @staticmethod
    def _get_entry_path(block: _Block, index: int | None) -> str:
        """Return the path of an entry of a variadic role."""
        return block.node.path if index is None else f'{block.node.path}[{index}]'

    @staticmethod
    def _copy_with_other(
        block: _Block,
        namespace: SimpleNamespace,
        references: dict[Expression, Reference],
    ) -> SimpleNamespace:
        """Return the namespace of a group's member with `other`."""
        if block.node.members is None or 'other' in vars(namespace):
            return ScopesPass._copy_with_hyperedges(block, namespace, references)
        other, other_references = ScopesPass._get_namespace(block, ReadKind.OTHER, alias='__other')
        references.update(other_references)
        return ScopesPass._copy_with_hyperedges(block, SimpleNamespace(**vars(namespace), other=other), references)

    @staticmethod
    def _get_placeholders(node: _Node, elements: dict[str, _Block]) -> dict[str, SimpleNamespace]:
        """Return the namespaces `s.j` and `s.created` of the members jumps draw or create."""
        component = node.component
        if not isinstance(component, BaseInteraction):
            return {}
        placeholders: dict[str, SimpleNamespace] = {}
        for name, role in component._get_placeholder_roles().items():
            block = ScopesPass._resolve_role(node, role, elements)
            namespace, _ = ScopesPass._get_namespace(block, ReadKind.OTHER, alias=f'__{name}')
            placeholders[name] = component._get_placeholder(name, namespace, symbol(f'degree__{name}', RR))
        return placeholders

    @staticmethod
    def _copy_with_live_degree(block: _Block, namespace: SimpleNamespace) -> SimpleNamespace:
        """Return the namespace of a member of a network with its live `degree`."""
        if not isinstance(block.node.space, NetworkSpace) or 'degree' in vars(namespace):
            return namespace
        return SimpleNamespace(**vars(namespace), degree=neighbors(SR(1)))

    @staticmethod
    def _copy_with_source(
        block: _Block,
        namespace: SimpleNamespace,
        references: dict[Expression, Reference],
    ) -> SimpleNamespace:
        """Return a namespace with `source`."""
        if 'source' in vars(namespace):
            return namespace
        source, source_references = ScopesPass._get_namespace(block, ReadKind.SOURCE, alias='__source')
        references.update(source_references)
        return SimpleNamespace(**vars(namespace), source=source)

    @staticmethod
    def _copy_with_hyperedges(
        block: _Block,
        namespace: SimpleNamespace,
        references: dict[Expression, Reference],
    ) -> SimpleNamespace:
        """Return the namespace of a hyperedge member with the slots of one hyperedge."""
        space = ScopesPass._get_group_space(block)
        if block.node.members is None or {'others', 'members'} & set(vars(namespace)):
            return namespace
        if isinstance(space, ContinuousSpace):
            size = MAX_NEIGHBOR_HYPEREDGE_SIZE
        elif isinstance(space, NetworkSpace) and space.hyperedges_:
            size = max(len(item) for item in space.hyperedges_)
        else:
            return namespace
        others = []
        for position in range(size - 1):
            other, other_references = ScopesPass._get_namespace(block, ReadKind.OTHER, alias=f'__others{position}')
            references.update(other_references)
            others.append(other)
        members, member_references = ScopesPass._get_namespace(block, ReadKind.OTHER, alias='__members')
        references.update(member_references)
        return SimpleNamespace(**vars(namespace), others=tuple(others), members=members)

    @staticmethod
    def _get_changing_search(
        node: _Node,
        nodes: _Block,
        edges: _Block | None,
        changing: _Block,
    ) -> NeighborSearch:
        """Return the edge rows of a layer whose edges change."""
        if edges is not None and edges is not changing:
            error_msg = (
                f'Interaction {node.path} binds the edge group {edges.node.path}, but the layer changes through the '
                f'variable edge group {changing.node.path}. Bind the variable edge group.'
            )
            raise RoleError(error_msg)
        if nodes.node.active is None:
            error_msg = (
                f'Interaction {node.path} runs on a layer whose edges change, but its nodes {nodes.node.path} are not '
                'a variable group. Give the group on the nodes `variable=True`.'
            )
            raise RoleError(error_msg)
        empty = np.zeros(0, dtype=np.intp)
        return NeighborSearch(
            'edges',
            sources=empty,
            targets=empty,
            source=changing.entries[ENDS[0]],
            target=changing.entries[ENDS[1]],
            size=changing.entries[ENDS[0]].rows,
        ).prepare()

    @staticmethod
    def _get_edge_layer(node: _Node, nodes: _Block, edges: _Block | None) -> str | None:
        """Return the layer an interaction over neighbours runs on."""
        declared = node.component._get_layer() if isinstance(node.component, BaseInteraction) else None
        if edges is None:
            return declared
        space, edge_space = ScopesPass._get_group_space(nodes), ScopesPass._get_group_space(edges)
        if edge_space is not space:
            error_msg = (
                f'Interaction {node.path} binds the edge group {edges.node.path}, which lives on another space than '
                f'the nodes {nodes.node.path}. Give the edge group the network of the nodes.'
            )
            raise RoleError(error_msg)
        layer = edges.node.get_layer()
        if declared is not None and declared != layer:
            error_msg = (
                f'Interaction {node.path} runs on the layer {declared!r}, but its edge group {edges.node.path} lives '
                f'on the layer {layer!r}. Give both one layer.'
            )
            raise RoleError(error_msg)
        return layer

    @staticmethod
    def _get_edge_roles(
        node: _Node,
        elements: dict[str, _Block],
    ) -> tuple[_Block, _Block | None, _Block | None]:
        """Return the node group, edge group, and second node group of an interaction."""
        blocks = [
            ScopesPass._resolve_role(node, role, elements)
            for role in declarations_of(node.component, VariableKind.ROLE)
            if binding_of(node.component, role) is not None
        ]
        edges = [block for block in blocks if block.node.get_placement() == 'edges']
        nodes = [block for block in blocks if block not in edges]
        along = ScopesPass._get_along(node, nodes, ('edges',), elements) if not edges else None
        edges += [along] if along is not None else []
        if (
            not 1 <= len(nodes) <= 1 + int(not edges)
            or len(edges) > 1
            or any(block.node.members is None for block in nodes)
        ):
            error_msg = (
                f'Interaction {node.path} over neighbours binds {len(nodes)} groups of nodes and {len(edges)} groups '
                'on edges. Bind one role to a group with one member per node or site, and at most one role to a group '
                'on the edges of the same network or to a second group of nodes.'
            )
            raise RoleError(error_msg)
        return nodes[0], next(iter(edges), None), next(iter(nodes[1:]), None)

    @staticmethod
    def _get_along(
        node: _Node,
        nodes: Sequence[_Block],
        parts: Sequence[str],
        elements: dict[str, _Block],
    ) -> _Block | None:
        """Return the group with values on the links an interaction runs along, or `None`."""
        component = node.component
        if not isinstance(component, BaseInteraction) or len(nodes) != 1:
            return None
        layer = component._get_layer()
        for part in parts:
            found = [
                block
                for block in elements.values()
                if isinstance(block.node.component, GroupElement)
                and block.node.component.on == part
                and block.node.space is nodes[0].node.space
                and block.node.component.layer == layer
                and block.node.component._get_member_declarations()
            ]
            if len(found) > 1:
                error_msg = (
                    f'Interaction {node.path} runs along the {part} that the elements '
                    f'{", ".join(block.node.path for block in found)} sit on. Keep one element on them.'
                )
                raise RoleError(error_msg)
            if found:
                return found[0]
        return None

    @staticmethod
    def _get_edge_search(
        node: _Node,
        nodes: _Block,
        edges: _Block | None,
        elements: dict[str, _Block],
    ) -> NeighborSearch:
        """Return the edges an interaction over neighbours runs on."""
        space = ScopesPass._get_group_space(nodes)
        layer = ScopesPass._get_edge_layer(node, nodes, edges)
        changing = next(
            (
                block
                for block in elements.values()
                if block.node.active is not None
                and block.node.get_placement() == 'edges'
                and block.node.space is space
                and block.node.get_layer() == layer
            ),
            None,
        )
        if changing is not None:
            return ScopesPass._get_changing_search(node, nodes, edges, changing)
        if isinstance(space, NetworkSpace):
            if layer not in space.edges_:
                known = ', '.join(repr(label) for label in space.edges_)
                error_msg = (
                    f'Interaction {node.path} runs on the layer {layer!r}, but the layers of its network are {known}.'
                )
                raise RoleError(error_msg)
            sources, targets = space.edges_[layer]
            size = space.size_
        elif isinstance(space, BaseSpace) and space._has_sites() and edges is None and layer is None:
            size = int(space.size_ or 0)
            pairs = np.array(space.prepare()._get_neighbor_pairs(), dtype=np.intp).reshape(-1, 2)
            sources, targets = pairs[:, 0].copy(), pairs[:, 1].copy()
        else:
            error_msg = (
                f'Interaction {node.path} over neighbours binds {nodes.node.path}, which lives on {space!r}. Bind a '
                'group on the nodes of a network, or on the sites of a lattice without edge groups or layers.'
            )
            raise RoleError(error_msg)
        if nodes.rows != size:
            error_msg = (
                f'Interaction {node.path} over neighbours binds {nodes.node.path} of {nodes.rows} members to a space '
                f'of {size} nodes. Bind a group with one member per node or site.'
            )
            raise RoleError(error_msg)
        if edges is not None and edges.rows != sources.size:
            error_msg = (
                f'Interaction {node.path} binds the edge group {edges.node.path} of {edges.rows} members to a layer of '
                f'{sources.size} edges. Give the edge group one member per edge of its layer.'
            )
            raise RoleError(error_msg)
        return NeighborSearch('edges', sources=sources, targets=targets, size=int(sources.size)).prepare()

    @staticmethod
    def _copy_with_degree(
        namespace: SimpleNamespace,
        references: dict[Expression, Reference],
        name: str,
        reference: Reference,
    ) -> SimpleNamespace:
        """Return the namespace of an end of an edge with `degree`."""
        if 'degree' in vars(namespace):
            return namespace
        item = symbol(name, RR)
        references[item] = reference
        return SimpleNamespace(**vars(namespace), degree=item)

    @staticmethod
    def _declare_degrees(
        node: _Node,
        nodes: _Block,
        search: NeighborSearch,
        declarations: _Declarations,
    ) -> tuple[_Declarations, dict[str, Reference]]:
        """Return the declarations with a hidden degree constant and its references."""
        if search.source is not None:
            return declarations, {}
        assert search.sources is not None
        assert search.targets is not None
        size = nodes.rows
        edges = np.bincount(search.sources, minlength=size) + np.bincount(search.targets, minlength=size)
        degrees = edges.astype(float)
        entry = Entry(f'{node.path}._degree', declarations.ends[False], (nodes.rows,), RR, nodes.rows)
        declarations = LayoutPass._copy_with_entry(declarations, entry, degrees, is_state=False)
        references = {
            end: Reference(entry, False, 0, source)
            for end, source in zip(EDGE_NAMES[:2], (ReadKind.FIRST, ReadKind.SECOND), strict=True)
        }
        return declarations, references

    @staticmethod
    def _get_end_scope(edge: KernelScope, nodes: _Block) -> KernelScope:
        """Return the scope of the laws of a neighbour interaction that read one edge end."""
        references = {
            item: reference
            for item, reference in edge.references.items()
            if reference.source in {ReadKind.SINGLE, ReadKind.OTHER}
        }
        for item, reference in edge.references.items():
            if reference.source not in {ReadKind.FIRST, ReadKind.SECOND}:
                continue
            member, other = ScopesPass._get_end_symbols(item)
            references[member] = replace(reference, source=ReadKind.MEMBER)
            references[other] = replace(reference, source=ReadKind.OTHER)
        return KernelScope(
            edge.owner,
            edge.namespace,
            references,
            nodes.rows,
            roles=edge.roles,
            group=nodes.node.path,
            groups={nodes.node.path: nodes.rows},
            edges=edge,
            place=edge.place,
        )

    @staticmethod
    def _get_end_symbols(item: Expression) -> tuple[Expression, Expression]:
        """Return the member and other member symbols an edge end symbol stands for."""
        name = str(item).removesuffix(END_SUFFIXES[0]).removesuffix(END_SUFFIXES[1])
        return symbol(name, domain_of(item)), symbol(f'{name}__other', domain_of(item))

    @staticmethod
    def _get_ends_scope(
        block: _Block,
        nodes: _Block,
        constants: SimpleNamespace,
        references: dict[Expression, Reference],
        time: Expression,
        *,
        others: _Block | None = None,
        place: FieldElement | None = None,
    ) -> KernelScope:
        """Return the scope of the laws of the members of a neighbour interaction."""
        namespaces = {}
        ends = (nodes if others is None else others, nodes)
        names = ScopesPass._get_end_names(block.node, EDGE_NAMES[:2])
        for end, group, source, suffix in zip(
            names,
            ends,
            (ReadKind.FIRST, ReadKind.SECOND),
            END_SUFFIXES,
            strict=True,
        ):
            namespaces[end], end_references = ScopesPass._get_namespace(group, source, alias=suffix)
            references.update(end_references)
            if place is not None and isinstance(place.space, LatticeSpace) and 'degree' not in vars(namespaces[end]):
                degree = SR(2 * place.space.prepare().n_dim_)
                namespaces[end] = SimpleNamespace(**vars(namespaces[end]), degree=degree)
            namespaces[end] = ScopesPass._copy_with_hyperedges(group, namespaces[end], references)
        namespace = SimpleNamespace(t=time, **vars(constants), **namespaces)
        paths: dict[str, str | tuple[str, ...]] = {names[0]: ends[0].node.path, names[1]: nodes.node.path}
        edge = KernelScope(block.node.path, namespace, references, 0, roles=paths, place=place)
        return ScopesPass._get_end_scope(edge, nodes)

    @staticmethod
    def _get_edge_scopes(
        block: _Block,
        elements: dict[str, _Block],
        declarations: _Declarations,
    ) -> tuple[list[KernelScope], _Declarations]:
        """Return the scopes of an interaction over neighbours."""
        node = block.node
        nodes, edges, others = ScopesPass._get_edge_roles(node, elements)
        constants, references = ScopesPass._get_namespace(block, ReadKind.SINGLE)
        names = ScopesPass._get_end_names(node, EDGE_NAMES)
        clashes = sorted(set(vars(constants)) & {*names, 't'})
        if clashes:
            error_msg = (
                f'Interaction {node.path} over neighbours declares the constants {", ".join(clashes)}, whose names '
                'its laws read as the ends and the member of an edge. Rename them.'
            )
            raise LabelError(error_msg)
        component = nodes.node.component
        place = component if isinstance(component, FieldElement) and edges is None and others is None else None
        spread = (
            place is not None
            and (
                isinstance(place.space, LatticeSpace)
                or (isinstance(place.space, CellComplexSpace) and place.space._is_mesh())
            )
            and not (isinstance(node.component, BaseInteraction) and node.component._get_layer() is not None)
        )
        group_space = ScopesPass._get_group_space(nodes)
        sites = group_space is not None and group_space._has_sites()
        if others is not None or spread or (edges is None and not sites):
            scope = ScopesPass._get_ends_scope(
                block,
                nodes,
                constants,
                references,
                declarations.time,
                others=others,
                place=place,
            )
            return [scope], declarations
        search = ScopesPass._get_edge_search(node, nodes, edges, elements)
        declarations, degrees = ScopesPass._declare_degrees(node, nodes, search, declarations)
        namespaces: dict[str, SimpleNamespace] = {}
        base = re.sub(r'[^0-9A-Za-z]', '_', node.path)
        ends = zip(EDGE_NAMES[:2], names[:2], (ReadKind.FIRST, ReadKind.SECOND), END_SUFFIXES, strict=True)
        for end, name, source, suffix in ends:
            namespace, end_references = ScopesPass._get_namespace(nodes, source, alias=suffix)
            references.update(end_references)
            if end in degrees:
                namespace = ScopesPass._copy_with_degree(namespace, references, f'degree_{base}{suffix}', degrees[end])
            namespaces[name] = ScopesPass._copy_with_hyperedges(nodes, namespace, references)
        paths: dict[str, str | tuple[str, ...]] = {names[0]: nodes.node.path, names[1]: nodes.node.path}
        groups: dict[str, int] = {}
        if edges is not None:
            edge, edge_references = ScopesPass._get_namespace(edges, ReadKind.MEMBER)
            references.update(edge_references)
            namespaces[names[2]] = edge
            paths[names[2]] = edges.node.path
            groups[edges.node.path] = edges.rows
        elif search.source is not None:
            changing = next(block for block in elements.values() if block.entries.get(ENDS[0]) == search.source)
            activity = symbol(f'active_{re.sub(r"[^0-9A-Za-z]", "_", node.path)}_edges', RR)
            references[activity] = Reference(changing.entries[ACTIVE], False, 0, ReadKind.MEMBER)
            paths[names[2]] = changing.node.path
        namespaces.update(ScopesPass._get_placeholders(node, elements))
        namespace = SimpleNamespace(t=declarations.time, **vars(constants), **namespaces)
        group = edges.node.path if edges is not None else None
        scope = KernelScope(
            node.path,
            namespace,
            references,
            search.size,
            search,
            roles=paths,
            group=group,
            groups=groups,
            place=place if search.source is None else None,
        )
        return [scope, ScopesPass._get_end_scope(scope, nodes)], declarations

    @staticmethod
    def _get_hyperedge_roles(node: _Node, elements: dict[str, _Block]) -> tuple[_Block, _Block | None]:
        """Return the node group of a hyperedge interaction and the second role's group.

        The node group comes first whatever the order of the roles, and the group on the cells second.
        """
        blocks = [
            ScopesPass._resolve_role(node, role, elements)
            for role in declarations_of(node.component, VariableKind.ROLE)
            if binding_of(node.component, role) is not None
        ]
        along = ScopesPass._get_along(node, blocks, SECOND_PARTS[::-1], elements) if len(blocks) == 1 else None
        blocks += [along] if along is not None else []
        blocks.sort(key=lambda block: block.node.get_placement() in SECOND_PARTS)
        parts = [block.node.get_placement() for block in blocks]
        valid = (
            len(blocks) <= MAX_HYPEREDGE_ROLES
            and parts[0] not in SECOND_PARTS
            and blocks[0].node.members is not None
            and all(part in SECOND_PARTS for part in parts[1:])
        )
        if not valid:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {", ".join(block.node.path for block in blocks)}. Bind its '
                'first role to a group with one member per node, and at most a second role to a group on the '
                'hyperedges or on the edges of the same network.'
            )
            raise RoleError(error_msg)
        return blocks[0], next(iter(blocks[1:]), None)

    @staticmethod
    def _get_gathered(
        block: _Block,
        alias: str,
        table: Indices | None,
        entry: Entry | None = None,
        order: Indices | None = None,
    ) -> tuple[SimpleNamespace, dict[Expression, Reference]]:
        """Return the namespace of one slot of a hyperedge."""
        namespace, references = ScopesPass._get_namespace(block, ReadKind.NEIGHBOR, alias=alias)
        if table is None:
            return namespace, {}
        read = _NeighborRead(table, None, None, None, 0, entry, order)
        return namespace, {item: replace(reference, neighbor=read) for item, reference in references.items()}

    @staticmethod
    def _get_hyperedge_scope(
        block: _Block,
        roles: tuple[_Block, _Block | None],
        tables: tuple[str, Tables],
        time: Expression,
        *,
        growing: _Block | None = None,
        order: Indices | None = None,
    ) -> KernelScope:
        """Return the scope of the laws of one kind and one size of hyperedge."""
        nodes, second = roles
        mode, (focal, others, hyperedges, edges) = tables
        entry = None if growing is None else growing.entries[MEMBERS]
        constants, references = ScopesPass._get_namespace(block, ReadKind.SINGLE)
        namespaces: dict[str, object] = {}
        namespaces['member'], gathered = ScopesPass._get_gathered(nodes, '__member', focal, entry, order)
        references.update(gathered)
        read = [
            ScopesPass._get_gathered(nodes, f'__other{position}', table, entry, order)
            for position, table in enumerate(others)
        ]
        namespaces['others'] = tuple(namespace for namespace, _ in read)
        for _, gathered in read:
            references.update(gathered)
        namespaces['members'], _ = ScopesPass._get_gathered(nodes, '__members', None)
        paths: dict[str, str | tuple[str, ...]] = {'member': nodes.node.path}
        if second is not None:
            part = 'edge' if second.node.get_placement() == 'edges' else 'hyperedge'
            table = edges if part == 'edge' else hyperedges
            namespaces[part], gathered = ScopesPass._get_gathered(second, f'__{part}', table)
            references.update(gathered)
            paths[part] = second.node.path
        if growing is not None:
            activity = symbol(f'active_{re.sub(r"[^0-9A-Za-z]", "_", block.node.path)}_{mode}_hyperedges', RR)
            read_activity = _NeighborRead(hyperedges, None, None, None, 0)
            references[activity] = Reference(growing.entries[ACTIVE], False, 0, ReadKind.NEIGHBOR, read_activity)
        return KernelScope(
            block.node.path,
            SimpleNamespace(t=time, **vars(constants), **namespaces),
            references,
            int(focal.size),
            roles=paths,
            hyperedge=mode,
        )

    @staticmethod
    def _get_hyperedge_scopes(block: _Block, elements: dict[str, _Block], time: Expression) -> list[KernelScope]:
        """Return the scopes of a hyperedge interaction."""
        node = block.node
        roles = ScopesPass._get_hyperedge_roles(node, elements)
        ScopesPass._check_slot_names(block)
        growing = next(
            (
                item
                for item in elements.values()
                if item.node.active is not None
                and item.node.get_placement() == 'hyperedges'
                and item.node.space is roles[0].node.space
            ),
            None,
        )
        if growing is None:
            return [
                ScopesPass._get_hyperedge_scope(block, roles, tables, time)
                for tables in HyperedgeTables._get_tables_of(node, *roles)
            ]
        return [
            ScopesPass._get_hyperedge_scope(block, roles, tables, time, growing=growing)
            for tables in HyperedgeTables._get_growing_tables_of(node, *roles, growing)
        ]

    @staticmethod
    def _check_slot_names(block: _Block) -> None:
        """Raise an error for an interaction constant named like a hyperedge slot."""
        constants, _ = ScopesPass._get_namespace(block, ReadKind.SINGLE)
        clashes = sorted(set(vars(constants)) & set(HYPEREDGE_NAMES))
        if clashes:
            error_msg = (
                f'Interaction {block.node.path} declares the constants {", ".join(clashes)}, whose names its laws '
                'read as the members of a hyperedge or a group. Rename them.'
            )
            raise LabelError(error_msg)

    @staticmethod
    def _get_grouping_scopes(block: _Block, elements: dict[str, _Block], time: Expression) -> list[KernelScope]:
        """Return the scopes of an interaction along groups, one per size of its groups."""
        node = block.node
        component = node.as_interaction
        groups = component._get_grouping()
        assert groups is not None
        kind, size, reduce = groups
        role = next(
            role for role in declarations_of(component, VariableKind.ROLE) if binding_of(component, role) is not None
        )
        nodes = ScopesPass._resolve_role(node, role, elements)
        ScopesPass._check_slot_names(block)
        members_of = HyperedgeTables._get_groups_of(node, nodes, kind, size)
        order = None if kind == 'neighborhood' else np.arange(nodes.rows, dtype=np.intp)
        counts = np.bincount(np.concatenate([members.ravel() for members in members_of]), minlength=nodes.rows)
        scopes = []
        for members in members_of:
            ids = np.arange(members.shape[0], dtype=np.intp)
            focal, others, hyperedges, _ = HyperedgeTables._get_tables(members, ids, MEMBER_LAWS)
            tables = (MEMBER_LAWS, (focal, others, hyperedges, None))
            scope = ScopesPass._get_hyperedge_scope(block, (nodes, None), tables, time, order=order)
            scopes.append(replace(scope, reduce=reduce, counts=counts[focal]))
        return scopes

    @staticmethod
    def _get_member_scope(block: _Block, time: Expression) -> KernelScope:
        """Return the kernel scope of the intrinsic laws of an element or group."""
        namespace, references = ScopesPass._get_namespace(block, ReadKind.MEMBER)
        namespace = ScopesPass._copy_with_other(block, namespace, references)
        group = block.node.path if block.node.members is not None else None
        return KernelScope(
            block.node.path,
            SimpleNamespace(t=time, **vars(namespace)),
            references,
            block.rows,
            group=group,
        )

    @staticmethod
    def _get_pair_scope(block: _Block, elements: dict[str, _Block], time: Expression) -> KernelScope:
        """Return the kernel scope of a pair interaction."""
        node = block.node
        interaction = node.as_interaction
        names = ScopesPass._get_end_names(node, ('first', 'second'))
        first, second = (ScopesPass._resolve_role(node, name, elements) for name in names)
        position = str(interaction._get_argument('position') or 'x')
        for bound in (first, second):
            entry = bound.entries.get(position)
            if entry is None or not entry.member_shape:
                error_msg = f'Pair interaction {node.path} needs the vector state {position!r} in {bound.node.path}.'
                raise ValidationError(error_msg)
        constants, references = ScopesPass._get_namespace(block, ReadKind.SINGLE)
        first_namespace, first_references = ScopesPass._get_namespace(first, ReadKind.FIRST)
        second_namespace, second_references = ScopesPass._get_namespace(second, ReadKind.SECOND, alias='_pair')
        references.update(first_references)
        references.update(second_references)
        given = interaction._get_argument('period')
        period = float(given) if isinstance(given, int | float) else None
        period = period if period is not None else ScopesPass._get_space_period(node)
        within = interaction._get_within()
        cutoff = block.entries['cutoff'] if within is None else within._get_number('radius')
        pairs = NeighborSearch(
            'pairs',
            first=first.entries[position],
            second=second.entries[position],
            cutoff=cutoff,
            period=period,
        ).prepare()
        namespace = SimpleNamespace(
            t=time,
            **vars(constants),
            **{names[0]: first_namespace, names[1]: second_namespace},
        )
        paths: dict[str, str | tuple[str, ...]] = {names[0]: first.node.path, names[1]: second.node.path}
        return KernelScope(node.path, namespace, references, 0, pairs, roles=paths)

    @staticmethod
    def _get_interaction_scopes(
        block: _Block,
        elements: dict[str, _Block],
        time: Expression,
        observer: Observer,
    ) -> list[KernelScope]:
        """Return the kernel scopes of an interaction."""
        node = block.node
        declared = declarations_of(node.component, VariableKind.ROLE)
        labels = {
            role: binding_of(node.component, role)
            for role, declaration in declared.items()
            if declaration.variadic or binding_of(node.component, role) is not None
        }
        variadic = {
            role: ScopesPass._resolve_entries(node, role, labels[role], elements)
            for role, declaration in declared.items()
            if declaration.variadic
        }
        sets = {
            role: ScopesPass._resolve_set(node, role, label, elements)
            for role, label in labels.items()
            if role not in variadic and isinstance(label, list | tuple)
        }
        observed = {
            role: found
            for role, label in labels.items()
            if role not in sets
            and role not in variadic
            and (found := observer.apply((node, label)).observed_) is not None
        }
        single_members = {
            role: member
            for role, label in labels.items()
            if role not in sets and role not in observed and role not in variadic and isinstance(label, str)
            if (member := ScopesPass._resolve_member(node, role, label, elements)) is not None
        }
        bound = {
            role: ScopesPass._resolve_role(node, role, elements)
            for role in labels
            if role not in sets and role not in observed and role not in variadic and role not in single_members
        }
        sizes = {len(members) for members in sets.values()}
        if len(sizes) > 1:
            error_msg = (
                f'Interaction {node.path} binds roles to element sets of different sizes. Give the sets one size.'
            )
            raise RoleError(error_msg)
        groups = {item.node.path: item.rows for item in bound.values() if item.node.members is not None}
        group = next(iter(groups)) if len(groups) == 1 else None
        paths: dict[str, str | tuple[str, ...]] = {role: item.node.path for role, item in bound.items()}
        paths.update({role: tuple(member.node.path for member in members) for role, members in sets.items()})
        paths.update({role: f'{node.scope}{labels[role]}' for role in observed})
        paths.update(
            {
                role: tuple(ScopesPass._get_entry_path(*entry) for entry in entries)
                for role, entries in variadic.items()
            },
        )
        paths.update({role: ScopesPass._get_entry_path(*member) for role, member in single_members.items()})
        scopes = []
        for index in range(next(iter(sizes), 1)):
            constants, references = ScopesPass._get_namespace(block, ReadKind.SINGLE)
            references = ScopesPass._read_per_member(references)
            namespaces: dict[str, SimpleNamespace | tuple[SimpleNamespace, ...]] = {}
            set_symbols: dict[Expression, _SetSymbol] = {}
            for role, members in sets.items():
                namespaces[role], role_references = ScopesPass._get_namespace(members[index], ReadKind.SINGLE)
                references.update(role_references)
                set_symbols.update(ScopesPass._set_symbols(members, index))
            for role, (namespace, observed_references) in observed.items():
                namespaces[role] = namespace
                references.update(observed_references)
            for role, entries in variadic.items():
                read = [ScopesPass._get_source_namespace(*entry, bound) for entry in entries]
                namespaces[role] = tuple(namespace for namespace, _ in read)
                for _, entry_references in read:
                    references.update(entry_references)
            for role, (member_block, position) in single_members.items():
                namespaces[role], role_references = ScopesPass._get_member_namespace(member_block, position)
                references.update(role_references)
            for role, item in bound.items():
                role_namespace, role_references = ScopesPass._get_namespace(
                    item,
                    ReadKind.MEMBER if item.node.members is not None else ReadKind.SINGLE,
                )
                role_namespace = ScopesPass._copy_with_other(item, role_namespace, role_references)
                if item.node.path == group:
                    role_namespace = ScopesPass._copy_with_live_degree(item, role_namespace)
                namespaces[role] = role_namespace
                references.update(role_references)
            namespaces.update(ScopesPass._get_placeholders(node, elements))
            scopes.append(
                KernelScope(
                    node.path,
                    SimpleNamespace(t=time, **vars(constants), **namespaces),
                    references,
                    groups[group] if group is not None else 1,
                    roles=paths,
                    group=group,
                    groups=groups,
                    sets=set_symbols,
                    set_index=index,
                ),
            )
        return scopes

    @staticmethod
    def _binds_separate(block: _Block, bound: list[str], elements: dict[str, _Block]) -> bool:
        """Check whether a neighbour interaction binds a role to separate elements."""
        node = block.node
        for role in bound:
            label = binding_of(node.component, role)
            if isinstance(label, list | tuple):
                return True
            if isinstance(label, str) and ScopesPass._resolve_member(node, role, label, elements) is not None:
                continue
            if ScopesPass._resolve_role(node, role, elements).node.members is None:
                return True
        return False

    @staticmethod
    def _separate_scopes(
        block: _Block,
        bound: list[str],
        elements: dict[str, _Block],
        time: Expression,
        observer: Observer,
    ) -> list[KernelScope]:
        """Return the scopes of a neighbour interaction that binds separate elements."""
        node = block.node
        source_name, target_name = ScopesPass._get_end_names(node, EDGE_NAMES[:2])
        first, second = bound[0], next(iter(bound[1:]), None)
        sources = getattr(node.component, second or first)
        separate = second is None or ScopesPass._binds_separate(block, [second], elements)
        scopes = []
        for scope in ScopesPass._get_interaction_scopes(block, elements, time, observer):
            namespace = dict(vars(scope.namespace))
            namespace[target_name] = namespace.pop(first)
            if second is not None:
                namespace[source_name] = namespace.pop(second)
            references = dict(scope.references)
            if separate:
                others = [sources] if isinstance(sources, str) else list(sources)
                if second is None:
                    others = [label for index, label in enumerate(others) if index != scope.set_index]
                namespace[source_name] = tuple(
                    ScopesPass._get_other_namespace(node, second or first, label, elements, references)
                    for label in others
                )
            scopes.append(replace(scope, namespace=SimpleNamespace(**namespace), references=references))
        return scopes

    @staticmethod
    def _get_other_namespace(
        node: _Node,
        role: str,
        label: str,
        elements: dict[str, _Block],
        references: dict[Expression, Reference],
    ) -> SimpleNamespace:
        """Return the namespace of one separate element a neighbour interaction reads."""
        other, other_references = ScopesPass._get_namespace(
            ScopesPass._resolve_path(node, role, label, elements),
            ReadKind.SINGLE,
        )
        references.update(other_references)
        return other

    @staticmethod
    def _get_scopes_of(
        block: _Block,
        elements: dict[str, _Block],
        declarations: _Declarations,
        observer: Observer,
    ) -> tuple[list[KernelScope], _Declarations]:
        """Return the kernel scopes of a component."""
        if not block.node.interaction:
            return [ScopesPass._get_member_scope(block, declarations.time)], declarations
        elements = ScopesPass._copy_with_constants(block, elements)
        scopes, declarations = ScopesPass._get_interaction_scopes_of(block, elements, declarations, observer)
        blocks = list(declarations.blocks.values())
        return [ScopesPass._copy_with_interactions(scope, block, blocks) for scope in scopes], declarations

    @staticmethod
    def _get_interaction_scopes_of(
        block: _Block,
        elements: dict[str, _Block],
        declarations: _Declarations,
        observer: Observer,
    ) -> tuple[list[KernelScope], _Declarations]:
        """Return the kernel scopes of an interaction."""
        time = declarations.time
        component = block.node.component
        bound = [
            role for role in declarations_of(component, VariableKind.ROLE) if binding_of(component, role) is not None
        ]
        edges = isinstance(component, BaseInteraction) and component._runs_on_edges()
        if edges and ScopesPass._binds_separate(block, bound, elements):
            return ScopesPass._separate_scopes(block, bound, elements, time, observer), declarations
        if edges and bound:
            return ScopesPass._get_edge_scopes(block, elements, declarations)
        grouped = isinstance(component, BaseInteraction) and component._get_grouping() is not None
        hyperedges = isinstance(component, BaseInteraction) and component._runs_on_hyperedges()
        if (hyperedges and bound) or grouped:
            gathered = ScopesPass._get_grouping_scopes if grouped else ScopesPass._get_hyperedge_scopes
            return gathered(block, elements, time), declarations
        paired = isinstance(component, BaseInteraction) and component._get_within() is not None
        if paired:
            return [ScopesPass._get_pair_scope(block, elements, time)], declarations
        return ScopesPass._get_interaction_scopes(block, elements, time, observer), declarations
