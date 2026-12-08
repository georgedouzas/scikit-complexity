"""Find the states and parameters of every component of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import re
from collections import Counter
from collections.abc import Mapping, Sequence, Sized
from dataclasses import replace
from typing import cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import CC, RR, ZZ, Expression, I, oo
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from ...components.base import BaseComponent
from ...components.interactions import BaseInteraction
from ...components.laws.utils import coordinate
from ...components.laws.utils._phase import COORDINATE_PREFIX
from ...components.spaces import BaseSpace, ContinuousSpace, LatticeSpace, NetworkSpace, PhaseSpace
from ...enums import VariableKind
from ...errors import LabelError, SpaceError, ValidationError
from ...types import Array, PowerSeries
from .._enums import ReadKind
from .._utils import (
    _WienerProcess,
    binding_of,
    components_of,
    declarations_of,
    declared_value,
    default_of,
    own_declarations,
    symbol,
    vector,
)
from ..problems import Entry, TensorEntries
from ..problems._compiled_element import _Variable
from ..problems._field_element import FieldElement
from ..problems._group_element import GroupElement
from ..problems._reference import Reference
from ._base import BasePass
from ._compilation import ACTIVE, ENDS, MEMBERS, Compilation, _Block, _CensusRecord, _Declarations, _Node
from ._laws import _LinearProgramLaw

HIDDEN_MEMBERS = '~members'
MATRIX_AXES = 2
MAX_SHOWN_COMPONENTS = 10


class LayoutPass(BasePass):
    """A pass that finds the states and parameters of every component.

    A state is a value that a law changes and a parameter is a value that no law changes. The pass gives every value its
    place in the vector of states or of parameters, in the order of the tree, and checks that no two values share a
    name.

    Read more in the user guide, under Extend the library.

    See Also:
        ScopesPass: Ties the symbols of the laws to these places.
        Compilation: Holds the layout in `layout`.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
        >>> compilation = PassCompiler().prepare(LotkaVolterraSystem()).compilation_
        >>> [entry.name for entry in compilation.layout.parameters]
        ['growth.r', 'predation.a', 'predation.b', 'death.d']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('nodes', 'census')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('layout',)

    def _apply(self, inputs: object = None) -> None:
        """Declare the components of the nodes."""
        compilation = self.compilation_
        declarations = _Declarations(time=symbol('t'))
        nodes = Compilation._get_required(compilation.nodes, 'nodes')
        groups = LayoutPass._get_group_sizes(nodes)
        actives = LayoutPass._get_active_sizes(nodes)
        trained = frozenset(compilation.trained)
        for node in nodes:
            declarations, _ = self._declare_component(declarations, node, groups, trained, actives)
        self._check_symbol_names(declarations.blocks)
        compilation.layout = self._copy_with_program_values(
            declarations,
            Compilation._get_required(compilation.census, 'census').records,
        )

    @staticmethod
    def _copy_with_program_values(
        declarations: _Declarations,
        records: Sequence[_CensusRecord],
    ) -> _Declarations:
        """Return the declarations with the hidden states of linear programs.

        The states record the objective values and duals of linear programs. Every partition compiles the same layout,
        so every law declares them whichever partition solves it.

        Args:
            declarations:
                The declarations of the components.

            records:
                The laws of the system.

        Returns:
            declarations:
                The declarations with the hidden states.
        """
        counts: Counter[tuple[str, str]] = Counter()
        for record in records:
            law = record.law
            if not isinstance(law, _LinearProgramLaw):
                continue
            kinds = [('objective', len(law.objectives)), ('dual', len(law.constraints) if law.duals else 0)]
            for kind, count in kinds:
                for _ in range(count):
                    position = counts[record.owner, kind]
                    counts[record.owner, kind] += 1
                    rows = record.members
                    shape, members = ((rows,), rows) if rows > 1 else ((), None)
                    name = f'{record.owner}.{kind}_{position}'
                    entry = Entry(name, declarations.ends[True], shape, RR, members)
                    declarations = LayoutPass._copy_with_entry(declarations, entry, np.zeros(rows), is_state=True)
        return declarations

    @staticmethod
    def _check_symbol_names(blocks: Mapping[str, _Block]) -> None:
        """Raise an error when two variables produce the same symbol name."""
        seen: dict[str, str] = {}
        for block in blocks.values():
            for item, reference in block.references.items():
                name = str(item)
                if name.startswith(COORDINATE_PREFIX):
                    continue
                if name in seen and seen[name] != reference.entry.name:
                    error_msg = (
                        f'{reference.entry.name} and {seen[name]} produce the same symbol {name}. Rename one '
                        'of their labels or variables.'
                    )
                    raise LabelError(error_msg)
                seen[name] = reference.entry.name

    @staticmethod
    def _get_group_sizes(nodes: list[_Node]) -> dict[str, int]:
        """Return the number of members of every group of a system tree, by path."""
        return {node.path: node.members for node in nodes if node.members is not None and not node.interaction}

    @staticmethod
    def _get_active_sizes(nodes: list[_Node]) -> dict[str, int]:
        """Return the starting size of every group whose members change, by path.

        They are the groups on a network whose nodes or edges are added or removed, such as the nodes of a power grid
        that fail one after another.
        """
        return {node.path: node.active for node in nodes if node.active is not None and not node.interaction}

    @staticmethod
    def _declare_component(
        declarations: _Declarations,
        node: _Node,
        groups: Mapping[str, int],
        trained: frozenset[str] = frozenset(),
        actives: Mapping[str, int] | None = None,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations with a component added, and the block of the component.

        The states and parameters of the component are added. A parameter that a training trains is adaptive, a state
        that no law of the component changes and the training sets.

        Args:
            declarations:
                The declarations so far.

            node:
                The component with its place in the tree.

            groups:
                The number of members of every group of the system tree, by path, which give the shapes of shaped
                parameters.

            trained:
                The dotted paths of the parameters a training trains, such as `recurrence.A`.

            actives:
                The initial number of members of every group whose members change during a run, by path, or `None`.

        Returns:
            declarations:
                The declarations with the component.

            block:
                The block of the component.
        """
        block = _Block(node)
        states = {} if node.is_agent else declarations_of(node.component_type, VariableKind.STATE)
        shaped = LayoutPass._get_member_shaped(node, groups)
        parameters = {**declarations_of(node.component_type, VariableKind.PARAMETER), **shaped}
        adaptive = {
            variable: replace(declaration, kind=VariableKind.STATE, adaptive=True)
            for variable, declaration in parameters.items()
            if f'{node.path}.{variable}' in trained
        }
        states = {**states, **adaptive}
        parameters = {variable: item for variable, item in parameters.items() if variable not in adaptive}
        for variable, declaration in states.items():
            if declaration.shape is None:
                declarations, block = LayoutPass._declare(declarations, block, variable, declaration, is_state=True)
        for variable, declaration in parameters.items():
            if declaration.shape is None:
                declarations, block = LayoutPass._declare(declarations, block, variable, declaration, is_state=False)
        for variable, declaration in {**states, **parameters}.items():
            if declaration.shape is not None and LayoutPass._binds_one(node, declaration, groups):
                plain = LayoutPass._get_one_member_declaration(node, variable, declaration)
                is_state = variable in states
                declarations, block = LayoutPass._declare(declarations, block, variable, plain, is_state=is_state)
            elif declaration.shape is not None:
                shape = LayoutPass._get_role_shape(node, variable, declaration, groups)
                active = LayoutPass._get_active_of(node, declaration, actives or {})
                declarations, block = LayoutPass._declare_shaped(
                    declarations,
                    block,
                    variable,
                    shape,
                    declaration,
                    active=active,
                )
        if node.is_agent:
            declarations, block = LayoutPass._declare_agents(declarations, block)
        declarations, block = LayoutPass._declare_coordinates(declarations, block)
        if isinstance(node.component, BaseInteraction):
            declarations = LayoutPass._declare_processes(declarations, node)
        declarations, block = LayoutPass._declare_activity(declarations, block)
        return replace(declarations, blocks={**declarations.blocks, node.path: block}), block

    @staticmethod
    def _declare_activity(declarations: _Declarations, block: _Block) -> tuple[_Declarations, _Block]:
        """Return the declarations and block with the activity of a growing or bare group."""
        node = block.node
        if node.active is not None:
            return LayoutPass._declare_topology(declarations, block)
        if LayoutPass._is_bare_group(node, block):
            return LayoutPass._declare_hidden(declarations, block, ACTIVE, np.ones(node.members or 0))
        return declarations, block

    @staticmethod
    def _is_bare_group(node: _Node, block: _Block) -> bool:
        """Return whether a block is a group with no values, such as network nodes.

        Such a group gets the activity of its members, so a law can count them with `reduction(1, kind='count',
        over=s.target)`, such as the nodes of a network before the laws that add nodes make it a growing group, or the
        agents of a village.
        """
        group = node.component
        on_nodes = isinstance(group, GroupElement) and group.on not in {'edges', 'hyperedges'}
        return on_nodes and node.members is not None and not block.symbols

    @staticmethod
    def _declare_processes(declarations: _Declarations, node: _Node) -> _Declarations:
        """Return the declarations with a block of Wiener process handles.

        The block holds the handle `dW` of every Wiener process an interaction binds.
        """
        processes, handles = dict(declarations.processes), dict(declarations.handles)
        for path, wiener in LayoutPass._get_noise_processes([node]).items():
            if path in processes:
                continue
            base = f'dW_{re.sub(r"[^0-9A-Za-z]", "_", path)}'
            handle = (
                symbol(base)
                if wiener.dimension == 1
                else vector(symbol(f'{base}_{index}') for index in range(wiener.dimension))
            )
            process = _Node(path, node.scope, wiener, node.space, _WienerProcess, interaction=True)
            processes[path] = _Block(process, {'dW': handle})
            for index, item in enumerate(components_of(handle)):
                handles[item] = (path, index)
        return replace(declarations, processes=processes, handles=handles)

    @staticmethod
    def _copy_with_entry(
        declarations: _Declarations,
        entry: Entry,
        value: Array,
        is_state: bool,
    ) -> _Declarations:
        """Return the declarations with an entry and its initial value added.

        They are added to the states or the parameters.
        """
        if is_state:
            return replace(
                declarations,
                states=(*declarations.states, entry),
                initial_states=(*declarations.initial_states, value),
            )
        return replace(
            declarations,
            parameters=(*declarations.parameters, entry),
            initial_parameters=(*declarations.initial_parameters, value),
        )

    @staticmethod
    def _declare(
        declarations: _Declarations,
        block: _Block,
        variable: str,
        declaration: _Variable,
        is_state: bool,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations and the block with one variable of a component added."""
        node = block.node
        name = f'{node.path}.{variable}'
        per = block.per
        if declaration.per is None:
            member_shape = LayoutPass._get_shape_of(name, declaration, node.space)
        else:
            member_shape = LayoutPass._get_per_entry_shape(node, variable, declaration)
            per = per | {variable}
        members = None if node.is_agent else node.members
        shape = member_shape if members is None else (members, *member_shape)
        value = LayoutPass._coerce_value(
            name,
            LayoutPass._get_value_of(node, variable),
            member_shape,
            declaration.domain if declaration.bounds is None else RR,
            members,
            period=declaration.period,
        )
        is_complex = declaration.domain is CC
        start = declarations.ends[is_state]
        tensor = LayoutPass._get_tensor_of(declaration, node.space)
        entry = Entry(name, start, shape, declaration.domain, members, is_complex, declaration.period, tensor)
        base = f'{variable}_{re.sub(r"[^0-9A-Za-z]", "_", node.path)}'
        suffixes = tensor.names if tensor is not None else range(member_shape[0] if member_shape else 0)
        names = [f'{base}_{suffix}' for suffix in suffixes] if member_shape else [base]
        columns = [f'{item}_{part}' for item in names for part in ('re', 'im')] if is_complex else names
        domain = RR if is_complex else declaration.domain
        components = [symbol(item, domain) for item in columns]
        values_of = (
            [real + I * imaginary for real, imaginary in itertools.batched(components, 2)] if is_complex else components
        )
        block = replace(
            block,
            symbols={**block.symbols, variable: vector(values_of) if member_shape else values_of[0]},
            entries={**block.entries, variable: entry},
            references={
                **block.references,
                **{item: Reference(entry, is_state, column) for column, item in enumerate(components)},
            },
            per=per,
        )
        return LayoutPass._copy_with_entry(declarations, entry, value, is_state), block

    @staticmethod
    def _binds_one(node: _Node, declaration: _Variable, groups: Mapping[str, int]) -> bool:
        """Return whether a parameter per member has a role that binds one element.

        Such a parameter holds the one value of that element, as a plain parameter does, so a system of single elements
        and the same system replicated into groups take the same interaction, such as the rate of a map that `replicate`
        gives every member of its own.
        """
        shape = declaration.shape or ()
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        if len(shape) != 1 or shape[0] not in roles:
            return False
        label = binding_of(node.component, shape[0])
        return isinstance(label, str) and f'{node.scope}{label}' not in groups

    @staticmethod
    def _get_one_member_declaration(node: _Node, variable: str, declaration: _Variable) -> _Variable:
        """Return the declaration of a parameter per member whose role binds one element.

        It is a plain parameter of one value, or a vector of its length when the member holds a vector, such as the
        weights of the inputs of a single neuron or the centre of a single trap.
        """
        value = np.asarray(LayoutPass._get_value_of(node, variable), dtype=object)
        if value.ndim == 1:
            return replace(declaration, shape=None, vector=True, n_dim=value.shape[0])
        return replace(declaration, shape=None)

    @staticmethod
    def _get_active_of(node: _Node, declaration: _Variable, actives: Mapping[str, int]) -> int | None:
        """Return the starting size of the group of a parameter per member, or `None`.

        It is `None` unless the role of the parameter binds a group whose members change during a run.
        """
        shape = declaration.shape or ()
        label = binding_of(node.component, shape[0]) if len(shape) == 1 else None
        return actives.get(f'{node.scope}{label}') if isinstance(label, str) else None

    @staticmethod
    def _get_role_shape(
        node: _Node,
        variable: str,
        declaration: _Variable,
        groups: Mapping[str, int],
    ) -> tuple[int, ...]:
        """Return the shape of a shaped parameter.

        It comes from the sizes of the groups its roles bind.

        Args:
            node:
                The component with its place in the tree.

            variable:
                The name of the parameter.

            declaration:
                The declaration of the parameter.

            groups:
                The number of members of every group of the system tree, by path.

        Returns:
            shape:
                The number of members of the group of every role of the shape.

        Raises:
            ValidationError:
                A role of the shape is not a role of the component or is not bound to a group.
        """
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        shape = []
        for role in declaration.shape or ():
            label = binding_of(node.component, role) if role in roles else None
            size = groups.get(f'{node.scope}{label}') if isinstance(label, str) else None
            if size is None:
                error_msg = (
                    f'{node.path}.{variable} is shaped by the role {role!r}, which binds {label!r}, not a group. Bind '
                    f'the role {role!r} to a group, whose number of members gives the size of the parameter.'
                )
                raise ValidationError(error_msg)
            shape.append(size)
        return tuple(shape)

    @staticmethod
    def _get_member_shaped(node: _Node, groups: Mapping[str, int]) -> dict[str, _Variable]:
        """Return the matrix arguments of an interaction shaped by the sizes of its groups.

        An argument given as an array of two or more axes, each as long as a group bound to a role of the interaction,
        is a parameter with one entry per combination of members, such as the interaction matrix `a_ij` of the species
        of a community or the coupling tensor `a_ijk` of their triplets. Each axis takes the first role whose group has
        its length.
        """
        component = node.component
        if not isinstance(component, BaseInteraction):
            return {}
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        bound = {role: binding_of(component, role) for role in roles}
        sizes = {
            role: groups[f'{node.scope}{label}']
            for role, label in bound.items()
            if isinstance(label, str) and f'{node.scope}{label}' in groups
        }
        per_member = {
            name
            for name, declaration in declarations_of(component, VariableKind.PARAMETER).items()
            if declaration.shape is not None
        }
        allowed = component._get_allowed()
        shaped = {}
        for name, value in component._get_compiled_params().items():
            if name in roles or name in per_member or not isinstance(value, list | np.ndarray):
                continue
            try:
                array = np.asarray(value)
            except ValueError:
                continue
            if array.ndim < MATRIX_AXES or not np.issubdtype(array.dtype, np.number):
                continue
            axes = [next((role for role, size in sizes.items() if size == length), None) for length in array.shape]
            if None not in axes:
                domain = allowed.get(name, RR)
                shaped[name] = _Variable(VariableKind.PARAMETER, domain, shape=tuple(str(role) for role in axes))
        return shaped

    @staticmethod
    def _declare_shaped(
        declarations: _Declarations,
        block: _Block,
        variable: str,
        shape: tuple[int, ...],
        declaration: _Variable,
        *,
        active: int | None = None,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations and the block with a shaped parameter added.

        The parameter is one of a component. The parameter takes one block of the vector in row-major order, which laws
        read as `s.<variable>`, one symbol that the reductions taking it lower to the reshaped block. A matrix given as
        its entries row after row takes its shape back. A complex parameter per member, such as the constant `c` of
        `z**2 + c` at every point of a plane, holds the real and imaginary part of every member in a row, and laws read
        it as `c_re + I*c_im`, as a complex value of an element. A real parameter per member given as an array of one
        row per member holds a vector per member, such as the weights of the inputs of every neuron, which laws read as
        `s.<variable>`, the row of their own member, as they read a vector state. A parameter per member of a group
        whose members change during a run, given for the `active` members it starts with, such as the capacity of every
        node of a power grid, takes the default value for the members added later, so every member keeps its own value
        while others leave.
        """
        node = block.node
        name = f'{node.path}.{variable}'
        given = LayoutPass._get_value_of(node, variable)
        starting = np.asarray(given, dtype=object)
        if active is not None and starting.ndim == 1 and len(starting) == active < shape[0]:
            default = default_of(node.component_type, variable)
            given = np.concatenate([starting.astype(float), np.full(shape[0] - active, default, dtype=float)])
        entries = np.asarray(given, dtype=object)
        per_member = len(declaration.shape or ()) == 1
        if len(shape) >= MATRIX_AXES and entries.ndim == 1 and entries.size == np.prod(shape):
            given = entries.astype(float).reshape(shape)
        if per_member and entries.ndim == MATRIX_AXES and declaration.domain is not CC:
            shape = (shape[0], entries.shape[1])
        value = LayoutPass._coerce_value(name, given, shape, declaration.domain)
        is_state = declaration.adaptive
        members = shape[0] if per_member else None
        is_complex = declaration.domain is CC and members is not None
        entry = Entry(name, declarations.ends[is_state], shape, declaration.domain, members, is_complex)
        base = f'{variable}_{re.sub(r"[^0-9A-Za-z]", "_", node.path)}'
        if len(shape) > 1 and members is not None:
            components = [symbol(f'{base}_{index}', declaration.domain) for index in range(shape[1])]
            handle = vector(components)
            references = {item: Reference(entry, is_state, column) for column, item in enumerate(components)}
        elif is_complex:
            parts = [symbol(f'{base}_{part}', RR) for part in ('re', 'im')]
            handle = parts[0] + I * parts[1]
            references = {item: Reference(entry, is_state, column) for column, item in enumerate(parts)}
        else:
            handle = symbol(base, declaration.domain)
            references = {handle: Reference(entry, is_state, 0)}
        block = replace(
            block,
            symbols={**block.symbols, variable: handle},
            entries={**block.entries, variable: entry},
            references={**block.references, **references},
        )
        return LayoutPass._copy_with_entry(declarations, entry, value, is_state), block

    @staticmethod
    def _declare_coordinates(
        declarations: _Declarations,
        block: _Block,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations and block with the hidden class coordinate parameters.

        There is a parameter of every class coordinate at every site.
        """
        component = block.node.component
        space = component.space if isinstance(component, FieldElement) else None
        if not isinstance(space, PhaseSpace):
            return declarations, block
        space.prepare()
        rows = space.size_
        for name, axis in space.class_axes_.items():
            shape = [1] * space.n_dim_
            shape[axis] = -1
            values = np.broadcast_to(np.reshape(space.coordinates_[name], shape), space.shape_).ravel().copy()
            variable = f'{COORDINATE_PREFIX}{name}'
            entry = Entry(f'{block.node.path}.{variable}', declarations.ends[False], (rows,), RR, rows)
            declarations = LayoutPass._copy_with_entry(declarations, entry, values, is_state=False)
            block = replace(
                block,
                symbols={**block.symbols, variable: coordinate(name)},
                entries={**block.entries, variable: entry},
                references={**block.references, coordinate(name): Reference(entry, False, 0, ReadKind.MEMBER)},
            )
        return declarations, block

    @staticmethod
    def _declare_agents(declarations: _Declarations, block: _Block) -> tuple[_Declarations, _Block]:
        """Return the declarations and block with the symbols agent reductions read.

        The reductions are those of an agent group. The symbols are the members, the scalar states, and the scalar
        parameters of the group. The states of agents live in the agent stepper, so their symbols have no entries. The
        symbol of the members comes first in the namespace, so a count names the group by it.
        """
        node = block.node
        base = re.sub(r'[^0-9A-Za-z]', '_', node.path)
        members = symbol(f'members_{base}')
        symbols: dict[str, Expression | FreeModuleElement] = {HIDDEN_MEMBERS: members, **block.symbols}
        agents = {**declarations.agents, members: (node.path, '')}
        for variable, declaration in declarations_of(node.component_type, VariableKind.STATE).items():
            if declaration.vector or declaration.domain is CC:
                continue
            item = symbol(f'{variable}_{base}', declaration.domain)
            symbols[variable] = item
            agents[item] = (node.path, variable)
        for variable in block.entries:
            value = symbols[variable]
            if isinstance(value, Expression) and value.is_symbol():
                agents[value] = (node.path, variable)
        return replace(declarations, agents=agents), replace(block, symbols=symbols)

    @staticmethod
    def _declare_hidden(
        declarations: _Declarations,
        block: _Block,
        variable: str,
        values: Array,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations and block with a hidden parameter.

        The parameter has one value, or one row per member of a group. Laws read the parameter as `s.<variable>`, a
        vector for values with one row per member.
        """
        node = block.node
        rows = node.members or 1
        shape = (rows, *np.shape(values)[1:])
        entry = Entry(f'{node.path}.{variable}', declarations.ends[False], shape, RR, rows)
        base = f'{variable.strip("_")}_{re.sub(r"[^0-9A-Za-z]", "_", node.path)}_topology'
        items = [symbol(f'{base}_{column}', RR) for column in range(shape[1])] if len(shape) > 1 else [symbol(base, RR)]
        block = replace(
            block,
            symbols={**block.symbols, variable: vector(items) if len(shape) > 1 else items[0]},
            entries={**block.entries, variable: entry},
            references={
                **block.references,
                **{item: Reference(entry, False, column) for column, item in enumerate(items)},
            },
        )
        return (
            LayoutPass._copy_with_entry(declarations, entry, np.ravel(np.asarray(values, dtype=float)), is_state=False),
            block,
        )

    @staticmethod
    def _declare_topology(declarations: _Declarations, block: _Block) -> tuple[_Declarations, _Block]:
        """Return the declarations and block with the activity of every row.

        The rows are those of a capacity group. A group on edges also gets the ends of every edge, and a group on
        hyperedges the members of every hyperedge, whose hyperedges all have one size.
        """
        node = block.node
        group = node.component
        if not isinstance(group, GroupElement):
            error_msg = f'{node.path} has a capacity, but it is not a group.'
            raise ValidationError(error_msg)
        rows, active = node.members or 0, node.active or 0
        declarations, block = LayoutPass._declare_hidden(
            declarations,
            block,
            ACTIVE,
            (np.arange(rows) < active).astype(float),
        )
        if group.on not in {'edges', 'hyperedges'}:
            return declarations, block
        space = node.space
        if not isinstance(space, NetworkSpace):
            error_msg = f'The group {node.path} lies on the {group.on} of a space that is not a network.'
            raise ValidationError(error_msg)
        if group.on == 'hyperedges':
            return LayoutPass._declare_hidden(declarations, block, MEMBERS, LayoutPass._get_members(node, space))
        padding = np.zeros(rows - active, dtype=np.intp)
        for variable, ends in zip(ENDS, space.edges_[group.layer], strict=True):
            declarations, block = LayoutPass._declare_hidden(
                declarations,
                block,
                variable,
                np.concatenate([ends, padding]),
            )
        return declarations, block

    @staticmethod
    def _get_members(node: _Node, space: NetworkSpace) -> Array:
        """Return the member nodes of every row of a variable group on hyperedges.

        The free rows hold zeros. A group with a rank holds a column per member of its largest hyperedge, and a smaller
        hyperedge fills its last columns with -1, no member.

        Args:
            node:
                The node of the variable group.

            space:
                The prepared network space.

        Returns:
            members:
                The member nodes of every row, with zeros in the free rows.

        Raises:
            ValidationError:
                The group has no rank and the hyperedges of the network have more than one size, or none, or a
                hyperedge holds more members than the rank.
        """
        sizes = sorted({len(hyperedge) for hyperedge in space.hyperedges_})
        rank = node.get_rank()
        if rank is None and len(sizes) != 1:
            error_msg = (
                f'The variable group {node.path} lies on the hyperedges of a network whose hyperedges have the sizes '
                f'{sizes}. Give the network hyperedges of one size, which every new hyperedge also has.'
            )
            raise ValidationError(error_msg)
        width = int(rank) if rank is not None else sizes[0]
        if sizes and sizes[-1] > width:
            error_msg = (
                f'The variable group {node.path} has rank {width}, but the network holds a hyperedge of {sizes[-1]} '
                'members. Give a rank of at least the size of its largest hyperedge.'
            )
            raise ValidationError(error_msg)
        members = np.zeros(((node.members or 0), width))
        for row, hyperedge in enumerate(space.hyperedges_):
            members[row] = [*hyperedge, *([-1] * (width - len(hyperedge)))]
        return members

    @staticmethod
    def _get_plain_value_of(component: object, variable: str) -> object:
        """Return the value of a variable of a component that is no group, or its default.

        An interaction gives the value it declares, such as the entries of a square matrix of weights, or else its
        argument or its entry of `params`, such as a matrix with an axis per role.
        """
        if isinstance(component, BaseInteraction):
            declared = own_declarations(component)
            if variable in declared:
                return declared_value(component, variable, declared[variable])
        arguments = component._get_law_params() if isinstance(component, BaseComponent) else {}
        return arguments[variable] if variable in arguments else default_of(component, variable)

    @staticmethod
    def _get_value_of(node: _Node, variable: str) -> object:
        """Return the value of a variable of a component.

        For a group without it, it is the default of the element type.

        Args:
            node:
                The component with its place in the tree.

            variable:
                The name of the variable.

        Returns:
            value:
                The value given by the user or the default.
        """
        component = node.component
        if not isinstance(component, GroupElement):
            return LayoutPass._get_plain_value_of(component, variable)
        values = component.values_
        default = default_of(node.component_type, variable)
        if variable not in values:
            return default
        value = values[variable]
        declaration = declarations_of(node.component_type, VariableKind.STATE).get(variable)
        if declaration is not None and (declaration.domain is None or declaration.domain is object):
            return value
        shape = np.shape(np.asarray(value))
        space = component.space
        if isinstance(space, LatticeSpace) and shape == space.shape_:
            return np.ravel(np.asarray(value))
        if node.active is not None and shape and shape[0] == node.active and (node.members or 0) > node.active:
            rows = (node.members or 0) - node.active
            padding = np.broadcast_to(np.asarray(default, dtype=float), (rows, *shape[1:]))
            return np.concatenate([np.asarray(value, dtype=float), padding])
        return value

    @staticmethod
    def _get_per_entry_shape(node: _Node, variable: str, declaration: _Variable) -> tuple[int, ...]:
        """Return the shape of a parameter with one value per entry of a variadic role.

        It first checks its length.
        """
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        role = declaration.per
        if role not in roles or not roles[role].variadic:
            error_msg = (
                f'{node.path}.{variable} is declared per entry of {role!r}, which is not a variadic role of '
                f'{type(node.component).__name__}. Declare the role with `role(variadic=True)`.'
            )
            raise ValidationError(error_msg)
        entries = len(cast(Sized, binding_of(node.component, role)))
        value = LayoutPass._get_value_of(node, variable)
        given = len(value) if isinstance(value, list | tuple | np.ndarray) and np.ndim(value) else None
        if given is not None and given != entries:
            error_msg = (
                f'Interaction {node.path} gives its parameter {variable!r} {given} values, but its role {role!r} binds '
                f'{entries} entries. Give one value per entry.'
            )
            raise ValidationError(error_msg)
        return (entries,)

    @staticmethod
    def _get_tensor_of(declaration: _Variable, space: BaseSpace | None) -> TensorEntries | None:
        """Return the independent components of a declared tensor state in its space.

        It is `None` for any other state. A tensor of a given number of rows, such as a matrix value, needs no space.
        """
        if declaration.tensor is None:
            return None
        if declaration.n_dim is not None:
            tensor = TensorEntries(declaration.tensor, declaration.n_dim)
        elif space is not None:
            tensor = TensorEntries(declaration.tensor, int(space.n_dim_))
        else:
            return None
        tensor._check()
        return tensor

    @staticmethod
    def _get_shape_of(name: str, declaration: _Variable, space: BaseSpace | None) -> tuple[int, ...]:
        """Return the shape of a declared variable in its space.

        Args:
            name:
                The dotted name of the variable.

            declaration:
                The declaration of the variable.

            space:
                The nearest enclosing space.

        Returns:
            shape:
                `()` for a scalar, `(n_dim,)` for a vector, the number of independent components for a tensor, the
                number of real components of a matrix for a matrix group state, and the order of a truncated power
                series state.

        Raises:
            SpaceError:
                A vector or a tensor variable has no enclosing space.

            ValidationError:
                The space dimension is not a positive integer, or a position has another number of components.
        """
        if declaration.group is not None:
            return (declaration.group.size,)
        if isinstance(declaration.domain, PowerSeries):
            return (declaration.domain.order,)
        if not declaration.vector and declaration.tensor is None:
            return ()
        if declaration.n_dim is not None:
            LayoutPass._check_position_shape(name, declaration, space)
            tensor = LayoutPass._get_tensor_of(declaration, space)
            return (declaration.n_dim,) if tensor is None else (len(tensor.indices),)
        if space is None:
            error_msg = (
                f'{name} is a vector or a tensor, so the system that holds it or one of its parents must have a space.'
            )
            raise SpaceError(error_msg)
        if not Entry._contains(RealSet.open(0, oo), space.n_dim_) or not Entry._contains(ZZ, space.n_dim_):
            error_msg = f'The space of {name} has n_dim = {space.n_dim_!r}, which is not a positive integer.'
            raise ValidationError(error_msg)
        tensor = LayoutPass._get_tensor_of(declaration, space)
        return (int(space.n_dim_),) if tensor is None else (len(tensor.indices),)

    @staticmethod
    def _check_position_shape(name: str, declaration: _Variable, space: BaseSpace | None) -> None:
        """Raise an error for a position without one component per axis of its space.

        A position `[1, 2, 3]` in a plane has the wrong shape, since the plane has 2 axes.
        """
        if declaration.role != 'position' or not declaration.vector or not isinstance(space, ContinuousSpace):
            return
        n_dim = space.prepare().n_dim_
        if declaration.n_dim != n_dim:
            error_msg = (
                f'{name} is a position of shape ({declaration.n_dim},) in a space of {n_dim} dimensions. Give it the '
                f'shape ({n_dim},), one component per axis.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _describe(value: object) -> str:
        """Return the repr of a small value, or the shape of a large array.

        A large array has many components.
        """
        if isinstance(value, np.ndarray | list | tuple) and np.size(value) > MAX_SHOWN_COMPONENTS:
            return f'an array of shape {np.shape(value)}'
        return repr(value)

    @staticmethod
    def _get_flat_value(
        name: str,
        value: object,
        array: npt.NDArray[np.generic],
        shape: tuple[int, ...],
        members: int | None,
    ) -> npt.NDArray[np.generic]:
        """Return an encoded value as flat components of the given shape.

        For a group, the components go member after member.
        """
        if members is not None:
            return LayoutPass._coerce_group_value(name, value, array, shape, members)
        if not shape and array.ndim == 0:
            return array.reshape(1)
        if shape and array.ndim == 0:
            return np.full(shape, array.item(), dtype=array.dtype).ravel()
        if array.shape != shape:
            error_msg = (
                f'{name} = {LayoutPass._describe(value)} has shape {array.shape}, but the variable has shape {shape}.'
            )
            raise ValidationError(error_msg)
        return array.ravel()

    @staticmethod
    def _coerce_group_value(
        name: str,
        value: object,
        array: npt.NDArray[np.generic],
        shape: tuple[int, ...],
        members: int,
    ) -> npt.NDArray[np.generic]:
        """Return a group value as flat member-major components.

        Shared values are broadcast.
        """
        if array.shape in ((), shape):
            return np.broadcast_to(array, (members, *shape)).ravel().copy()
        if array.shape == (members, *shape):
            return array.ravel()
        count = array.shape[0] if array.ndim else 1
        error_msg = (
            f'{name} = {LayoutPass._describe(value)} has {count} values of shape {array.shape[1:]} for a group of '
            f'{members} members of shape {shape}. Give one value per member or one value shared by every member.'
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _coerce_value(
        name: str,
        value: object,
        shape: tuple[int, ...],
        domain: object,
        members: int | None = None,
        *,
        period: object = None,
    ) -> npt.NDArray[np.float64]:
        """Return a value as a flat float array of the given shape after validating it.

        Args:
            name:
                The dotted name of the variable.

            value:
                The value given by the user.

            shape:
                The shape of the variable.

            domain:
                The domain of the variable.

            members:
                The size of the group that holds the variable, or `None` for a single element or an interaction. A group
                value is a per-member array with this first dimension, or one value shared by every member.

            period:
                The period the values wrap around, or `None`.

        Returns:
            array:
                The flat components of the value, member after member for a group, with the real and imaginary part of
                every component in a row for the complex domain.

        Raises:
            ValidationError:
                The value is not numeric, has the wrong shape, or is outside the domain.
        """
        if not Entry._contains(domain, value):
            error_msg = f'{name} = {LayoutPass._describe(value)} is not in its domain {domain}.'
            if Entry._contains(CC, value) and not Entry._contains(RR, value):
                error_msg = (
                    f'{name} = {LayoutPass._describe(value)} has a nonzero imaginary part, which its domain {domain} '
                    f'does not hold. Give {name.rpartition(".")[2]} a complex starting value to give it complex values.'
                )
            raise ValidationError(error_msg)
        flat = LayoutPass._get_flat_value(name, value, Entry._encode(domain, value, period), shape, members)
        return np.ascontiguousarray(flat).view(float) if domain is CC else np.asarray(flat, dtype=float)

    @staticmethod
    def _get_noise_processes(nodes: list[_Node]) -> dict[str, _WienerProcess]:
        """Return the Wiener processes bound by the noise roles of a tree, by path.

        The noise roles are those of the interactions of a system tree. Interactions of one system that bind processes
        of one label share them, at the path of the label in that system.

        Args:
            nodes:
                The nodes of the system tree.

        Returns:
            processes:
                The Wiener processes by path, in the order the interactions first bind them.
        """
        processes: dict[str, _WienerProcess] = {}
        for node in nodes:
            if not isinstance(node.component, BaseInteraction):
                continue
            for name, declaration in declarations_of(node.component, VariableKind.ROLE).items():
                value = binding_of(node.component, name)
                if declaration.noise and isinstance(value, _WienerProcess):
                    processes.setdefault(f'{node.scope}{value.label}', value)
        return processes
