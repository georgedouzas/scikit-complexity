"""Find the states and constants of every component of a system."""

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
    """A pass that finds the states and constants of every component.

    A state is a value that a law changes and a constant is a value that no law changes. The pass gives every value its
    place in the vector of states or of constants, in the order of the tree, and checks that no two values share a
    name.

    Read more in the user guide, under Extend the library.

    See Also:
        ScopesPass: Ties the symbols of the laws to these places.
        Compilation: Holds the layout in `layout`.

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
        >>> [entry.name for entry in compilation.layout.constants]
        ['predation.a', 'predation.b']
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
        """Return the declarations with the hidden states of linear programs."""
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
        """Return the starting size of every group whose members change, by path."""
        return {node.path: node.active for node in nodes if node.active is not None and not node.interaction}

    @staticmethod
    def _declare_component(
        declarations: _Declarations,
        node: _Node,
        groups: Mapping[str, int],
        trained: frozenset[str] = frozenset(),
        actives: Mapping[str, int] | None = None,
    ) -> tuple[_Declarations, _Block]:
        """Return the declarations with a component added, and the block of the component."""
        block = _Block(node)
        states = {} if node.is_agent else declarations_of(node.component_type, VariableKind.STATE)
        shaped = LayoutPass._get_member_shaped(node, groups)
        constants = {**declarations_of(node.component_type, VariableKind.CONSTANT), **shaped}
        controls = {
            variable: replace(declaration, kind=VariableKind.STATE, control=True)
            for variable, declaration in constants.items()
            if f'{node.path}.{variable}' in trained
        }
        states = {**states, **controls}
        constants = {variable: item for variable, item in constants.items() if variable not in controls}
        for variable, declaration in states.items():
            if declaration.shape is None:
                declarations, block = LayoutPass._declare(declarations, block, variable, declaration, is_state=True)
        for variable, declaration in constants.items():
            if declaration.shape is None and not LayoutPass._is_agent_data(node, variable, declaration):
                declarations, block = LayoutPass._declare(declarations, block, variable, declaration, is_state=False)
        for variable, declaration in {**states, **constants}.items():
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
        group = node.component
        on_nodes = isinstance(group, GroupElement) and group.on not in {'edges', 'hyperedges'}
        if on_nodes and node.members is not None and not block.symbols:
            return LayoutPass._declare_hidden(declarations, block, ACTIVE, np.ones(node.members or 0))
        return declarations, block

    @staticmethod
    def _declare_processes(declarations: _Declarations, node: _Node) -> _Declarations:
        """Return the declarations with a block of Wiener process handles."""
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
        """Return the declarations with an entry and its initial value added."""
        if is_state:
            return replace(
                declarations,
                states=(*declarations.states, entry),
                initial_states=(*declarations.initial_states, value),
            )
        return replace(
            declarations,
            constants=(*declarations.constants, entry),
            initial_constants=(*declarations.initial_constants, value),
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
        """Return whether a constant per member has a role that binds one element."""
        shape = declaration.shape or ()
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        if len(shape) != 1 or shape[0] not in roles:
            return False
        label = binding_of(node.component, shape[0])
        return isinstance(label, str) and f'{node.scope}{label}' not in groups

    @staticmethod
    def _get_one_member_declaration(node: _Node, variable: str, declaration: _Variable) -> _Variable:
        """Return the declaration of a constant per member whose role binds one element."""
        value = np.asarray(LayoutPass._get_value_of(node, variable), dtype=object)
        if value.ndim == 1:
            return replace(declaration, shape=None, vector=True, n_dim=value.shape[0])
        return replace(declaration, shape=None)

    @staticmethod
    def _get_active_of(node: _Node, declaration: _Variable, actives: Mapping[str, int]) -> int | None:
        """Return the starting size of the group of a constant per member, or `None`."""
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
        """Return the shape of a shaped constant."""
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        shape = []
        for role in declaration.shape or ():
            label = binding_of(node.component, role) if role in roles else None
            size = groups.get(f'{node.scope}{label}') if isinstance(label, str) else None
            if size is None:
                error_msg = (
                    f'{node.path}.{variable} is shaped by the label argument {role!r}, which names {label!r}, not a '
                    f'group. Set {role!r} to a group, whose number of members gives the size of the constant.'
                )
                raise ValidationError(error_msg)
            shape.append(size)
        return tuple(shape)

    @staticmethod
    def _get_member_shaped(node: _Node, groups: Mapping[str, int]) -> dict[str, _Variable]:
        """Return the matrix arguments of an interaction shaped by the sizes of its groups."""
        component = node.component
        if not isinstance(component, BaseInteraction):
            return {}
        roles = declarations_of(component, VariableKind.ROLE)
        bound = {role: binding_of(component, role) for role in roles}
        sizes = {
            role: groups[f'{node.scope}{label}']
            for role, label in bound.items()
            if isinstance(label, str) and f'{node.scope}{label}' in groups
        }
        per_member = {
            name
            for name, declaration in declarations_of(component, VariableKind.CONSTANT).items()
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
                shaped[name] = _Variable(VariableKind.CONSTANT, domain, shape=tuple(str(role) for role in axes))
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
        """Return the declarations and the block with a shaped constant added."""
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
        is_state = declaration.control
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
        """Return the declarations and block with the hidden class coordinate constants."""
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
        """Return the declarations and block with the symbols agent reductions read."""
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
        """Return the declarations and block with a hidden constant."""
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
        """Return the declarations and block with the activity of every row."""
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
        """Return the member nodes of every row of a variable group on hyperedges."""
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
        """Return the value of a variable of a component that is no group, or its default."""
        if isinstance(component, BaseInteraction):
            declared = own_declarations(component)
            if variable in declared:
                return declared_value(component, variable, declared[variable])
        arguments = component._get_law_params() if isinstance(component, BaseComponent) else {}
        return arguments[variable] if variable in arguments else default_of(component, variable)

    @staticmethod
    def _is_agent_data(node: _Node, variable: str, declaration: _Variable) -> bool:
        """Return whether a constant of agents has a value per member, which they carry."""
        if not node.is_agent or node.members is None:
            return False
        shape = np.shape(np.asarray(LayoutPass._get_value_of(node, variable), dtype=object))
        member = LayoutPass._get_shape_of(f'{node.path}.{variable}', declaration, node.space)
        return shape != member and shape == (node.members, *member)

    @staticmethod
    def _get_value_of(node: _Node, variable: str) -> object:
        """Return the value of a variable of a component."""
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
        """Return the shape of a constant with one value per entry of a variadic role."""
        roles = declarations_of(node.component_type, VariableKind.ROLE)
        role = declaration.per
        if role not in roles or not roles[role].variadic:
            error_msg = (
                f'{node.path}.{variable} is declared per entry of {role!r}, which is not a variadic label argument of '
                f'{type(node.component).__name__}. Set {role!r} to a sequence of labels.'
            )
            raise ValidationError(error_msg)
        entries = len(cast(Sized, binding_of(node.component, role)))
        value = LayoutPass._get_value_of(node, variable)
        given = len(value) if isinstance(value, list | tuple | np.ndarray) and np.ndim(value) else None
        if given is not None and given != entries:
            error_msg = (
                f'Interaction {node.path} gives its constant {variable!r} {given} values, but {role!r} names '
                f'{entries} entries. Give one value per entry.'
            )
            raise ValidationError(error_msg)
        return (entries,)

    @staticmethod
    def _get_tensor_of(declaration: _Variable, space: BaseSpace | None) -> TensorEntries | None:
        """Return the independent components of a declared tensor state in its space."""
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
        """Return the shape of a declared variable in its space."""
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
        """Raise an error for a position without one component per axis of its space."""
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
        """Return the repr of a small value, or the shape of a large array."""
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
        """Return an encoded value as flat components of the given shape."""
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
        """Return a group value as flat member-major components."""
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
        """Return a value as a flat float array of the given shape after validating it."""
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
        """Return the Wiener processes bound by the noise roles of a tree, by path."""
        processes: dict[str, _WienerProcess] = {}
        for node in nodes:
            if not isinstance(node.component, BaseInteraction):
                continue
            for name, declaration in declarations_of(node.component, VariableKind.ROLE).items():
                value = binding_of(node.component, name)
                if declaration.noise and isinstance(value, _WienerProcess):
                    processes.setdefault(f'{node.scope}{value.label}', value)
        return processes
