"""Build the tables of the members of the hyperedges of a network."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace
from numbers import Number
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.interactions import BaseInteraction
from ...components.laws.terms import BaseTerm, JumpTerm, NoiseTerm, RateTerm, UpdateTerm
from ...components.laws.utils import maximum, minimum, where
from ...components.spaces import NetworkSpace
from ...errors import RoleError, ValidationError
from ...types import Indices
from .._enums import ReadKind
from .._utils import vector
from ..problems._kernel_scope import KernelScope
from ._base import BasePass
from ._compilation import ACTIVE, MEMBERS, _Block, _Node, _Reduction

MEMBER_LAWS = 'member'
HYPEREDGE_LAWS = 'hyperedge'
HYPEREDGE_REDUCTIONS = ('sum', 'mean', 'count', 'max', 'min')


type Tables = tuple[Indices, list[Indices], Indices, Indices | None]


class HyperedgeTables:
    """A table of the members of the hyperedges of a network, by hyperedge size.

    A hyperedge joins any number of nodes, such as a group of friends who meet together. A law of a hyperedge runs once
    per member of every hyperedge, and every symbol of the law reads its value through a table: the member itself, one
    of the other members, or the hyperedge. On a network whose hyperedges grow and shrink, the tables follow the changes
    during a run. They serve contagion in groups, consensus in committees, and reactions of several molecules.

    Read more in the user guide, under Extend the library.

    See Also:
        NetworkSpace: A space of nodes, edges, and hyperedges.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems import Element, Interaction, System
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.spaces import NetworkSpace
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> space = NetworkSpace(nx.path_graph(4), hyperedges=[(0, 1), (2, 3), (0, 1, 2)])
        >>> nodes = Element('nodes', states={'infected': [1.0, 0.0, 0.0, 0.0]}, space=space)
        >>> rate = lambda s: 0.1 * s.get_value('nodes', at='others')[0].infected
        >>> jump = lambda s: {'frequency': rate(s), 'change': {s.get_value('nodes.infected', at='member'): 1}}
        >>> laws = lambda s: [DynamicLaw(jumps={'jump': jump(s)})]
        >>> infection = Interaction('infection', space=space.get_cells('hyperedges'), laws=laws)
        >>> system = System(components=[nodes, infection])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [scope.rows for scope, _ in compilation.scopes if scope.hyperedge == 'hyperedge']
        [2, 1]
    """

    @staticmethod
    def _get_space(node: _Node, nodes: _Block, second: _Block | None) -> NetworkSpace:
        """Return the network of the nodes."""
        space = nodes.node.space
        if not isinstance(space, NetworkSpace) or not space.hyperedges_:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {nodes.node.path}, which lives on {space!r}. Bind a group on '
                'the nodes of a network space with hyperedges.'
            )
            raise RoleError(error_msg)
        if nodes.rows != space.size_:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {nodes.node.path} of {nodes.rows} members to a network of '
                f'{space.size_} nodes. Bind a group with one member per node.'
            )
            raise RoleError(error_msg)
        if second is not None and second.node.space is not space:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {second.node.path}, which lives on another space than its '
                f'nodes {nodes.node.path}. Give it the network of the nodes.'
            )
            raise RoleError(error_msg)
        return space

    @staticmethod
    def _get_edge_indices(
        node: _Node,
        space: NetworkSpace,
        edges: _Block,
        ends: tuple[Indices, Indices],
    ) -> Indices:
        """Return the edge of a layer that joins the first two members of every hyperedge."""
        layer = edges.node.get_layer()
        sources, targets = space.edges_[layer]
        directed = space.graphs_[layer].is_directed()
        index = {
            (int(first), int(second)): number
            for number, (first, second) in enumerate(zip(sources, targets, strict=True))
        }
        found = []
        for first, second in zip(ends[0].tolist(), ends[1].tolist(), strict=True):
            key = (first, second) if directed else (min(first, second), max(first, second))
            if key not in index:
                error_msg = (
                    f'Hyperedge interaction {node.path} binds the edge group {edges.node.path}, but no edge of its '
                    f'layer joins the nodes {first} and {second}, the first two members of a hyperedge. Order every '
                    'hyperedge so an edge joins its first two members.'
                )
                raise RoleError(error_msg)
            found.append(index[key])
        return np.asarray(found, dtype=np.intp)

    @staticmethod
    def _get_tables(members: np.ndarray, ids: Indices, mode: str) -> tuple[Indices, list[Indices], Indices, np.ndarray]:
        """Return the rows of the focal member, the other members, and the hyperedge."""
        size = members.shape[1]
        slots = range(size) if mode == MEMBER_LAWS else range(1)
        focal = np.concatenate([members[:, slot] for slot in slots])
        others = [
            np.concatenate(
                [members[:, [column for column in range(size) if column != slot][position]] for slot in slots],
            )
            for position in range(size - 1)
        ]
        rows = np.concatenate([members for _ in slots])
        return focal.astype(np.intp), [item.astype(np.intp) for item in others], np.tile(ids, len(slots)), rows

    @staticmethod
    def _get_incidences(space: NetworkSpace, size: int) -> tuple[Indices, list[Indices]]:
        """Return the hyperedges of one size around every node."""
        ids = np.asarray([number for number, item in enumerate(space.hyperedges_) if len(item) == size], dtype=np.intp)
        members = np.asarray([space.hyperedges_[number] for number in ids], dtype=np.intp).reshape(-1, size)
        focal, others, _, _ = HyperedgeTables._get_tables(members, ids, MEMBER_LAWS)
        order = np.argsort(focal, kind='stable')
        counts = np.bincount(focal, minlength=space.size_)
        indptr = np.concatenate([np.zeros(1, dtype=np.intp), np.cumsum(counts)]).astype(np.intp)
        return indptr, [item[order] for item in others]

    @staticmethod
    def _get_sizes(node: _Node, space: NetworkSpace) -> list[int]:
        """Return the sizes of the hyperedges an interaction runs on."""
        sizes = sorted({len(hyperedge) for hyperedge in space.hyperedges_})
        size = node.component._get_hyperedge_size() if isinstance(node.component, BaseInteraction) else None
        if size is None:
            return sizes
        if size not in sizes:
            error_msg = (
                f'Hyperedge interaction {node.path} runs on hyperedges of size {size}, but the hyperedges of its '
                f'network have the sizes {", ".join(map(str, sizes))}. Give one of these sizes.'
            )
            raise RoleError(error_msg)
        return [size]

    @staticmethod
    def _get_tables_of(node: _Node, nodes: _Block, second: _Block | None) -> list[tuple[str, Tables]]:
        """Return the gather tables of every hyperedge size an interaction runs on."""
        space = HyperedgeTables._get_space(node, nodes, second)
        part = second.node.get_placement() if second is not None else None
        if second is not None and part == 'hyperedges' and second.rows != len(space.hyperedges_):
            error_msg = (
                f'Hyperedge interaction {node.path} binds {second.node.path} of {second.rows} members to a network of '
                f'{len(space.hyperedges_)} hyperedges. Give the group one member per hyperedge.'
            )
            raise RoleError(error_msg)
        found: list[tuple[str, Tables]] = []
        for size in HyperedgeTables._get_sizes(node, space):
            ids = np.asarray(
                [number for number, item in enumerate(space.hyperedges_) if len(item) == size],
                dtype=np.intp,
            )
            members = np.asarray([space.hyperedges_[number] for number in ids], dtype=np.intp).reshape(-1, size)
            for mode in (MEMBER_LAWS, HYPEREDGE_LAWS):
                focal, others, hyperedges, rows = HyperedgeTables._get_tables(members, ids, mode)
                edges = None
                if second is not None and part == 'edges':
                    edges = HyperedgeTables._get_edge_indices(node, space, second, (rows[:, 0], rows[:, 1]))
                found.append((mode, (focal, others, hyperedges, edges)))
        return found

    @staticmethod
    def _get_growing_tables_of(
        node: _Node,
        nodes: _Block,
        second: _Block | None,
        growing: _Block,
    ) -> list[tuple[str, Tables]]:
        """Return the gather tables of the rows of a variable group on hyperedges."""
        size = growing.entries[MEMBERS].columns
        if growing.node.get_rank() is not None:
            error_msg = (
                f'Hyperedge interaction {node.path} runs on {growing.node.path}, whose hyperedges have every size up '
                'to its rank. Laws per hyperedge run on a variable group of one size, without a rank.'
            )
            raise RoleError(error_msg)
        if nodes.node.active is None:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {nodes.node.path} on a network whose hyperedges change. '
                'Bind the variable group on its nodes.'
            )
            raise RoleError(error_msg)
        if second is not None and second is not growing:
            error_msg = (
                f'Hyperedge interaction {node.path} binds {second.node.path} on a network whose hyperedges change. '
                f'Bind the variable group on its hyperedges, {growing.node.path}.'
            )
            raise RoleError(error_msg)
        given = node.component._get_hyperedge_size() if isinstance(node.component, BaseInteraction) else None
        if given not in {None, size}:
            error_msg = (
                f'Hyperedge interaction {node.path} runs on hyperedges of size {given}, but the '
                f'hyperedges of {growing.node.path} have size {size}. Give the size {size}.'
            )
            raise RoleError(error_msg)
        rows = growing.rows
        positions = np.arange(rows * size, dtype=np.intp).reshape(rows, size)
        found: list[tuple[str, Tables]] = []
        for mode in (MEMBER_LAWS, HYPEREDGE_LAWS):
            focal, others, hyperedges, _ = HyperedgeTables._get_tables(positions, np.arange(rows, dtype=np.intp), mode)
            found.append((mode, (focal, others, hyperedges, None)))
        return found

    @staticmethod
    def _get_scaled(
        scope: KernelScope,
        law: BaseTerm,
        value: object,
        activity: Expression,
    ) -> Expression | FreeModuleElement:
        """Return a scalar or a vector value multiplied by an activity."""
        if not isinstance(value, Expression | FreeModuleElement | Number):
            error_msg = (
                f'{scope.owner} returns {law._get_name()} with the value {value!r} for the members of hyperedges '
                'that change during a run, but a free row of the hypergraph switches off only a symbolic value. Write '
                'the value as an expression, or keep the hyperedges fixed.'
            )
            raise ValidationError(error_msg)
        if isinstance(value, FreeModuleElement):
            return vector(SR(item) * activity for item in value)
        return SR(value) * activity

    @staticmethod
    def _get_masked(scope: KernelScope, law: BaseTerm) -> BaseTerm:
        """Return a law of a scope on a growing hypergraph that vanishes on free rows."""
        activity = next(
            (
                item
                for item, reference in scope.references.items()
                if reference.source is ReadKind.NEIGHBOR and reference.entry.name.endswith(f'.{ACTIVE}')
            ),
            None,
        )
        if activity is None:
            return law
        if isinstance(law, RateTerm | NoiseTerm):
            return BasePass._get_checked_law(
                BasePass._get_replaced(law, value=HyperedgeTables._get_scaled(scope, law, law.value, activity)),
            )
        if isinstance(law, JumpTerm):
            return BasePass._get_checked_law(
                BasePass._get_replaced(law, rate=HyperedgeTables._get_scaled(scope, law, law.rate, activity)),
            )
        if isinstance(law, UpdateTerm) and scope.hyperedge == HYPEREDGE_LAWS:
            return law
        error_msg = (
            f'{scope.owner} returns {law._get_name()} for the members of hyperedges that change during a run, where '
            'its free rows would write to a node. Write a rate, a noise, or a jump, or update the hyperedge member.'
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _get_neighborhoods(node: _Node, nodes: _Block) -> list[list[int]]:
        """Return every member of a group on the sites of a space and its neighbours."""
        space = nodes.node.space
        size = getattr(space, 'size_', None)
        if space is None or size is None or nodes.rows != size:
            error_msg = (
                f'{node.path} forms the neighbourhoods of {nodes.node.path}, which lives on {space!r}. Bind a '
                'group with one member per site of a lattice or node of a network.'
            )
            raise RoleError(error_msg)
        return [[site, *space._get_neighbors(site).tolist()] for site in range(size)]

    @staticmethod
    def _get_groups_of(node: _Node, nodes: _Block, kind: str, size: int) -> list[np.ndarray]:
        """Return the members of the groups of an interaction along groups."""
        if nodes.node.members is None:
            error_msg = f'{node.path} runs along groups of {nodes.node.path}, a single element. Bind a group.'
            raise RoleError(error_msg)
        if kind == 'neighborhood':
            found = HyperedgeTables._get_neighborhoods(node, nodes)
            sizes = sorted({len(group) for group in found})
            return [np.asarray([group for group in found if len(group) == size], dtype=np.intp) for size in sizes]
        size = 2 if kind == 'pairs' else size
        whole = nodes.rows // size * size
        groups = [np.arange(whole, dtype=np.intp).reshape(-1, size)]
        if kind == 'partition' and whole < nodes.rows:
            groups.append(np.arange(whole, nodes.rows, dtype=np.intp)[np.newaxis])
        return [group for group in groups if group.size]

    @staticmethod
    def _get_components(value: object) -> list[Expression]:
        """Return the symbols of a namespace entry."""
        if isinstance(value, FreeModuleElement):
            return [SR(item) for item in value]
        if isinstance(value, tuple):
            return [SR(component) for item in value for component in HyperedgeTables._get_components(item)]
        return [SR(value)]

    @staticmethod
    def _get_slots(scope: KernelScope) -> dict[Expression, list[Expression]]:
        """Return the focal and other member symbols that every member symbol stands for."""
        namespace = scope.namespace
        slots: dict[Expression, list[Expression]] = {}
        for name, value in vars(namespace.members).items():
            readers = [namespace.member, *namespace.others]
            columns = [HyperedgeTables._get_components(getattr(reader, name)) for reader in readers]
            for position, item in enumerate(HyperedgeTables._get_components(value)):
                slots[item] = [column[position] for column in columns]
        return slots

    @staticmethod
    def _get_around(
        scope: KernelScope,
        kind: ReadKind,
    ) -> tuple[dict[Expression, list[Expression]], dict[Expression, int]]:
        """Return the slots of a hyperedge around a member, by member symbol."""
        candidates = [
            scope.namespace,
            *(item for item in vars(scope.namespace).values() if isinstance(item, SimpleNamespace)),
        ]
        columns: dict[Expression, list[Expression]] = {}
        positions: dict[Expression, int] = {}
        for namespace in candidates:
            members, others = getattr(namespace, 'members', None), getattr(namespace, 'others', None)
            if not isinstance(members, SimpleNamespace) or not isinstance(others, tuple):
                continue
            for name, value in vars(members).items():
                found = [HyperedgeTables._get_components(getattr(other, name)) for other in others]
                for index, item in enumerate(HyperedgeTables._get_components(value)):
                    reference = scope.references.get(item)
                    if reference is None or reference.source is not kind:
                        continue
                    columns[item] = [column[index] for column in found]
                    positions.update({column[index]: position for position, column in enumerate(found)})
        return columns, positions

    @staticmethod
    def _get_expanded(reduction: _Reduction, slots: dict[Expression, list[Expression]]) -> Expression:
        """Return a reduction over the members of a hyperedge written out over slots."""
        if reduction.weights is not None or reduction.kind not in HYPEREDGE_REDUCTIONS:
            error_msg = (
                f'The reduction {reduction.call} over the members of a hyperedge has weights or the kind '
                f'{reduction.kind!r}. Reduce the members with total, mean, count, maximum, or minimum, without weights.'
            )
            raise ValidationError(error_msg)
        size = len(next(iter(slots.values())))
        mappings = [{item: columns[position] for item, columns in slots.items()} for position in range(size)]
        arguments = [SR(reduction.argument).subs(mapping) for mapping in mappings]
        conditions = [
            SR(1 if reduction.condition is None else reduction.condition).subs(mapping) for mapping in mappings
        ]
        if reduction.kind in {'max', 'min'}:
            if reduction.condition is not None:
                error_msg = f'The extremum {reduction.call} over the members of a hyperedge takes no condition.'
                raise ValidationError(error_msg)
            return maximum(*arguments) if reduction.kind == 'max' else minimum(*arguments)
        counted = sum((SR(where(condition, 1, 0)) for condition in conditions), SR(0))
        if reduction.kind == 'count':
            return counted
        selected = zip(arguments, conditions, strict=True)
        summed = sum((SR(where(condition, argument, 0)) for argument, condition in selected), SR(0))
        return summed if reduction.kind == 'sum' else summed / counted

    @staticmethod
    def _get_expansions(scope: KernelScope, expressions: list[Expression]) -> dict[Expression, Expression]:
        """Return every hyperedge member reduction in expressions with its expansion."""
        return HyperedgeTables._get_expansions_over(HyperedgeTables._get_slots(scope), expressions)

    @staticmethod
    def _get_expansions_over(
        slots: dict[Expression, list[Expression]],
        expressions: list[Expression],
    ) -> dict[Expression, Expression]:
        """Return every hyperedge member reduction with its expansion over given slots."""
        expansions: dict[Expression, Expression] = {}
        for expression in expressions:
            for reduction in _Reduction._get_all_in(expression):
                inner = HyperedgeTables._get_expansions_over(slots, [reduction.argument])
                over = reduction.over
                if (over is not None and over in slots) or (
                    over is None and set(SR(reduction.argument).variables()) & set(slots)
                ):
                    argument = SR(reduction.argument).subs(inner) if inner else reduction.argument
                    expansions[reduction.call] = HyperedgeTables._get_expanded(
                        replace(reduction, argument=argument),
                        slots,
                    )
                else:
                    expansions.update(inner)
        return expansions
