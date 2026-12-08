"""Rewrite the reductions of laws as symbols computed once each."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import RR, SR, Expression, I
from sage.modules.free_module_element import FreeModuleElement
from sage.symbolic.operators import add_vararg, mul_vararg

from ...components.laws import BaseLaw, EventLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from ...components.laws.utils import both, maximum
from ...components.laws.utils._cells import cell_operations_in
from ...components.laws.utils._contractions import contractions_in
from ...components.spaces import (
    BaseNeighborhood,
    CellComplexSpace,
    ContinuousSpace,
    LatticeSpace,
    Neighborhood,
    NetworkSpace,
)
from ...enums import VariableKind
from ...errors import PipelineError, RoleError, ValidationError
from ...types import Call, Indices
from .._enums import ReadKind
from .._utils import declarations_of, domain_of, symbol, symbols_of, vector
from ..problems import Entry
from ..problems._field_element import FieldElement
from ..problems._kernel_scope import KernelScope
from ..problems._law_kernel import LATTICE_BOUNDARIES
from ..problems._lowered_kernels import _BoundaryLaw
from ..problems._neighbor_search import NeighborSearch
from ..problems._neighborhood_kernel import NeighborhoodKernel, _PairRead
from ..problems._reduction_kernel import ReductionKernel, _Read
from ..problems._reference import Reference
from ..problems._topology_kernel import ACTIVE_THRESHOLD
from ._base import BaseLowering, BasePass
from ._cells import DEGREES, CellTables
from ._compilation import Compilation, _Block, _Declarations, _HyperedgeReduction, _NeighborReduction, _Reduction
from ._complex import LowerComplexPass
from ._hyperedges import HyperedgeTables
from ._observables import _HeldElement, _HeldReduction
from ._requests import MaskRequestsPass
from ._scopes import ScopesPass

PAIRWISE_KINDS = ('sum', 'mean', 'count', 'max', 'min')


class ReductionLowering(BaseLowering[list[tuple[KernelScope, list[BaseLaw]]], list[tuple[KernelScope, list[BaseLaw]]]]):
    """A lowering that rewrites the reductions of laws as symbols computed once each.

    A law may read a sum or a mean over a group, such as the mean phase of the oscillators that pulls every oscillator,
    or a sum over the neighbours of every site. `apply(laws)` replaces every such reduction by a symbol, collects the
    reductions without repeats, and gives each a hidden entry where its value is stored, so it is computed once per
    evaluation and read by every member. It serves the mean field of oscillators, the infected neighbours of a person,
    and the total demand of a market.

    Read more in the user guide, under Extend the library.

    Attributes:
        declarations_:
            The layout of the compilation, which the hidden entries extend.

        drawn_:
            The number of drawn values after the parameters.

        found_:
            The compiled reductions by key.

        by_symbol_:
            The compiled reductions by placeholder.

        readers_:
            The group or element that reads every placeholder, or `None`.

        neighbourhoods_:
            The compiled neighbourhood reductions by key.

        local_:
            The compiled neighbourhood reductions by placeholder.

        sequence_:
            The compiled reductions and neighbourhood reductions in the order they are evaluated.

        cells_:
            The degree and the cell complex of the value of every placeholder of the exterior calculus.

    See Also:
        ReductionsPass: The pass that runs this lowering.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.core.engine.compile._reduction_lowering import ReductionLowering
        >>> from skcomplex.systems.physics.synchronization import KuramotoSystem
        >>> compilation = PassCompiler().prepare(KuramotoSystem()).compilation_
        >>> len(ReductionLowering().prepare(compilation).apply(compilation.drawn).found_)
        3
    """

    declarations_: _Declarations
    drawn_: int
    found_: dict[tuple[object, ...], ReductionKernel]
    by_symbol_: dict[Expression, ReductionKernel]
    readers_: dict[Expression, str | None]
    neighbourhoods_: dict[tuple[object, ...], NeighborhoodKernel]
    local_: dict[Expression, NeighborhoodKernel]
    sequence_: list[ReductionKernel | NeighborhoodKernel]
    cells_: dict[Expression, tuple[int, CellComplexSpace]]

    def _prepare(self, context: Compilation | None) -> None:
        """Read the layout and the drawn values of the compilation.

        No reduction is collected yet.

        Args:
            context:
                The compilation.
        """
        super()._prepare(context)
        draws = self.compilation_.draws
        self.declarations_ = Compilation._get_required(self.compilation_.layout, 'layout')
        self.drawn_ = draws.size if draws else 0
        self.found_, self.by_symbol_, self.readers_ = {}, {}, {}
        self.neighbourhoods_, self.local_, self.sequence_ = {}, {}, []
        self.cells_ = {}

    def _apply(self, inputs: list[tuple[KernelScope, list[BaseLaw]]] | None) -> None:
        """Set the laws of every kernel scope with reductions replaced by placeholders.

        Every reduction is replaced by its placeholder.

        Args:
            inputs:
                The laws of every kernel scope, crossing laws included.

        Raises:
            PipelineError:
                No laws are passed.
        """
        if inputs is None:
            error_msg = 'The reductions are rewritten in the laws of every component. Pass them to `apply`.'
            raise PipelineError(error_msg)
        self.lowered_ = [(scope, [self._lower_law(law, scope) for law in laws]) for scope, laws in inputs]

    @property
    def parameters_(self) -> int:
        """Size of the parameter vector and the drawn values.

        It is where the hidden entries of the reductions start.
        """
        return self.declarations_.ends[False] + self.drawn_

    @property
    def extent_(self) -> int:
        """Size of the extended parameter vector."""
        return max((item.entry.start + item.entry.size for item in self.sequence_), default=self.parameters_)

    def _lower_law(self, law: BaseLaw, scope: KernelScope) -> BaseLaw:
        """Return a law with every reduction replaced by its placeholder.

        The reductions are those in its values, its guard, and its reset.
        """
        if isinstance(law, EventLaw):
            reset = {
                target: value if BaseLaw._is_function(value) else self._lower(SR(value), scope)
                for target, value in (law.reset or {}).items()
            }
            guard = law.guard if BaseLaw._is_function(law.guard) else self._lower(SR(law.guard), scope)
            return BasePass._get_replaced(law, guard=guard, reset=reset if law.reset is not None else None)
        if isinstance(law, JumpLaw):
            return JumpLaw(
                self._lower(law.rate, scope),
                law.changes,
                request=law.request,
                request_params=law.request_params,
            )
        if not isinstance(law, RateLaw | NoiseLaw | UpdateLaw | _BoundaryLaw):
            return law
        value = law.value
        if isinstance(value, Call):
            arguments = None if value.arguments is None else tuple(self._lower(item, scope) for item in value.arguments)
            value = replace(value, arguments=arguments)
        else:
            value = self._lower(value, scope)
        return BasePass._get_replaced(law, value=value)

    def _lower(self, value: object, scope: KernelScope) -> object:
        """Return a law value with every reduction replaced by its placeholder.

        Kernels read the placeholder.
        """
        if isinstance(value, FreeModuleElement):
            return vector(self._lower(item, scope) for item in value)
        if not isinstance(value, Expression):
            return value
        found = _Reduction._get_all_in(value)
        local = _NeighborReduction._get_all_in(value)
        around = _HyperedgeReduction._get_all_in(value)
        contracted = contractions_in(value)
        cells = cell_operations_in(value)
        if not found and not local and not around and not contracted and not cells:
            return value
        placeholders = {call: self._get_contraction(call, scope) for call in contracted}
        placeholders.update({call: self._get_cell_operation(call, scope) for call in cells})
        placeholders.update({item.call: self._get_placeholder(item, scope) for item in found})
        placeholders.update({item.call: self._get_neighborhood(item, scope) for item in local})
        placeholders.update({item.call: self._get_hyperedges(item, scope) for item in around})
        lowered: Expression = value
        for call in sorted(placeholders, key=lambda item: -len(str(item))):
            lowered = lowered.subs({call: placeholders[call]})
        return LowerComplexPass._get_modulus_form(lowered)

    def _get_group_of(self, item: Expression, scope: KernelScope) -> str | None:
        """Return the group, element set, or element a reduction symbol stands for.

        The symbol stands for its members. A parameter per member of an interaction stands for the members of the group
        its role binds.
        """
        if item in scope.sets:
            return scope.sets[item].label
        if item in self.by_symbol_ or item in self.local_:
            return self.readers_[item]
        reference = self._get_reference_of(item, scope)
        if reference is None or reference.source not in {ReadKind.MEMBER, ReadKind.OTHER}:
            return None
        owner = self._get_owner(reference.entry)
        return owner if owner in self.declarations_.blocks else None

    def _get_owner(self, entry: Entry) -> str:
        """Return the path of the element or group whose members a value has.

        A parameter per member of an interaction has the members of the group its role binds, such as the stimulus of
        every site of a lattice or the weight of every link of a network.
        """
        owner, _, variable = entry.name.rpartition('.')
        block = self.declarations_.blocks.get(owner)
        group = ScopesPass._get_group_of(block, variable) if block is not None and block.node.interaction else None
        return owner if group is None else group

    def _get_group(self, reduction: _Reduction, scope: KernelScope, symbols: set[Expression]) -> str | None:
        """Return the one group a reduction reduces over.

        It first checks that it reads no second group.
        """
        groups = {group for item in symbols if (group := self._get_group_of(item, scope)) is not None}
        over = None
        if reduction.over is not None:
            over = self._get_group_of(reduction.over, scope)
            reference = self._get_reference_of(reduction.over, scope)
            if over is None and reference is not None:
                over = reference.entry.name.rpartition('.')[0]
            if over is not None:
                groups.add(over)
        if len(groups) > 1:
            names = ' and '.join(sorted(groups))
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads the groups {names}. A reduction reduces over '
                'one group, so write one reduction per group.'
            )
            raise RoleError(error_msg)
        if groups:
            return next(iter(groups))
        if scope.group is not None:
            return scope.group
        return next((item.label for item in scope.sets.values()), None)

    def _read(self, item: Expression, scope: KernelScope, group: str | None) -> _Read:
        """Return how the reduction pass reads one symbol of a reduction."""
        if item in scope.sets:
            references = scope.sets[item].references
            indices = np.asarray([reference.entry.start + reference.column for reference in references], dtype=np.intp)
            return _Read(references[0].is_state, indices)
        if item in self.by_symbol_:
            nested = self.by_symbol_[item]
            if nested.weights is None:
                return _Read(False, nested.entry.start, nested.entry)
            if self.readers_[item] != group:
                error_msg = (
                    f'A reduction of {scope.owner} over {group} reads the weighted reduction {nested.symbol} of the '
                    f'members of {self.readers_[item]}. Read a weighted reduction inside reductions over its readers.'
                )
                raise ValidationError(error_msg)
            return _Read(False, (nested.entry.start + np.arange(nested.entry.size)).astype(np.intp), nested.entry)
        if item in self.local_:
            local = self.local_[item]
            if local.group != group:
                error_msg = (
                    f'A reduction of {scope.owner} over {group} reads the neighbourhood reduction {local.symbol} of '
                    f'the members of {local.group}. Read a neighbourhood reduction inside reductions over its members.'
                )
                raise ValidationError(error_msg)
            return _Read(False, (local.entry.start + np.arange(local.entry.size)).astype(np.intp), local.entry)
        reference = self._get_reference_of(item, scope)
        if reference is None or reference.source not in {ReadKind.MEMBER, ReadKind.SINGLE, ReadKind.OTHER}:
            error_msg = (
                f'A reduction of {scope.owner} reads {item}, which is not a state or parameter of an element, a group '
                'member, or another reduction. Reductions read the values that the law reaches through `s`.'
            )
            raise ValidationError(error_msg)
        entry = reference.entry
        if reference.source in {ReadKind.MEMBER, ReadKind.OTHER} and entry.members is not None:
            indices = entry.start + np.arange(entry.rows) * entry.columns + reference.column
            return _Read(reference.is_state, indices.astype(np.intp), entry, reference.column, entry.columns)
        return _Read(reference.is_state, entry.start + reference.column, entry, reference.column)

    def _get_members(self, group: str | None, scope: KernelScope) -> tuple[int, Entry | None]:
        """Return the size of a group and an entry that gives its size.

        It is `None` for an element set.
        """
        if group is None:
            return 1, None
        block = self.declarations_.blocks.get(group)
        if block is not None:
            entry = next(iter(block.entries.values()), None)
            return block.rows, entry
        references = next(item.references for item in scope.sets.values() if item.label == group)
        return len(references), None

    def _get_weights(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        group: str | None,
        size: int,
    ) -> scipy.sparse.csr_array | _Read | None:
        """Return the weights of a reduction as a CSR array or a shaped parameter read.

        The shape is checked.
        """
        if reduction.weights is None:
            return None
        readers = len(next(iter(scope.sets.values())).references) if scope.sets else scope.rows
        weights = reduction.weights
        if isinstance(weights, Expression):
            return self._get_weights_read(reduction, scope, weights, (readers, size))
        if not isinstance(weights, scipy.sparse.sparray | scipy.sparse.spmatrix):
            weights = np.asarray(weights, dtype=float)
            if weights.ndim == 1 and len(weights) == size:
                weights = np.broadcast_to(weights, (readers, size))
        shape = tuple(weights.shape)
        if shape != (readers, size):
            error_msg = (
                f'The weights of the reduction {reduction.call} of {scope.owner} over {group or "no group"} have the '
                f'shape {shape}, but the reduction needs the shape {(readers, size)}, one row per reading member and '
                'one column per reduced member.'
            )
            raise ValidationError(error_msg)
        return scipy.sparse.csr_array(weights, dtype=float)

    def _get_weights_read(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        weights: Expression,
        shape: tuple[int, int],
    ) -> _Read:
        """Return the read of the shaped parameter a reduction takes as weights.

        It first checks its shape.
        """
        reference = self._get_reference_of(weights, scope)
        entry = reference.entry if reference is not None else None
        if entry is None or entry.shape != shape:
            given = 'not a shaped parameter' if entry is None else f'of the shape {entry.shape}'
            error_msg = (
                f'The weights {weights} of the reduction {reduction.call} of {scope.owner} are {given}, but the '
                f'reduction needs a shaped parameter of the shape {shape}, one row per reading member and one column '
                'per reduced member.'
            )
            raise ValidationError(error_msg)
        indices = (entry.start + np.arange(entry.size)).astype(np.intp)
        return _Read(reference.is_state if reference is not None else False, indices, entry)

    @staticmethod
    def _get_held_reduction(
        reduction: _Reduction,
        agents: Mapping[Expression, tuple[str, str]],
        time: Expression,
        owner: str,
    ) -> _HeldReduction | None:
        """Return the held reduction of a reduction of agents.

        It is `None` for a reduction of elements.

        Args:
            reduction:
                The reduction a law reads.

            agents:
                The path of the agent group and the variable of every symbol of agents.

            time:
                The time symbol.

            owner:
                The path of the component whose law reads the reduction.

        Returns:
            held:
                The held reduction, or `None`.

        Raises:
            RoleError:
                The reduction reads the agents of more than one group.

            ValidationError:
                The reduction has weights, or reads a symbol that is not a variable of the agents.
        """
        expressions = [SR(reduction.argument), *([SR(reduction.condition)] if reduction.condition is not None else [])]
        symbols = symbols_of(expressions) - {time}
        read = symbols | ({reduction.over} if reduction.over is not None else set())
        groups = {agents[item][0] for item in read if item in agents}
        if not groups:
            return None
        if len(groups) > 1:
            error_msg = (
                f'The reduction {reduction.call} of {owner} reads the agents of {" and ".join(sorted(groups))}. A '
                'reduction reduces over one group, so write one reduction per group.'
            )
            raise RoleError(error_msg)
        group = next(iter(groups))
        others = sorted(str(item) for item in symbols if item not in agents or agents[item][0] != group)
        if reduction.weights is not None or others:
            error_msg = (
                f'The reduction {reduction.call} of {owner} reduces the agents of {group}, which a co-simulation '
                'computes at its synchronisation points from the scalar states and parameters of the agents alone, '
                f'without weights{", but it reads " + ", ".join(others) if others else ""}. Reduce an expression of '
                'the agents.'
            )
            raise ValidationError(error_msg)
        ordered = tuple(sorted((item for item in symbols if agents[item][1]), key=str))
        return _HeldReduction(
            group,
            reduction.kind,
            tuple(agents[item][1] for item in ordered),
            ordered,
            SR(reduction.argument),
            None if reduction.condition is None else SR(reduction.condition),
        )

    def _get_held(self, reduction: _Reduction, scope: KernelScope) -> Expression | None:
        """Return the state of the element that holds a reduction of agents.

        It is `None` for a reduction of elements.
        """
        held = self._get_held_reduction(reduction, self.declarations_.agents, self.declarations_.time, scope.owner)
        if held is None:
            return None
        block = next(
            (
                block
                for block in self.declarations_.blocks.values()
                if isinstance(block.node.component, _HeldElement)
                and block.node.component.reduction is not None
                and block.node.component.reduction.key == held.key
            ),
            None,
        )
        if block is None:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reduces the agents of {held.group}, which only a '
                'co-simulation computes, at its synchronisation points. Compile the system with `PassCompiler`.'
            )
            raise ValidationError(error_msg)
        value = block.symbols['value']
        if not isinstance(value, Expression):
            error_msg = f'The reduction {reduction.call} of {scope.owner} reads a vector of agents, not one value.'
            raise ValidationError(error_msg)
        self._add_reference(scope, value, Reference(block.entries['value'], True, 0, ReadKind.SINGLE))
        return value

    def _get_placeholder(self, reduction: _Reduction, scope: KernelScope) -> Expression:
        """Return the placeholder of a reduction.

        It is the state that holds a reduction of agents, or its complex parts.
        """
        held = self._get_held(reduction, scope)
        if held is not None:
            return held
        if not SR(reduction.argument).has(I):
            return self._get_compiled(reduction, scope)
        if reduction.kind not in {'sum', 'mean'}:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reduces a complex expression, which only total and '
                'mean reduce. Reduce its real or imaginary part.'
            )
            raise ValidationError(error_msg)
        argument = SR(reduction.argument)
        real = self._get_compiled(replace(reduction, argument=argument.real_part()), scope)
        imaginary = self._get_compiled(replace(reduction, argument=argument.imag_part()), scope)
        return real + I * imaginary

    def _get_reduced_group(self, reduction: _Reduction, scope: KernelScope, others: set[Expression]) -> str:
        """Return the one group whose members the `other` symbols of a reduction stand for."""
        groups = {self._get_owner_of(item, scope) for item in others}
        if reduction.over is not None:
            groups.add(self._get_group_of(reduction.over, scope) or self._get_owner_of(reduction.over, scope))
        if len(groups) != 1 or None in groups:
            names = ' and '.join(sorted(group or 'no group' for group in groups))
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads the other members of {names}. A reduction '
                'reads the other members of the one group it reduces over.'
            )
            raise RoleError(error_msg)
        return str(next(iter(groups)))

    def _get_owner_of(self, item: Expression, scope: KernelScope) -> str | None:
        """Return the path of the element or group a symbol of a scope reads.

        It is `None` for an unknown symbol.
        """
        reference = self._get_reference_of(item, scope)
        return None if reference is None else self._get_owner(reference.entry)

    def _reads_reader(self, item: Expression, scope: KernelScope) -> bool:
        """Check whether a symbol of a reduction holds one value per reading member.

        The reading member is a member of a group.
        """
        if item in self.local_ or item in self.by_symbol_:
            return self.readers_[item] is not None
        reference = self._get_reference_of(item, scope)
        return reference is not None and reference.source is ReadKind.MEMBER

    def _get_pairwise_read(self, item: Expression, scope: KernelScope, readers: str | None) -> _PairRead:
        """Return how a reduction that reads `other` reads one symbol.

        It reads it shared, of the reader, or of the other member.
        """
        if item in self.local_ or (item in self.by_symbol_ and self.readers_[item] is not None):
            return _PairRead(self._read(item, scope, readers), 'reader')
        if item in self.by_symbol_:
            return _PairRead(self._read(item, scope, None), 'shared')
        reference = self._get_reference_of(item, scope)
        if reference is not None and reference.source is ReadKind.SINGLE:
            return _PairRead(
                _Read(reference.is_state, reference.index, reference.entry, reference.column),
                'shared',
            )
        owner = self._get_owner_of(item, scope)
        sides = {ReadKind.OTHER: 'other', ReadKind.MEMBER: 'reader'}
        side = sides.get(reference.source) if reference is not None else None
        if reference is None or side is None or (side == 'reader' and owner != readers):
            error_msg = (
                f'A reduction of {scope.owner} reads {item}, which is not a state or parameter of an element, of the '
                f'reading member of {readers or "no group"}, or of the other member. Reductions read the values that '
                'the law reaches through `s` and `s.other`.'
            )
            raise ValidationError(error_msg)
        entry = reference.entry
        indices = (entry.start + np.arange(entry.rows) * entry.columns + reference.column).astype(np.intp)
        return _PairRead(_Read(reference.is_state, indices, entry, reference.column, entry.columns), side)

    def _get_weighted_pairwise_form(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        argument: Expression,
        selected: Expression,
        condition: Expression | None,
    ) -> tuple[str, Expression, Expression]:
        """Return the kind, argument, and weight of every pair of a weighted reduction.

        The reduction is weighted by a shaped parameter.
        """
        weights = reduction.weights
        if (
            not isinstance(weights, Expression)
            or reduction.kind not in {'sum', 'mean'}
            or (reduction.kind == 'mean' and condition is not None)
        ):
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads `other` with weights, which only a sum, or a '
                'mean that selects no members, reads from a shaped parameter. Give the weights as a shaped parameter, '
                'or write the term so that it factors into a part of the member and a part of the other member.'
            )
            raise ValidationError(error_msg)
        return reduction.kind, argument, selected * weights

    def _get_pair_weights_read(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        group: str,
    ) -> dict[Expression, _PairRead]:
        """Return the read of the shaped parameter that weights the pairs of a reduction.

        It is no read without one.
        """
        weights = reduction.weights
        if not isinstance(weights, Expression):
            return {}
        readers = self.declarations_.blocks[scope.group].rows if scope.group is not None else 1
        read = self._get_weights_read(reduction, scope, weights, (readers, self.declarations_.blocks[group].rows))
        return {weights: _PairRead(read, 'pair')}

    def _get_pairwise_form(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        argument: Expression,
        condition: Expression | None,
    ) -> tuple[str, Expression, Expression]:
        """Return the kind, argument, and weight of every pair of a reduction.

        The reduction reads `other`.
        """
        if reduction.kind not in PAIRWISE_KINDS:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads `other`, which the reductions '
                f'{", ".join(PAIRWISE_KINDS)} read. Write it as one of them.'
            )
            raise ValidationError(error_msg)
        selected = SR(1) if condition is None else SR(condition)
        if reduction.weights is not None:
            return self._get_weighted_pairwise_form(reduction, scope, argument, selected, condition)
        if reduction.kind == 'count':
            return 'sum', selected, SR(1)
        if reduction.kind == 'mean' and condition is not None:
            return 'normalized-mean', argument, selected
        if reduction.kind in {'max', 'min'} and condition is not None:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads `other` and selects members, which the largest '
                'and smallest values of pairs do not. Select the members inside the argument instead.'
            )
            raise ValidationError(error_msg)
        return reduction.kind, argument, selected

    def _get_pairwise(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        argument: Expression,
        condition: Expression | None,
        others: set[Expression],
    ) -> Expression:
        """Return the placeholder of a reduction that reads `other`.

        It holds one value per reading member over every member. The symbols of `other` stand for the reduced member and
        the other symbols of the reading group for the reading member, so the reduction runs over every pair of a
        reading member and a member of the reduced group.
        """
        group = self._get_reduced_group(reduction, scope, others)
        if group in self.declarations_.capacity:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} reads `other` over the variable group {group}, whose '
                'members come and go. Reduce over a group of fixed members.'
            )
            raise ValidationError(error_msg)
        kind, argument, weight = self._get_pairwise_form(reduction, scope, argument, condition)
        weighted = self._get_pair_weights_read(reduction, scope, group)
        symbols = symbols_of([argument, weight]) - {self.declarations_.time, *weighted}
        readers = scope.group
        rows = self.declarations_.blocks[readers].rows if readers is not None else 1
        size = self.declarations_.blocks[group].rows
        key = ('pairwise', kind, str(argument), str(weight), group, readers)
        if key not in self.neighbourhoods_:
            indptr = (np.arange(rows + 1) * size).astype(np.intp)
            search = NeighborSearch(indptr=indptr, indices=np.tile(np.arange(size, dtype=np.intp), rows)).prepare()
            reads = {
                item: self._get_pairwise_read(item, scope, readers) for item in sorted(symbols, key=str)
            } | weighted
            index = len(self.neighbourhoods_)
            shape, members = ((rows,), rows) if readers is not None else ((), None)
            entry = Entry(f'__neighbours_{index}', self.extent_, shape, RR, members)
            compiled = NeighborhoodKernel(
                symbol(f'_neighbours_{index}'),
                kind,
                argument,
                weight,
                entry,
                group=readers or group,
                search=search,
                reads=reads,
                time=self.declarations_.time,
            ).prepare()
            self.neighbourhoods_[key] = compiled
            self.sequence_.append(compiled)
            self.local_[compiled.symbol] = compiled
            self.readers_[compiled.symbol] = readers
        compiled = self.neighbourhoods_[key]
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, 0, ReadKind.REDUCED))
        return compiled.symbol

    def _get_separated(
        self,
        reduction: _Reduction,
        scope: KernelScope,
        argument: Expression,
        others: set[Expression],
    ) -> Expression | None:
        """Return a sum or mean over pairs whose terms factor, else `None`.

        The terms factor into a reader part and an other part. A sum or mean over the other members `j` of `sum_k a_k(i)
        b_k(j)`, weighted by `W_ij` or not, is `sum_k a_k(i)` times the weighted sum or mean of `b_k(j)`, so it runs as
        one reduction per `b_k` over the members, at a cost linear in their number instead of one value per pair. With
        at least as many factors `b_k` as members, the pairs cost less, and it returns `None`.
        """
        if reduction.kind not in {'sum', 'mean'}:
            return None
        expanded = argument.expand()
        terms = expanded.operands() if expanded.operator() is add_vararg else [expanded]
        parts: dict[str, tuple[Expression, Expression]] = {}
        for term in terms:
            factors = term.operands() if term.operator() is mul_vararg else [term]
            reader, other = SR(1), SR(1)
            for factor in factors:
                symbols = symbols_of([factor]) - {self.declarations_.time}
                if not symbols & others:
                    reader = reader * factor
                elif any(self._reads_reader(item, scope) for item in symbols - others):
                    return None
                else:
                    other = other * factor
            key = str(other)
            total = parts.get(key, (other, SR(0)))[1]
            parts[key] = (other, total + reader)
        if len(parts) >= self.declarations_.blocks[self._get_reduced_group(reduction, scope, others)].rows:
            return None
        reduced = [
            reader * self._get_compiled(replace(reduction, argument=other), scope) for other, reader in parts.values()
        ]
        return SR(sum(reduced, SR(0)))

    def _get_compiled(self, reduction: _Reduction, scope: KernelScope) -> Expression:
        """Return the placeholder of a reduction of a real expression.

        It is compiled the first time it is found.
        """
        argument = SR(self._lower(reduction.argument, scope))
        condition = None if reduction.condition is None else SR(self._lower(reduction.condition, scope))
        symbols = symbols_of([argument, *([condition] if condition is not None else [])]) - {self.declarations_.time}
        others = {
            item
            for item in symbols
            if (reference := self._get_reference_of(item, scope)) is not None and reference.source is ReadKind.OTHER
        }
        if any(self._reads_reader(item, scope) for item in symbols - others) and others:
            separated = self._get_separated(reduction, scope, argument, others) if condition is None else None
            if separated is not None:
                return separated
            return self._get_pairwise(reduction, scope, argument, condition, others)
        group = self._get_group(reduction, scope, symbols)
        activity = MaskRequestsPass._get_activity_symbol(scope, group) if group in self.declarations_.capacity else None
        if activity is not None:
            present = SR(activity) > ACTIVE_THRESHOLD
            condition = present if condition is None else both(condition, present)
            symbols.add(activity)
        size, members = self._get_members(group, scope)
        weights = self._get_weights(reduction, scope, group, size)
        canonical = {item: scope.sets[item].canonical for item in symbols if item in scope.sets}
        argument_key = argument.subs(canonical) if canonical else argument
        condition_key = condition.subs(canonical) if canonical and condition is not None else condition
        key = (reduction.kind, str(argument_key), str(condition_key), str(reduction.call.operands()[2]), group)
        if key not in self.found_:
            index = len(self.found_)
            readers = weights.shape[0] if weights is not None else None
            shape = (readers,) if readers is not None else ()
            members_of = readers if readers is not None and not scope.sets else None
            entry = Entry(f'__reduced_{index}', self.extent_, shape, RR, members_of)
            placeholder = symbol(f'_reduced_{index}')
            reads = {canonical.get(item, item): self._read(item, scope, group) for item in sorted(symbols, key=str)}
            compiled = ReductionKernel(
                placeholder,
                reduction.kind,
                argument_key,
                condition_key,
                weights,
                entry=entry,
                size=size,
                group=group,
                reads=reads,
                time=self.declarations_.time,
                members=members,
                function=reduction.function,
            ).prepare()
            self.found_[key] = compiled
            self.sequence_.append(compiled)
            self.by_symbol_[placeholder] = compiled
            reading = scope.group or next((item.label for item in scope.sets.values()), None)
            self.readers_[placeholder] = reading if weights is not None else None
        compiled = self.found_[key]
        column = scope.set_index if compiled.weights is not None and scope.sets else 0
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, column, ReadKind.REDUCED))
        return compiled.symbol

    def _get_tensor_entry(self, call: Expression, scope: KernelScope) -> tuple[Reference, Entry]:
        """Return the reference and the entry of the tensor of a contraction.

        It first checks its order and readers.
        """
        tensor, *factors = call.operands()
        reference = self._get_reference_of(tensor, scope)
        block = self.declarations_.blocks.get(scope.group) if scope.group is not None else None
        rows = block.rows if block is not None else None
        entry = reference.entry if reference is not None else None
        if entry is None or len(entry.shape) != len(factors) + 1 or entry.shape[0] != rows:
            given = 'not a shaped parameter' if entry is None else f'of the shape {entry.shape}'
            error_msg = (
                f'The tensor {tensor} of the contraction {call} of {scope.owner} is {given}, but the contraction needs '
                f'a shaped parameter of order {len(factors) + 1} whose first index runs over the {rows or "no"} '
                'members of the reading group. Give it one row per member of the group its role binds.'
            )
            raise ValidationError(error_msg)
        return cast(Reference, reference), entry

    def _get_axis_reads(
        self,
        factor: Expression,
        axis: int,
        sizes: tuple[int, ...],
        scope: KernelScope,
    ) -> tuple[Expression, dict[Expression, _Read]]:
        """Return the expression of one index of a contraction, with its reads.

        The contraction runs over the product of its indices. Every symbol of one member reads its value at the member
        of the index `axis` of every combination of members.
        """
        symbols = sorted(symbols_of([factor]) - {self.declarations_.time}, key=str)
        group = self._get_group(_Reduction(factor, 'sum', factor, None, None, None), scope, set(symbols))
        if group is not None and group in self.declarations_.capacity:
            error_msg = (
                f'A contraction of {scope.owner} reads the variable group {group}, whose members come and go. '
                'Contract over a group of fixed members.'
            )
            raise ValidationError(error_msg)
        renamed: dict[Expression, Expression] = {}
        reads: dict[Expression, _Read] = {}
        for item in symbols:
            read = self._read(item, scope, group)
            if read.per_member and len(cast(Indices, read.index)) != sizes[axis]:
                error_msg = (
                    f'The expression {factor} of index {axis + 1} of a contraction of {scope.owner} reads '
                    f'{len(cast(Indices, read.index))} members, but the tensor has {sizes[axis]} along that index.'
                )
                raise ValidationError(error_msg)
            name = symbol(f'_contracted_{axis}_{item}')
            renamed[item] = name
            if not read.per_member:
                reads[name] = read
                continue
            shape = [1] * len(sizes)
            shape[axis] = sizes[axis]
            index = np.broadcast_to(np.asarray(read.index, dtype=np.intp).reshape(shape), sizes).ravel()
            reads[name] = _Read(read.is_state, np.ascontiguousarray(index))
        return SR(factor).subs(renamed), reads

    def _get_contraction(self, call: Expression, scope: KernelScope) -> Expression:
        """Return the placeholder of a contraction.

        It is a sum over every combination of members weighted by the tensor.
        """
        reference, entry = self._get_tensor_entry(call, scope)
        key = ('contraction', str(call), scope.group)
        if key not in self.found_:
            factors = [SR(self._lower(item, scope)) for item in call.operands()[1:]]
            rows, sizes = entry.shape[0], tuple(entry.shape[1:])
            argument, reads = SR(1), dict[Expression, _Read]()
            for axis, factor in enumerate(factors):
                expression, axis_reads = self._get_axis_reads(factor, axis, sizes, scope)
                argument, reads = argument * expression, reads | axis_reads
            size = math.prod(sizes)
            matrix = replace(entry, shape=(rows, size))
            weights = _Read(reference.is_state, (entry.start + np.arange(entry.size)).astype(np.intp), matrix)
            index = len(self.found_)
            placeholder = symbol(f'_reduced_{index}')
            compiled = ReductionKernel(
                placeholder,
                'sum',
                argument,
                None,
                weights,
                entry=Entry(f'__reduced_{index}', self.extent_, (rows,), RR, rows),
                size=size,
                group=scope.group,
                reads=reads,
                time=self.declarations_.time,
            ).prepare()
            self.found_[key] = compiled
            self.sequence_.append(compiled)
            self.by_symbol_[placeholder] = compiled
            self.readers_[placeholder] = scope.group
        compiled = self.found_[key]
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, 0, ReadKind.REDUCED))
        return compiled.symbol

    def _get_neighbor_group(
        self,
        reduction: _NeighborReduction | _HyperedgeReduction,
        scope: KernelScope,
        symbols: set[Expression],
    ) -> str:
        """Return the group whose members read a neighbourhood reduction.

        Its members are each other's neighbours.
        """
        groups = set()
        for item in symbols:
            reference = self._get_reference_of(item, scope)
            if item in self.local_:
                groups.add(self.local_[item].group)
            elif item in self.by_symbol_ and self.readers_[item] is not None:
                groups.add(str(self.readers_[item]))
            elif reference is not None and reference.source in {ReadKind.MEMBER, ReadKind.OTHER}:
                groups.add(self._get_owner(reference.entry))
        groups = {
            group for group in groups if group in self.declarations_.groups and not self._get_on_edges(group)
        } or ({scope.group} if scope.group is not None else set())
        if len(groups) != 1:
            names = ' and '.join(sorted(groups)) or 'no group'
            error_msg = (
                f'The neighbourhood reduction {reduction.call} of {scope.owner} reads {names}. A neighbourhood '
                "reduction runs over the members of one group, which are each other's neighbours."
            )
            raise RoleError(error_msg)
        return next(iter(groups))

    def _get_on_edges(self, group: str) -> bool:
        """Check whether a group lives on the edges of a network."""
        return self.declarations_.blocks[group].node.get_placement() == 'edges'

    def _get_edge_read(self, reference: Reference, scope: KernelScope, group: str, over: object) -> _PairRead:
        """Return how a neighbourhood reduction reads a state of its edge group.

        The edge group is that of its layer, and it reads it per pair of neighbours.
        """
        entry = reference.entry
        edges = self.declarations_.blocks[entry.name.rpartition('.')[0]]
        nodes = self.declarations_.blocks[group]
        layer = over._get_setting('layer') if isinstance(over, Neighborhood) and over.kind == 'adjacency' else None
        same = (
            isinstance(over, Neighborhood)
            and over.kind == 'adjacency'
            and ScopesPass._get_group_space(
                edges,
            )
            is ScopesPass._get_group_space(
                nodes,
            )
        )
        if not same or edges.node.get_layer() != layer:
            error_msg = (
                f'A neighbourhood reduction of {scope.owner} over {over!r} reads {entry.name} of the edge group '
                f'{edges.node.path}, which lives on other edges. Reduce over the layer of the edge group.'
            )
            raise RoleError(error_msg)
        indices = (entry.start + np.arange(entry.rows) * entry.columns + reference.column).astype(np.intp)
        return _PairRead(_Read(reference.is_state, indices, entry, reference.column, entry.columns), 'edge')

    def _get_pair_read(
        self,
        item: Expression,
        scope: KernelScope,
        group: str,
        search: object,
        over: object = None,
    ) -> _PairRead:
        """Return how a neighbourhood reduction reads one symbol.

        It reads it shared, of the reading member, or of the neighbour.
        """
        reference = self._get_reference_of(item, scope)
        if item in self.local_ or (item in self.by_symbol_ and self.readers_[item] is not None):
            return _PairRead(self._read(item, scope, group), 'reader')
        if item in self.by_symbol_:
            return _PairRead(self._read(item, scope, None), 'shared')
        if reference is None or reference.source not in {ReadKind.MEMBER, ReadKind.SINGLE, ReadKind.OTHER}:
            error_msg = (
                f'A neighbourhood reduction of {scope.owner} reads {item}, which is not a state or parameter of a '
                'member, of its neighbour, or of an element. Neighbourhood reductions read the values that the law '
                'reaches through `s` and `s.other`.'
            )
            raise ValidationError(error_msg)
        if reference.source is ReadKind.SINGLE:
            read = _Read(reference.is_state, reference.index, reference.entry, reference.column)
            return _PairRead(read, 'shared')
        entry = reference.entry
        owner = self._get_owner(entry)
        if owner != group and owner in self.declarations_.blocks and self._get_on_edges(owner):
            return self._get_edge_read(reference, scope, group, over)
        if owner != group:
            error_msg = (
                f'A neighbourhood reduction of {scope.owner} over the members of {group} reads {item} of another '
                'group. Read the other group through a reduction over its members.'
            )
            raise RoleError(error_msg)
        indices = (entry.start + np.arange(entry.rows) * entry.columns + reference.column).astype(np.intp)
        read = _Read(reference.is_state, indices, entry, reference.column, entry.columns)
        if reference.source is ReadKind.MEMBER:
            return _PairRead(read, 'reader')
        image, axis = self._get_image(search, entry)
        sites, fill = self._get_own_edges(reference, group, over)
        return _PairRead(read, 'other', image, axis=axis, sites=sites, fill=fill)

    def _get_own_edges(self, reference: Reference, group: str, over: object) -> tuple[Indices | None, float]:
        """Return the site every pair reads and the value beyond fixed edges.

        They are those of a state with edges of its own.

        A lattice whose boundary gives the edges of each state, such as `{'u': ('fixed', 0.5)}`, finds its neighbours
        across periodic edges, so a state with fixed or reflecting edges reads its own sites instead. The sites are
        `None` for a state with periodic edges or a group on another space.
        """
        block = self.declarations_.blocks[group]
        place, space = block.node.component, block.node.space
        if not isinstance(place, FieldElement) or not isinstance(space, LatticeSpace):
            return None, 0.0
        if not isinstance(space.boundary, Mapping) or not isinstance(over, BaseNeighborhood):
            return None, 0.0
        kind, value = place._get_boundary(reference.entry.name.rpartition('.')[2], reference.column)
        if kind == 'periodic':
            return None, 0.0
        if not isinstance(value, float):
            error_msg = (
                f'A neighbourhood reduction of {group} reads {reference.entry.name} beyond fixed edges, whose value '
                'is a function of the position. Give the edges a number.'
            )
            raise ValidationError(error_msg)
        table = space._copy_with_edges(LATTICE_BOUNDARIES[kind], value)._get_index_table(over)
        return np.ravel(table).astype(np.intp), value

    def _get_cell_place(self, item: Expression, scope: KernelScope) -> tuple[int, CellComplexSpace] | None:
        """Return the degree and the cell complex of a symbol.

        It is `None` for a value shared by every cell.
        """
        if item in self.cells_:
            return self.cells_[item]
        reference = self._get_reference_of(item, scope)
        if reference is None or reference.source is ReadKind.SINGLE:
            return None
        block = self.declarations_.blocks.get(reference.entry.name.rpartition('.')[0])
        space = block.node.space if block is not None else None
        part = block.node.get_placement() if block is not None else None
        if not isinstance(space, CellComplexSpace) or part not in DEGREES:
            error_msg = (
                f'A law of {scope.owner} applies the exterior calculus to {item}, which lives on no part of a cell '
                'complex. Place its group on the sites, edges, or hyperedges of a `CellComplexSpace`.'
            )
            raise ValidationError(error_msg)
        return DEGREES[part], space

    def _get_cell_argument(self, argument: Expression, scope: KernelScope) -> tuple[int, CellComplexSpace]:
        """Return the one degree and cell complex of an exterior calculus argument.

        They are those of the symbols of the argument.
        """
        symbols = symbols_of([argument]) - {self.declarations_.time}
        places = {place for place in (self._get_cell_place(item, scope) for item in symbols) if place is not None}
        if len({(degree, id(space)) for degree, space in places}) != 1:
            error_msg = (
                f'A law of {scope.owner} applies the exterior calculus to {argument}, which needs the states of cells '
                f'of one degree of one complex, but it reads {len(places)}.'
            )
            raise ValidationError(error_msg)
        return next(iter(places))

    def _get_cell_read(self, item: Expression, scope: KernelScope, reader: str | None = None) -> _PairRead:
        """Return how a kernel over the cells of a matrix reads one symbol.

        It reads it shared, of the cell, or of the reader.
        """
        if item in self.local_:
            local = self.local_[item]
            indices = (local.entry.start + np.arange(local.entry.size)).astype(np.intp)
            return _PairRead(_Read(False, indices, local.entry), 'reader' if local.group == reader else 'other')
        if item in self.by_symbol_:
            return _PairRead(self._read(item, scope, None), 'shared')
        reference = self._get_reference_of(item, scope)
        if reference is None or reference.source not in {ReadKind.MEMBER, ReadKind.SINGLE, ReadKind.OTHER}:
            error_msg = (
                f'The exterior calculus of {scope.owner} reads {item}, which is not a state or parameter of a member '
                'of a group on a cell complex or of an element.'
            )
            raise ValidationError(error_msg)
        if reference.source is ReadKind.SINGLE:
            read = _Read(reference.is_state, reference.index, reference.entry, reference.column)
            return _PairRead(read, 'shared')
        entry = reference.entry
        indices = (entry.start + np.arange(entry.rows) * entry.columns + reference.column).astype(np.intp)
        side = 'reader' if self._get_owner(entry) == reader else 'other'
        return _PairRead(_Read(reference.is_state, indices, entry, reference.column, entry.columns), side)

    def _get_cell_kernel(
        self,
        key: tuple[object, ...],
        scope: KernelScope,
        terms: tuple[str, Expression, Expression, str],
        matrix: scipy.sparse.csr_array,
        *,
        signed: bool = True,
    ) -> Expression:
        """Return the placeholder of a kernel of one value per row of a matrix.

        It is compiled the first time it is found.

        Args:
            key:
                The key of the kernel, unique among the neighbourhood reductions.

            scope:
                The kernel scope that reads it.

            terms:
                The kind, the argument, and the weight of the reduction, and the path of the group of its rows.

            matrix:
                The pairs of every row, with the factors of the kernel as its data.

            signed:
                Whether the data of the matrix are factors of the pairs.

        Returns:
            placeholder:
                The placeholder of the kernel.
        """
        kind, argument, weight, group = terms
        if key not in self.neighbourhoods_:
            symbols = symbols_of([argument, weight]) - {self.declarations_.time}
            reads = {
                item: self._get_cell_read(item, scope, group if not signed else None)
                for item in sorted(symbols, key=str)
            }
            indptr = matrix.indptr.astype(np.intp)
            search = NeighborSearch(indptr=indptr, indices=matrix.indices.astype(np.intp)).prepare()
            index = len(self.neighbourhoods_)
            entry = Entry(f'__neighbours_{index}', self.extent_, (matrix.shape[0],), RR, matrix.shape[0])
            compiled = NeighborhoodKernel(
                symbol(f'_neighbours_{index}'),
                kind,
                argument,
                weight,
                entry,
                group=group,
                search=search,
                reads=reads,
                time=self.declarations_.time,
                coefficients=np.asarray(matrix.data, dtype=float) if signed else None,
            ).prepare()
            self.neighbourhoods_[key] = compiled
            self.sequence_.append(compiled)
            self.local_[compiled.symbol] = compiled
            self.readers_[compiled.symbol] = group
        compiled = self.neighbourhoods_[key]
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, 0, ReadKind.REDUCED))
        return compiled.symbol

    def _get_cell_operation(self, call: Expression, scope: KernelScope) -> Expression:
        """Return the placeholder of a call of the exterior calculus.

        It is 0 for an exterior derivative applied twice.
        """
        name = call.operator().name()
        inner = SR(call.operands()[0])
        twice = name == 'exterior_derivative' and getattr(inner.operator(), 'name', lambda: '')() == name
        argument = SR(self._lower(inner.operands()[0] if twice else inner, scope))
        degree, space = self._get_cell_argument(argument, scope)
        if twice:
            CellTables.get_exterior_derivative_of(space, degree + 1)
            return SR(0)
        if name == 'exterior_derivative':
            matrix, reached = CellTables.get_exterior_derivative_of(space, degree), degree + 1
        elif name == 'codifferential':
            matrix, reached = CellTables.get_codifferential_of(space, degree, self.declarations_), degree - 1
        else:
            matrix, reached = CellTables.get_hodge_star_of(space, degree, self.declarations_), degree
        group = CellTables.get_group_at(space, reached, self.declarations_)
        key = ('cell', name, str(argument), degree, id(space))
        placeholder = self._get_cell_kernel(key, scope, ('sum', argument, SR(1), group), matrix)
        self.cells_[placeholder] = (reached, space)
        return placeholder

    def _get_coface(self, reduction: _NeighborReduction, scope: KernelScope) -> Expression:
        """Return the placeholder of a reduction over the cofaces of every member.

        The members are those of a group on a cell complex.
        """
        group = scope.group
        block = self.declarations_.blocks.get(group) if group is not None else None
        space = block.node.space if block is not None else None
        part = block.node.get_placement() if block is not None else None
        if group is None or not isinstance(space, CellComplexSpace) or part not in DEGREES:
            error_msg = (
                f'The reduction {reduction.call} of {scope.owner} runs over cofaces, which needs a group on the sites, '
                'edges, or hyperedges of a `CellComplexSpace`.'
            )
            raise ValidationError(error_msg)
        argument = SR(self._lower(reduction.argument, scope))
        weight = SR(1) if reduction.weight is None else SR(self._lower(reduction.weight, scope))
        matrix = abs(CellTables.get_exterior_derivative_of(space, DEGREES[part])).T.tocsr()
        key = ('coface', reduction.kind, str(argument), str(weight), group)
        return self._get_cell_kernel(key, scope, (reduction.kind, argument, weight, group), matrix, signed=False)

    def _get_neighborhood(self, reduction: _NeighborReduction, scope: KernelScope) -> Expression:
        """Return the placeholder of a neighbourhood reduction.

        It is compiled the first time it is found.
        """
        if isinstance(reduction.over, Neighborhood) and reduction.over.kind == 'coface':
            return self._get_coface(reduction, scope)
        argument = SR(self._lower(reduction.argument, scope))
        weight = SR(1) if reduction.weight is None else SR(self._lower(reduction.weight, scope))
        if argument.has(I) or weight.has(I):
            error_msg = (
                f'The neighbourhood reduction {reduction.call} of {scope.owner} reduces a complex expression. Reduce '
                'its real and imaginary parts.'
            )
            raise ValidationError(error_msg)
        symbols = symbols_of([argument, weight]) - {self.declarations_.time}
        group = self._get_neighbor_group(reduction, scope, symbols)
        block = self.declarations_.blocks[group]
        over = (
            reduction.over
            if reduction.over is not None
            else NeighborhoodKernel._get_default_neighborhood(block.node.space)
        )
        if over is None:
            error_msg = (
                f'The neighbourhood reduction {reduction.call} of {group} names no neighbourhood, but the group lives '
                f'on {block.node.space!r}, which has none of its own. Reduce over Radius, Nearest, or Cone.'
            )
            raise ValidationError(error_msg)
        key = ('neighborhood', reduction.kind, str(argument), str(weight), repr(over), group)
        if key not in self.neighbourhoods_:
            states = declarations_of(block.node.component_type, VariableKind.STATE)
            changing = (
                self.declarations_.get_changing_entries(ScopesPass._get_group_space(block))
                if block.node.active is not None
                else None
            )
            searched = isinstance(over, Neighborhood) and over.kind in ('adjacency', 'radius', 'nearest', 'delaunay')
            if not isinstance(over, BaseNeighborhood) or (not searched and over._get_slots() is None):
                error_msg = (
                    f'The neighbourhood reduction {reduction.call} of {group} reduces over {over!r}, which is not a '
                    'neighbourhood. Reduce over a lattice, network, memory, Radius, Nearest, Cone, or Delaunay '
                    'neighbourhood.'
                )
                raise ValidationError(error_msg)
            over = over.prepare()
            search = NeighborhoodKernel._get_neighbor_search(
                over,
                block.node.space,
                block.rows,
                block.entries,
                states,
                changing=changing,
            )
            reads = {item: self._get_pair_read(item, scope, group, search, over) for item in sorted(symbols, key=str)}
            index = len(self.neighbourhoods_)
            entry = Entry(f'__neighbours_{index}', self.extent_, (block.rows,), RR, block.rows)
            compiled = NeighborhoodKernel(
                symbol(f'_neighbours_{index}'),
                reduction.kind,
                argument,
                weight,
                entry,
                group=group,
                search=search,
                reads=reads,
                time=self.declarations_.time,
            ).prepare()
            self.neighbourhoods_[key] = compiled
            self.sequence_.append(compiled)
            self.local_[compiled.symbol] = compiled
            self.readers_[compiled.symbol] = group
        compiled = self.neighbourhoods_[key]
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, 0, ReadKind.REDUCED))
        return compiled.symbol

    def _get_hyperedges(self, reduction: _HyperedgeReduction, scope: KernelScope) -> Expression:
        """Return the placeholder of a reduction over the hyperedges around every member.

        It is the sum of one reduction per size. Over a neighbourhood, the hyperedges are the sets of current neighbours
        of one size. Without a size, the reduction runs over the hyperedges of every size of the network: the sum and
        the count add the reductions of every size, and the mean divides their sum by the number of hyperedges around
        the member.

        Args:
            reduction:
                The reduction over the hyperedges around every member.

            scope:
                The kernel the reduction is read in.

        Returns:
            placeholder:
                The placeholder of the reduction.

        Raises:
            RoleError:
                The network has no hyperedge of the size of the reduction.

            ValidationError:
                The members do not live on a network with hyperedges, or in a continuous space for a reduction over
                neighbours, or a reduction other than the sum, the mean, or the count runs over hyperedges of several
                sizes.
        """
        argument = SR(reduction.argument)
        weight = SR(1) if reduction.weight is None else SR(reduction.weight)
        group = self._get_neighbor_group(reduction, scope, symbols_of([argument, weight]) - {self.declarations_.time})
        space = self.declarations_.blocks[group].node.space
        if reduction.over is not None and reduction.size is not None:
            if not isinstance(space, ContinuousSpace) or group in self.declarations_.capacity:
                error_msg = (
                    f'The hyperedge reduction {reduction.call} of {scope.owner} reads {group}, which lives on '
                    f'{space!r}. A reduction over the hyperedges of current neighbours needs a group of fixed members '
                    'in a continuous space.'
                )
                raise ValidationError(error_msg)
            return self._get_hyperedge_kernel(
                reduction,
                scope,
                group,
                (reduction.kind, argument, weight),
                reduction.size,
            )
        if not isinstance(space, NetworkSpace) or not space.hyperedges_:
            error_msg = (
                f'The hyperedge reduction {reduction.call} of {scope.owner} reads {group}, which lives on {space!r}. '
                'Give the group a network space with hyperedges.'
            )
            raise ValidationError(error_msg)
        if group in self.declarations_.capacity:
            error_msg = (
                f'The hyperedge reduction {reduction.call} of {scope.owner} reads the variable group {group}, whose '
                'members come and go. Reduce over the hyperedges of a group of fixed members.'
            )
            raise ValidationError(error_msg)
        sizes = sorted({len(item) for item in space.hyperedges_})
        if reduction.size is not None and reduction.size not in sizes:
            error_msg = (
                f'The hyperedge reduction {reduction.call} of {scope.owner} runs on hyperedges of size '
                f'{reduction.size}, but the hyperedges of the network of {group} have the sizes '
                f'{", ".join(map(str, sizes))}.'
            )
            raise RoleError(error_msg)
        if reduction.size is not None:
            sizes = [reduction.size]
        if len(sizes) == 1:
            return self._get_hyperedge_kernel(reduction, scope, group, (reduction.kind, argument, weight), sizes[0])
        if reduction.kind not in {'sum', 'mean', 'count'}:
            error_msg = (
                f'The hyperedge reduction {reduction.call} of {scope.owner} runs on the hyperedges of the sizes '
                f'{", ".join(map(str, sizes))}, which only the sum, the mean, and the count reduce together. Give a '
                'size.'
            )
            raise ValidationError(error_msg)
        kind = 'sum' if reduction.kind == 'mean' else reduction.kind
        parts = [self._get_hyperedge_kernel(reduction, scope, group, (kind, argument, weight), size) for size in sizes]
        combined = SR(sum(parts, SR(0)))
        if reduction.kind != 'mean':
            return combined
        numbers = [self._get_hyperedge_kernel(reduction, scope, group, ('sum', SR(1), SR(1)), size) for size in sizes]
        return combined / maximum(SR(sum(numbers, SR(0))), 1)

    def _get_hyperedge_kernel(
        self,
        reduction: _HyperedgeReduction,
        scope: KernelScope,
        group: str,
        terms: tuple[str, Expression, Expression],
        size: int,
    ) -> Expression:
        """Return the placeholder of a reduction over the hyperedges of one size.

        It is compiled the first time it is found. Every row of the reduction is a hyperedge around a member: the
        symbols of `others` read the other members of the hyperedge through the tables of their positions, and the
        reductions over `members` are written out over the member and the other members.

        Args:
            reduction:
                The reduction over the hyperedges around every member.

            scope:
                The kernel the reduction is read in.

            group:
                The path of the group of the members.

            terms:
                The kind, the argument, and the weight of the reduction.

            size:
                The size of the hyperedges.

        Returns:
            placeholder:
                The placeholder of the reduction over the hyperedges of the size.

        Raises:
            ValidationError:
                The reduction reads more other members than a hyperedge of the size has, the members outside a
                reduction over them, the neighbour `other`, or a complex expression.
        """
        kind, argument, weight = terms
        columns, positions = HyperedgeTables._get_around(scope, ReadKind.OTHER)
        focal = {item: symbol(f'{item}__focal', domain_of(item)) for item in columns}
        slots = {item: [focal[item], *others[: size - 1]] for item, others in columns.items()}
        expansions = HyperedgeTables._get_expansions_over(slots, [argument, weight])
        argument, weight = SR(argument).subs(expansions), SR(weight).subs(expansions)
        argument, weight = SR(self._lower(argument, scope)), SR(self._lower(weight, scope))
        symbols = symbols_of([argument, weight]) - {self.declarations_.time}
        beyond = sorted(str(item) for item in symbols if positions.get(item, -1) >= size - 1)
        outside = sorted(str(item) for item in symbols if item in columns)
        if beyond or outside or argument.has(I) or weight.has(I):
            error_msg = (
                f'The hyperedge reduction {reduction.call} of {scope.owner} reads '
                f'{", ".join([*beyond, *outside]) or "a complex expression"}. A reduction over hyperedges of size '
                f'{size} reads the {size - 1} other members `others`, and `members` inside reductions over them, of '
                'real expressions.'
            )
            raise ValidationError(error_msg)
        block = self.declarations_.blocks[group]
        key = ('hyperedges', kind, str(argument), str(weight), size, repr(reduction.over), group)
        if key not in self.neighbourhoods_:
            search, tables = self._get_hyperedge_search(reduction, block, size)
            sources = {value: item for item, value in focal.items()}
            reads = {
                item: self._get_hyperedge_read(item, scope, group, search, (sources, positions, tables))
                for item in sorted(symbols, key=str)
            }
            index = len(self.neighbourhoods_)
            entry = Entry(f'__neighbours_{index}', self.extent_, (block.rows,), RR, block.rows)
            compiled = NeighborhoodKernel(
                symbol(f'_neighbours_{index}'),
                kind,
                argument,
                weight,
                entry,
                group=group,
                search=search,
                reads=reads,
                time=self.declarations_.time,
                hyperedge=None if tables is not None else size,
            ).prepare()
            self.neighbourhoods_[key] = compiled
            self.sequence_.append(compiled)
            self.local_[compiled.symbol] = compiled
            self.readers_[compiled.symbol] = group
        compiled = self.neighbourhoods_[key]
        self._add_reference(scope, compiled.symbol, Reference(compiled.entry, False, 0, ReadKind.REDUCED))
        return compiled.symbol

    @staticmethod
    def _get_image(search: object, entry: Entry) -> tuple[bool, int | None]:
        """Return whether an entry is read by its minimum image, and its scalar axis.

        A vector position is read by its minimum image component by component, and a scalar position, such as `y` of
        walkers in a plane, along its axis.
        """
        if not isinstance(search, NeighborSearch) or search.periods is None:
            return False, None
        positions = search.positions
        if isinstance(positions, tuple):
            return (True, positions.index(entry)) if entry in positions else (False, None)
        return entry == positions, None

    def _get_hyperedge_search(
        self,
        reduction: _HyperedgeReduction,
        block: _Block,
        size: int,
    ) -> tuple[NeighborSearch, list[Indices] | None]:
        """Return the hyperedge search around every member and the tables of other members.

        On a network, the search runs over the incidences of the hyperedges of the size, and the tables give the other
        member at every position. Over a neighbourhood, the search finds the current neighbours, which the kernel forms
        into sets, and there are no tables.

        Args:
            reduction:
                The reduction over the hyperedges around every member.

            block:
                The block of the group of the members.

            size:
                The size of the hyperedges.

        Returns:
            search:
                The search, and the tables of the other members, or `None` over a neighbourhood.
        """
        if reduction.over is None:
            indptr, tables = HyperedgeTables._get_incidences(cast(NetworkSpace, block.node.space), size)
            return NeighborSearch(indptr=indptr, indices=np.arange(indptr[-1], dtype=np.intp)).prepare(), tables
        states = declarations_of(block.node.component_type, VariableKind.STATE)
        over = cast(Neighborhood, reduction.over).prepare()
        search = NeighborhoodKernel._get_neighbor_search(over, block.node.space, block.rows, block.entries, states)
        return search, None

    def _get_hyperedge_read(
        self,
        item: Expression,
        scope: KernelScope,
        group: str,
        search: NeighborSearch,
        slots: tuple[dict[Expression, Expression], dict[Expression, int], list[Indices] | None],
    ) -> _PairRead:
        """Return how a reduction over hyperedges reads one symbol.

        It reads it of the member, of another member, or shared. Another member of a set of neighbours is read at its
        position in the set, by its minimum image for a position in a periodic space.

        Args:
            item:
                The symbol the reduction reads.

            scope:
                The kernel the reduction is read in.

            group:
                The path of the group of the members.

            search:
                The search of the symbols of the system.

            slots:
                The sources of the slots, their positions, and the tables of the positions, or `None` for sets of
                neighbours.

        Returns:
            read:
                How the reduction reads the symbol.

        Raises:
            ValidationError:
                The symbol is the neighbour `other` of the member, which no hyperedge has.
        """
        sources, positions, tables = slots
        if item not in sources and item not in positions:
            reference = self._get_reference_of(item, scope)
            if reference is not None and reference.source is ReadKind.OTHER:
                error_msg = (
                    f'The hyperedge reduction of {scope.owner} reads {item}, the neighbour `other` of the member. Read '
                    'the other members of a hyperedge with `others`.'
                )
                raise ValidationError(error_msg)
            return self._get_pair_read(item, scope, group, search)
        reference = scope.references[sources.get(item, item)]
        entry = reference.entry
        indices = (entry.start + np.arange(entry.rows) * entry.columns + reference.column).astype(np.intp)
        read = _Read(reference.is_state, indices, entry, reference.column, entry.columns)
        if item in sources:
            return _PairRead(read, 'reader')
        if tables is None:
            image, axis = self._get_image(search, entry)
            return _PairRead(read, 'other', image, position=positions[item], axis=axis)
        return _PairRead(read, 'other', table=tables[positions[item]])
