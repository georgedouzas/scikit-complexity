"""Expand small groups into one equation per member."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import SR, Expression, max_symbolic, min_symbolic

from ..base import BaseConfig
from ..components.laws.utils import where
from ..engine._utils import components_of, domain_of, symbol
from ..engine.problems import Entry, Problem
from ..engine.problems._neighborhood_kernel import NeighborhoodKernel
from ..engine.problems._reduction_kernel import ReductionKernel
from ..errors import AnalysisError, ValidationError

NEIGHBOUR_KINDS = ('sum', 'mean', 'count', 'normalized-mean')


class _Expansion(BaseConfig[Problem, tuple[set[str], int]]):
    """Symbols of every group member and the explicit value of every reduction.

    They are those of one problem. It prepares on a compiled problem and runs on the names of the groups of one owner
    and one member, setting `expansion_`, the substitution that writes the equations of that member out.

    Args:
        parameter_values:
            The parameter vector whose values the member parameters take.

    Attributes:
        expansion_:
            The symbols of the member and the value of every reduction, by the symbol they replace, set by `apply`.
    """

    expansion_: dict[Expression, Expression]

    def __init__(self, parameter_values: npt.NDArray[np.float64] | None = None) -> None:
        self.parameter_values = parameter_values

    def _prepare(self, context: Problem | None) -> None:
        """Keep the problem, start the symbols and values of its members, find components.

        The components found are the symbols of single components.

        Args:
            context:
                The compiled problem whose groups are expanded.

        Raises:
            ValidationError:
                No problem is given.
        """
        if context is None:
            error_msg = 'The expansion of groups prepares on a compiled problem. Pass one.'
            raise ValidationError(error_msg)
        self.problem_ = context
        self.parameters_ = np.asarray(
            self.parameter_values if self.parameter_values is not None else np.zeros(0),
            dtype=np.float64,
        )
        self.symbols_: dict[tuple[str, int, int], Expression] = {}
        self.values_: dict[Expression, float] = {}
        self.shared_: dict[tuple[Expression, int | None], Expression] = {}
        self.by_index_: dict[tuple[bool, int], Expression] = {}
        for is_state, layout in ((True, context.states), (False, context.parameters)):
            for entry in layout.entries:
                if entry.members is None and entry.name in context.symbols:
                    for column, item in enumerate(components_of(context.symbols[entry.name])):
                        self.by_index_[(is_state, entry.start + column)] = item

    def _apply(self, inputs: tuple[set[str], int] | None) -> None:
        """Set `expansion_`, the substitution of one member.

        It puts its symbols for those of the named groups. Every reduction is written as an explicit sum read by the
        member, and the values of new member parameters are kept in `values_`.

        Args:
            inputs:
                The names of the groups of the owner, and the member.

        Raises:
            ValidationError:
                No names and member are given.
        """
        if inputs is None:
            error_msg = 'The expansion of groups runs on the names of the groups of an owner and a member. Pass them.'
            raise ValidationError(error_msg)
        entry_names, member = inputs
        mapping = self._get_member_map(entry_names, member)
        mapping.update(
            {
                reduction.symbol: self._get_value(reduction, member if reduction.weights is not None else None)
                for reduction in self.problem_.reductions
            },
        )
        owners = {name.rpartition('.')[0] for name in entry_names}
        mapping.update(
            {
                kernel.symbol: self._get_neighbour_value(kernel, member)
                for kernel in self.problem_.neighbourhoods
                if kernel.group in owners
            },
        )
        self.expansion_ = mapping

    def _get_member_symbol(self, entry: Entry, column: int, member: int) -> Expression:
        """Return the symbol of one component of one member of a group."""
        key = (entry.name, column, member)
        if key not in self.symbols_:
            generic = components_of(self.problem_.symbols[entry.name])[column]
            self.symbols_[key] = symbol(f'{generic}__{member}', domain_of(generic))
            if self.problem_.parameters.has(entry.name):
                self.values_[self.symbols_[key]] = float(
                    self.parameters_[entry.start + member * entry.columns + column],
                )
        return self.symbols_[key]

    def _get_member_map(self, entry_names: set[str], member: int) -> dict[Expression, Expression]:
        """Return the substitution of the generic symbols of groups by those of a member."""
        mapping = {}
        for layout in (self.problem_.states, self.problem_.parameters):
            for entry in layout.entries:
                if entry.members is None or entry.name not in self.problem_.symbols:
                    continue
                if entry.name not in entry_names:
                    continue
                for column, item in enumerate(components_of(self.problem_.symbols[entry.name])):
                    mapping[item] = self._get_member_symbol(entry, column, member)
        return mapping

    def _read_symbol(self, reduction: ReductionKernel, item: Expression, member: int) -> Expression:
        """Return what one symbol of a reduction stands for at one reduced member."""
        read = reduction.reads[item]
        nested = next((other for other in self.problem_.reductions if other.symbol == item), None)
        if nested is not None:
            return self._get_value(nested, member if nested.weights is not None else None)
        if not read.per_member:
            return item
        if read.entry is None:
            return self.by_index_[(read.is_state, int(np.asarray(read.index)[member]))]
        return self._get_member_symbol(read.entry, read.column, member)

    def _get_value(self, reduction: ReductionKernel, reader: int | None) -> Expression:
        """Return a reduction as an explicit expression of the member symbols.

        It is for one reader with weights.
        """
        key = (reduction.symbol, reader)
        if key in self.shared_:
            return self.shared_[key]
        terms, selected = [], []
        for member in range(reduction.size):
            mapping = {item: self._read_symbol(reduction, item, member) for item in reduction.reads}
            terms.append(SR(reduction.argument).subs(mapping))
            condition = SR(reduction.condition).subs(mapping) if reduction.condition is not None else None
            selected.append(condition)
        row = self._get_weights_row(reduction, reader) if reduction.weights is not None else None
        self.shared_[key] = self._reduce(reduction, terms, selected, row)
        return self.shared_[key]

    def _get_neighbour_value(self, kernel: NeighborhoodKernel, reader: int) -> Expression:
        """Return a reduction over the neighbours of one member in the member symbols.

        The neighbours are those of a fixed graph, such as the two neighbours of an inner node of a path, whose terms
        are summed, averaged, counted, or averaged by weight.
        """
        key = (kernel.symbol, reader)
        if key in self.shared_:
            return self.shared_[key]
        self._check_neighbourhood(kernel)
        search = kernel.search
        indptr, indices = np.asarray(search.indptr), np.asarray(search.indices)
        total, weights = SR(0), SR(0)
        start, end = int(indptr[reader]), int(indptr[reader + 1])
        for pair in range(start, end):
            mapping = {item: self._read_pair(kernel, item, reader, int(indices[pair]), pair) for item in kernel.reads}
            argument, weight = SR(kernel.argument).subs(mapping), SR(kernel.weight).subs(mapping)
            if kernel.coefficients is not None:
                weight *= SR(float(np.asarray(kernel.coefficients)[pair]))
            total += self._get_chosen(weight, argument != 0, 0) if kernel.kind == 'count' else weight * argument
            weights += weight
        count = end - start
        if kernel.kind == 'mean':
            total = total / count if count else SR(0)
        elif kernel.kind == 'normalized-mean':
            total = total / weights if count else SR(0)
        self.shared_[key] = total
        return total

    @staticmethod
    def _check_neighbourhood(kernel: NeighborhoodKernel) -> None:
        """Raise an error for a reduction over neighbours that has no explicit form.

        It has none for the maximum, minimum, argmax, component, and shortest path kinds, for hyperedges, and for
        neighbours that a search finds again as the state changes.
        """
        reason = None
        if kernel.kind not in NEIGHBOUR_KINDS:
            reason = f'its kind {kernel.kind!r} has no explicit sum'
        elif kernel.hyperedge is not None:
            reason = 'it runs over hyperedges'
        elif kernel.search.method != 'static':
            reason = f'its neighbours follow the state, with the search {kernel.search.method!r}'
        if reason is not None:
            error_msg = (
                f'The reduction {kernel.symbol} over the neighbours in {kernel.group} cannot be written out, since '
                f'{reason}. Symbolic analysis writes out the kinds {", ".join(map(repr, NEIGHBOUR_KINDS))} on a fixed '
                'graph. Analyse the trajectories instead.'
            )
            raise AnalysisError(error_msg)

    def _read_pair(
        self,
        kernel: NeighborhoodKernel,
        item: Expression,
        reader: int,
        other: int,
        pair: int,
    ) -> Expression:
        """Return what one symbol of a reduction over neighbours stands for at one pair.

        The pair is a reader and one of its neighbours.
        """
        read = kernel.reads[item]
        side = read.side
        if side == 'shared':
            return item
        if side == 'edge' and kernel.search.edges is not None:
            member = int(np.asarray(kernel.search.edges)[pair])
            return self._get_read_member(read.read.entry, read.read.column, read.read.is_state, read.read.index, member)
        plain = not read.image and read.table is None and read.position is None and read.sites is None
        if side in {'reader', 'other'} and plain:
            member = reader if side == 'reader' else other
            return self._get_read_member(read.read.entry, read.read.column, read.read.is_state, read.read.index, member)
        error_msg = (
            f'The reduction {kernel.symbol} over the neighbours in {kernel.group} reads {item} by its {side} in a way '
            'that symbolic analysis does not write out, such as a periodic image or a value per pair. Analyse the '
            'trajectories instead.'
        )
        raise AnalysisError(error_msg)

    def _get_read_member(
        self,
        entry: Entry | None,
        column: int,
        is_state: bool,
        index: object,
        member: int,
    ) -> Expression:
        """Return the symbol, or the written-out reduction, that one member gives a read.

        The read is of one component of an entry, or of the values at flat indices for an element set.
        """
        if entry is not None:
            nested = next((kernel for kernel in self.problem_.neighbourhoods if kernel.entry == entry), None)
            if nested is not None:
                return self._get_neighbour_value(nested, member)
            reduction = next((other for other in self.problem_.reductions if other.entry == entry), None)
            if reduction is not None:
                return self._get_value(reduction, member if reduction.weights is not None else None)
            return self._get_member_symbol(entry, column, member)
        return self.by_index_[(is_state, int(np.asarray(index)[member]))]

    def _get_weights_row(self, reduction: ReductionKernel, reader: int | None) -> npt.NDArray[np.float64]:
        """Return the weights of the members of a reduction for one reader.

        They come from a matrix or a shaped parameter.
        """
        position = reader if reader is not None else 0
        values = self.parameters_ if self.parameters_.size else self.problem_.initial_parameters
        matrix = reduction.get_weight_matrix(self.problem_.initial_state, values)
        return np.asarray(scipy.sparse.csr_array(matrix).toarray()[position], dtype=np.float64)

    @staticmethod
    def _get_chosen(term: Expression, condition: Expression | None, otherwise: object) -> Expression:
        """Return a member's term where its condition holds and another value elsewhere."""
        return term if condition is None else where(condition, term, otherwise)

    @staticmethod
    def _reduce(
        reduction: ReductionKernel,
        terms: list[Expression],
        selected: list[Expression | None],
        row: npt.NDArray[np.float64] | None,
    ) -> Expression:
        """Return the explicit value of a reduction.

        It comes from the terms and conditions of its members, with their weights.
        """
        counted = sum((_Expansion._get_chosen(SR(1), condition, 0) for condition in selected), SR(0))
        if reduction.kind == 'count':
            return counted
        if row is not None:
            weighted = sum(
                (
                    SR(float(weight)) * _Expansion._get_chosen(term, condition, 0)
                    for weight, term, condition in zip(row, terms, selected, strict=True)
                    if weight
                ),
                SR(0),
            )
            return weighted / counted if reduction.kind == 'mean' else weighted
        summed = sum(
            (_Expansion._get_chosen(term, condition, 0) for term, condition in zip(terms, selected, strict=True)),
            SR(0),
        )
        if reduction.kind == 'sum':
            return summed
        if reduction.kind == 'mean':
            return summed / counted
        if reduction.kind == 'var':
            squares = sum(
                (
                    _Expansion._get_chosen(term**2, condition, 0)
                    for term, condition in zip(terms, selected, strict=True)
                ),
                SR(0),
            )
            return squares / counted - (summed / counted) ** 2
        extreme = max_symbolic if reduction.kind == 'max' else min_symbolic
        bound = SR(-1e300) if reduction.kind == 'max' else SR(1e300)
        return extreme(
            *(_Expansion._get_chosen(term, condition, bound) for term, condition in zip(terms, selected, strict=True)),
        )
