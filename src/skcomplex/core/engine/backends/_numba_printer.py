"""Print the kernels and sums of a problem as the source of Numba functions."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import Expression

from ...errors import BackendError, ValidationError
from .._enums import ReadKind
from .._utils import symbols_of
from ..problems import BasePrinter, Entry
from ..problems._expression_printer import ExpressionPrinter
from ..problems._law_kernel import LawKernel, _Output
from ..problems._neighbor_search import NeighborSearch
from ..problems._neighborhood_kernel import NeighborhoodKernel, _ReductionSchedule
from ..problems._reduction_kernel import ReductionKernel, _Read
from ..problems._reference import Reference
from ._base import AUTO_MEMBERS
from ._numba_components import GIANT, LABEL, LARGEST, SIZE

INDENT = '    '
PARALLEL_MEMBERS = 200_000
COMPONENT_KINDS = {
    'component-label': LABEL,
    'component-size': SIZE,
    'component-largest': LARGEST,
    'component-giant': GIANT,
}


class NumbaPrinter(BasePrinter[_ReductionSchedule, Sequence[tuple[str, str, list[LawKernel], bool]]]):
    """A printer that writes the kernels and sums of a problem as Numba source.

    It turns the compiled laws of a problem into lines of Python that Numba compiles, which `NumbaBackend` then runs.
    `prepare(reductions)` starts an empty source and prints the function of the sums over members, or none for `None`,
    and `apply(blocks)` adds one entry function per kind of law to `code_`. A block is the label of the entry function,
    its mode, `'add'`, `'assign'`, or `'concatenate'`, the kernels, and whether they read the sums. It writes the forces
    of a swarm, the updates of a cellular automaton, and the rates of a reaction network alike.

    Read more in the user guide, under Backends.

    Args:
        parallel:
            Whether pair loops over groups of at least 1000 members, member loops over groups of at least 200000
            members, and the fused reductions run in parallel threads.

    Attributes:
        code_:
            The printed source lines.

        slots_:
            The layout slot of every entry and data array by name.

        functions_:
            The compiled functions the source calls, by global name.

        data_:
            The integer data appended to the layout, by name.

        orders_:
            The orders drawn at every step that gather tables read through, by the name of their data.

    See Also:
        NumbaBackend: Compiles and runs the source it prints.

    Examples:
        >>> from skcomplex.core.engine.backends._numba_printer import NumbaPrinter
        >>> NumbaPrinter().prepare(None).code_
        []
    """

    code_: list[str]

    def __init__(self, parallel: bool = False) -> None:
        self.parallel = parallel

    def _prepare(self, context: _ReductionSchedule | None) -> None:
        """Start an empty source and print the function that fuses the reductions.

        Without reductions it prints no function.
        """
        self.code_ = []
        self.slots_: dict[str, int] = {}
        self.functions_: dict[str, object] = {}
        self.data_: dict[str, np.ndarray] = {}
        self.orders_: dict[str, np.ndarray] = {}
        if context is not None and context.steps:
            self._reduce_function(context, self.parallel)

    def _apply(self, inputs: Sequence[tuple[str, str, list[LawKernel], bool]] | None) -> None:
        """Print the kernels of every block into the source lines.

        Each block comes with its entry function.

        Args:
            inputs:
                The blocks: the label of the entry function, its mode, the kernels, and whether they read reductions.

        Raises:
            ValidationError:
                No blocks are passed.
        """
        if inputs is None:
            error_msg = 'The Numba printer runs on the parts of a problem. Pass them to `apply`.'
            raise ValidationError(error_msg)
        for label, mode, kernels, reduced in inputs:
            names = []
            for index, kernel in enumerate(kernels):
                name = f'_{label}{index}_'
                if kernel.pairs is not None and kernel.pairs.method == 'edges':
                    self._get_edge_kernel(kernel, name, mode)
                elif kernel.pairs is not None:
                    self._add_pair_kernel(kernel, name, self._is_parallel(kernel, AUTO_MEMBERS))
                else:
                    self._get_member_kernel(kernel, name, mode, self._is_parallel(kernel, PARALLEL_MEMBERS))
                names.append(name)
            size = ' + '.join(self._get_output_count(kernel) for kernel in kernels) or '0'
            self._add_entry_function(label, names, mode, size, reduced=reduced)

    def _is_parallel(self, kernel: LawKernel, members: int) -> bool:
        """Check whether a kernel runs in parallel threads.

        It does over groups of at least `members` members. A pair kernel searches neighbours for every member and pays
        for threads from 1000 members. A member kernel does a few operations per member, so starting the threads costs
        more than they save below 200000 members, as in the Laplacian of a reaction diffusion field.
        """
        if not self.parallel:
            return False
        rows = [
            reference.entry.rows
            for reference in kernel.references.values()
            if reference.source in {ReadKind.MEMBER, ReadKind.FIRST, ReadKind.SECOND}
        ]
        return max(rows, default=0) >= members

    def _get_slot(self, entry: Entry) -> int:
        """Return the layout slot of an entry.

        Its start is `L[2 * slot]` and its rows `L[2 * slot + 1]`.

        Args:
            entry:
                The entry.

        Returns:
            slot:
                The slot.
        """
        return self.slots_.setdefault(entry.name, len(self.slots_))

    def _get_data_slot(self, name: str, values: np.ndarray) -> int:
        """Return the layout slot of integer data appended to the layout.

        Its offset is `L[2 * slot]`.

        Args:
            name:
                The name of the data, unique in the source.

            values:
                The integers.

        Returns:
            slot:
                The slot.
        """
        self.data_[name] = np.asarray(values, dtype=np.int64)
        return self.slots_.setdefault(name, len(self.slots_))

    def get_layout(self, entries: Mapping[str, Entry]) -> np.ndarray:
        """Return the layout array of starts and rows of every slot.

        The data of the data slots follows them.

        Args:
            entries:
                Every entry by name.

        Returns:
            layout:
                The layout array.
        """
        layout = np.zeros(2 * len(self.slots_), dtype=np.int64)
        offset = layout.size
        for name, slot in self.slots_.items():
            if name in self.data_:
                layout[2 * slot], layout[2 * slot + 1] = offset, self.data_[name].size
                offset += self.data_[name].size
            else:
                layout[2 * slot], layout[2 * slot + 1] = entries[name].start, entries[name].rows
        return np.concatenate([layout, *(self.data_[name] for name in self.slots_ if name in self.data_)])

    def _get_function_name(self, function: object) -> str:
        """Return the global name of a compiled function called from the generated source.

        Args:
            function:
                The Numba-compiled function.

        Returns:
            name:
                The global name.
        """
        for name, known in self.functions_.items():
            if known is function:
                return name
        name = f'_function{len(self.functions_)}_'
        self.functions_[name] = function
        return name

    @staticmethod
    def _get_vector(reference: Reference) -> str:
        """Return the name of the vector that holds a reference."""
        return 'x' if reference.is_state else 'p'

    @staticmethod
    def _is_shared(reference: Reference) -> bool:
        """Check whether a reference holds one value for every evaluation index.

        Such a reference is a single element or a reduction.
        """
        return reference.source is ReadKind.SINGLE or (
            reference.source is ReadKind.REDUCED and reference.entry.members is None
        )

    @staticmethod
    def _hoist_layout(lines: list[str]) -> list[str]:
        """Return function lines with every layout lookup `_L<k>_` read once.

        The lookups are read after the signature.
        """
        used = sorted({int(index) for line in lines for index in re.findall(r'_L(\d+)_', line)})
        reads = [f'{INDENT}_L{index}_ = L[{index}]' for index in used]
        return [*lines[:2], *reads, *lines[2:]]

    def _get_index(self, reference: Reference, member: str | None) -> str:
        """Return the flat index of a reference.

        The reference is to a member variable or to a single element.
        """
        start = f'_L{2 * self._get_slot(reference.entry)}_'
        if member is None:
            return f'{start} + {reference.column}'
        return f'{start} + {member} * {reference.entry.columns} + {reference.column}'

    @staticmethod
    def _get_printed(
        printer: ExpressionPrinter,
        expressions: list[Expression],
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Return the repeated subexpressions and the codes of expressions of a printer.

        The repeated subexpressions are given as assignments.

        Args:
            printer:
                The prepared printer of code, not of a compiled function.

            expressions:
                The expressions.

        Returns:
            printed:
                The assignments and the code of every expression.

        Raises:
            TypeError:
                The printer keeps a compiled function instead of code.
        """
        printed = printer.apply(expressions).code_
        if not isinstance(printed, tuple):
            error_msg = f'The printer keeps assignments and codes, not a {type(printed).__name__}.'
            raise TypeError(error_msg)
        assignments, codes = printed
        return assignments, codes

    @staticmethod
    def _get_target_of(output: _Output) -> Reference:
        """Return the target of an output a kernel writes.

        Args:
            output:
                The output.

        Returns:
            target:
                The target reference.

        Raises:
            ValidationError:
                The output has no target.
        """
        if output.target is None:
            error_msg = 'A kernel output that the Numba printer writes needs a target.'
            raise ValidationError(error_msg)
        return output.target

    @staticmethod
    def _get_pair_search_of(kernel: LawKernel) -> NeighborSearch:
        """Return the pair search of a pair kernel.

        Args:
            kernel:
                The pair kernel.

        Returns:
            search:
                The pair search.

        Raises:
            TypeError:
                The kernel holds no pair search.
        """
        if kernel.pairs is None or kernel.pairs.method != 'pairs':
            error_msg = f'A pair kernel holds a pair search, not a {type(kernel.pairs).__name__}.'
            raise TypeError(error_msg)
        return kernel.pairs

    @staticmethod
    def _get_by_end(
        outputs: Sequence[tuple[int, _Output]],
    ) -> tuple[list[tuple[int, _Output]], list[tuple[int, _Output]]]:
        """Return the outputs that target the first members of pairs and the second ones.

        Args:
            outputs:
                The outputs, with their indices.

        Returns:
            ends:
                The outputs of the first members and of the second members.
        """
        firsts = [item for item in outputs if NumbaPrinter._get_target_of(item[1]).source is ReadKind.FIRST]
        seconds = [item for item in outputs if NumbaPrinter._get_target_of(item[1]).source is ReadKind.SECOND]
        return firsts, seconds

    def _emit_values(
        self,
        outputs: Sequence[_Output],
        read: Callable[[Expression], str],
        depth: int,
    ) -> tuple[list[str], list[str]]:
        """Return the lines that read symbols and compute outputs.

        It also returns the code of every output value.
        """
        pad = INDENT * depth
        expressions = [output.expression for output in outputs if output.expression is not None]
        arguments = [argument for output in outputs if output.expression is None for argument in output.arguments or ()]
        symbols = sorted(symbols_of(expressions + arguments), key=str)
        reads = [(str(item), read(item)) for item in symbols if str(item) != 't']
        lines = [f'{pad}{name} = {code}' for name, code in reads if name != code]
        assignments, codes = self._get_printed(ExpressionPrinter('scalar').prepare(), [*expressions, *arguments])
        lines += [f'{pad}{name} = {code}' for name, code in assignments]
        expression_codes, argument_codes = iter(codes[: len(expressions)]), iter(codes[len(expressions) :])
        values: list[str] = []
        calls: dict[tuple[int, tuple[str, ...]], str] = {}
        for output in outputs:
            if output.expression is not None:
                values.append(next(expression_codes))
                continue
            printed = [next(argument_codes) for _ in output.arguments or ()]
            key = (id(output.function), tuple(printed))
            if key not in calls:
                calls[key] = f'_call{len(calls)}_'
                call_arguments = ', '.join(['t', *printed])
                lines.append(f'{pad}{calls[key]} = {self._get_function_name(output.function)}({call_arguments})')
            values.append(calls[key] if output.components == 1 else f'{calls[key]}[{output.component}]')
        return lines, values

    def _get_single_reads(self, kernel: LawKernel, outputs: Sequence[_Output]) -> list[str]:
        """Return the lines that read every single-element symbol of outputs once.

        They come before the member loops.
        """
        expressions = [output.expression for output in outputs if output.expression is not None]
        arguments = [argument for output in outputs for argument in output.arguments or ()]
        symbols = sorted(symbols_of(expressions + arguments), key=str)
        return [
            f'{INDENT}{item} = {NumbaPrinter._get_vector(reference)}[{self._get_index(reference, None)}]'
            for item in symbols
            if (reference := kernel.references.get(item)) is not None and NumbaPrinter._is_shared(reference)
        ]

    def _get_edge_rows(self, search: NeighborSearch) -> tuple[str, list[str]]:
        """Return the edge count code and the lines that read the ends of the edge `_m_`.

        The ends are `_a_` and `_b_`.
        """
        pad = INDENT * 2
        if search.source is not None and search.target is not None:
            first, second = self._get_slot(search.source), self._get_slot(search.target)
            return f'_L{2 * first + 1}_', [
                f'{pad}_a_ = int(p[_L{2 * first}_ + _m_])',
                f'{pad}_b_ = int(p[_L{2 * second}_ + _m_])',
            ]
        assert search.sources is not None
        assert search.targets is not None
        digest = hashlib.sha256(search.sources.tobytes() + search.targets.tobytes()).hexdigest()[:16]
        first = self._get_data_slot(f'__edge_sources_{digest}', search.sources)
        second = self._get_data_slot(f'__edge_targets_{digest}', search.targets)
        return f'_L{2 * first + 1}_', [f'{pad}_a_ = L[_L{2 * first}_ + _m_]', f'{pad}_b_ = L[_L{2 * second}_ + _m_]']

    @staticmethod
    def _is_gathered(reference: Reference) -> bool:
        """Check whether a reference reads a group through a gather table of members.

        Such a reference reads no value outside the table.
        """
        return (
            reference.source is ReadKind.NEIGHBOR
            and reference.shifted.sizes is None
            and reference.shifted.ghost is None
        )

    def _get_gathered_member(self, reference: Reference) -> str:
        """Return the code of the member a gathered reference reads at the row `_m_`.

        It reads it from its table in the layout. A table whose members change during a run holds positions in a
        parameter entry, which holds the members, and a table of the positions in an order drawn at every step reads the
        member at its position in the order, whose data the layout holds after the tables.
        """
        read = reference.shifted
        digest = hashlib.sha256(np.asarray(read.table, dtype=np.int64).tobytes()).hexdigest()[:16]
        slot = self._get_data_slot(f'__gather_{digest}', read.table)
        row = f'L[_L{2 * slot}_ + _m_]'
        if read.entry is not None:
            row = f'int(p[_L{2 * self._get_slot(read.entry)}_ + {row}])'
        if read.order is None:
            return row
        name = f'__order_{id(read.order)}'
        self.orders_[name] = read.order
        order = self._get_data_slot(name, read.order)
        return f'L[_L{2 * order}_ + {row}]'

    def _get_output_count(self, kernel: LawKernel) -> str:
        """Return the code of the number of values a member kernel writes.

        It is its outputs times its rows.
        """
        if kernel.pairs is not None and kernel.pairs.method == 'edges':
            rows, _ = self._get_edge_rows(kernel.pairs)
            return f'{len(kernel.outputs)} * L[{rows[2:-1]}]'
        if any(NumbaPrinter._is_gathered(reference) for reference in kernel.references.values()):
            return f'{len(kernel.outputs)} * {kernel.rows}'
        entry = next((item.entry for item in kernel.references.values() if item.source is ReadKind.MEMBER), None)
        if entry is None:
            return str(len(kernel.outputs))
        return f'{len(kernel.outputs)} * L[{2 * self._get_slot(entry) + 1}]'

    def _get_pair_block(
        self,
        kernel: LawKernel,
        selected: list[tuple[int, _Output]],
        *,
        first: str,
        second: str,
        second_positions: str,
        depth: int,
    ) -> list[str]:
        """Return the lines that add the outputs of one pair orientation to accumulators.

        They are added within the cutoff.
        """
        pairs = self._get_pair_search_of(kernel)
        assert pairs.first is not None
        assert pairs.second is not None
        pad = INDENT * depth
        lines = []
        for column in range(pairs.first.columns):
            lines.append(f'{pad}_d{column}_ = positions_a[{first}, {column}] - {second_positions}[{second}, {column}]')
            if pairs.period is not None:
                lines.append(f'{pad}_d{column}_ -= PERIOD * np.rint(_d{column}_ / PERIOD)')
        distance = ' + '.join(f'_d{column}_ * _d{column}_' for column in range(pairs.first.columns))
        lines.append(f'{pad}if {distance} <= _cutoff_ * _cutoff_:')

        def read(item: Expression) -> str:
            reference = kernel.references[item]
            if NumbaPrinter._is_shared(reference):
                return str(item)
            if reference.source is ReadKind.SECOND and reference.is_state and reference.entry == pairs.second:
                return f'positions_a[{first}, {reference.column}] - _d{reference.column}_'
            member = first if reference.source is ReadKind.FIRST else second
            return f'{NumbaPrinter._get_vector(reference)}[{self._get_index(reference, member)}]'

        body, values = self._emit_values([output for _, output in selected], read, depth + 1)
        lines += body
        lines += [
            f'{INDENT * (depth + 1)}_acc{index}_ += {value}' for (index, _), value in zip(selected, values, strict=True)
        ]
        return lines

    def _get_pair_loop(
        self,
        kernel: LawKernel,
        outputs: list[tuple[int, _Output]],
        loop: str,
        same: bool,
    ) -> list[str]:
        """Return the lines of one loop over members and neighbours.

        The loop accumulates pair outputs. The loop over `_a_` runs over the first members and computes the outputs of
        first members with `first=_a_` and `second=_n_`. The outputs of second members are computed with `first=_n_` and
        `second` the loop member, either in the same loop for pairs inside one group or in a loop over `_b_` for two
        groups.
        """
        cells = 'a' if same or loop == '_b_' else 'b'
        own = 'a' if loop == '_a_' else 'b'
        second_positions = 'positions_a' if same else 'positions_b'
        pairs = self._get_pair_search_of(kernel)
        assert pairs.first is not None
        assert pairs.second is not None
        n_dim = pairs.first.columns
        lines = [f'{INDENT}for _i_ in prange(rows_{loop}):', f'{INDENT * 2}{loop} = order_{own}[_i_]']
        lines += [f'{INDENT * 2}_acc{index}_ = 0.0' for index, _ in outputs]
        for dimension in range(n_dim):
            value = f'positions_{own}[{loop}, {dimension}]'
            lines.append(f'{INDENT * 2}_c{dimension}_ = _cell_coordinate({value}, {dimension}, shape_{cells}, _box_)')
        depth = 2
        for dimension in range(n_dim):
            pad = INDENT * depth
            counts = f'shape_{cells}[0][{dimension}]'
            lines.append(f'{pad}for _o{dimension}_ in range(-1, 2):')
            if pairs.period is not None:
                lines += [
                    (
                        f'{pad}{INDENT}if (_o{dimension}_ == -1 and {counts} < 3) or '
                        f'(_o{dimension}_ == 1 and {counts} < 2):'
                    ),
                    f'{pad}{INDENT * 2}continue',
                    f'{pad}{INDENT}_g{dimension}_ = (_c{dimension}_ + _o{dimension}_) % {counts}',
                ]
            else:
                lines += [
                    f'{pad}{INDENT}_g{dimension}_ = _c{dimension}_ + _o{dimension}_',
                    f'{pad}{INDENT}if _g{dimension}_ < 0 or _g{dimension}_ >= {counts}:',
                    f'{pad}{INDENT * 2}continue',
                ]
            depth += 1
        pad = INDENT * depth
        flat = ' + '.join(f'_g{dimension}_ * strides_{cells}[{dimension}]' for dimension in range(n_dim))
        lines += [
            f'{pad}_cell_ = {flat}',
            f'{pad}for _k_ in range(starts_{cells}[_cell_], starts_{cells}[_cell_ + 1]):',
            f'{pad}{INDENT}_n_ = order_{cells}[_k_]',
        ]
        base = depth + 1
        if same:
            lines += [f'{INDENT * base}if _n_ == _a_:', f'{INDENT * (base + 1)}continue']
        firsts, seconds = self._get_by_end(outputs)
        for selected, first, second, condition in ((firsts, '_a_', '_n_', '>'), (seconds, '_n_', loop, '<')):
            if not selected:
                continue
            depth = base
            if same:
                lines.append(f'{INDENT * base}if _n_ {condition} _a_:')
                depth = base + 1
            lines += self._get_pair_block(
                kernel,
                selected,
                first=first,
                second=second,
                second_positions=second_positions,
                depth=depth,
            )
        lines += [
            f'{INDENT * 2}out[{self._get_index(self._get_target_of(output), loop)}] += _acc{index}_'
            for index, output in outputs
        ]
        return lines

    @staticmethod
    def _get_written(output: _Output, index: str, value: str, mode: str) -> str:
        """Return the line that writes the value of an output.

        It adds or assigns the value, or adds the change of a combined output.
        """
        if mode == 'add':
            return f'{INDENT * 2}out[{index}] += {value}'
        if output.combined:
            return f'{INDENT * 2}out[{index}] += ({value}) - x[{index}]'
        return f'{INDENT * 2}out[{index}] = {value}'

    def _get_reduced(self, output: _Output, index: str, value: str) -> str:
        """Return the line that adds the share of the row `_m_` of an output to its member.

        The output is one that reduces over rows.
        """
        counts = np.asarray(output.counts, dtype=np.int64)
        digest = hashlib.sha256(counts.tobytes()).hexdigest()[:16]
        count = f'L[_L{2 * self._get_data_slot(f"__counts_{digest}", counts)}_ + _m_]'
        if output.reduce == 'sum':
            return f'{INDENT * 2}out[{index}] += ({value}) - x[{index}] / {count}'
        return f'{INDENT * 2}out[{index}] += (({value}) - x[{index}]) / {count}'

    def _get_member_written(self, output: _Output, value: str, mode: str) -> str:
        """Return the line that writes an output value of a member kernel.

        It writes it for the row `_m_`.
        """
        target = self._get_target_of(output)
        member = '_m_' if target.source is ReadKind.MEMBER else None
        member = self._get_gathered_member(target) if NumbaPrinter._is_gathered(target) else member
        if output.reduce is not None:
            return self._get_reduced(output, self._get_index(target, member), value)
        return NumbaPrinter._get_written(output, self._get_index(target, member), value, mode)

    def _get_member_kernel(self, kernel: LawKernel, name: str, mode: str, parallel: bool) -> None:
        """Add the source of a kernel evaluated once per member.

        The kernel adds, assigns, or concatenates outputs.
        """
        member_entry = next(
            (reference.entry for reference in kernel.references.values() if reference.source is ReadKind.MEMBER),
            None,
        )
        gathered = any(NumbaPrinter._is_gathered(reference) for reference in kernel.references.values())
        rows = f'_L{2 * self._get_slot(member_entry) + 1}_' if member_entry is not None else '1'
        rows = str(kernel.rows) if gathered and member_entry is None else rows
        lines = [
            f'@njit(cache=CACHE, parallel={parallel and not gathered})',
            f'def {name}(t, x, p, L, out, offset):',
            f'{INDENT}rows = {rows}',
        ]

        lines += self._get_single_reads(kernel, kernel.outputs)

        def read_single(item: Expression) -> str:
            reference = kernel.references[item]
            if NumbaPrinter._is_shared(reference):
                return str(item)
            if NumbaPrinter._is_gathered(reference):
                member = self._get_gathered_member(reference)
                return f'{NumbaPrinter._get_vector(reference)}[{self._get_index(reference, member)}]'
            if reference.source is ReadKind.NEIGHBOR:
                read = reference.shifted
                if read.sizes is None or read.steps is None:
                    error_msg = f'The neighbour read of {reference.entry.name} is not on a lattice.'
                    raise ValidationError(error_msg)
                return (
                    f'_neighbor_value({NumbaPrinter._get_vector(reference)}, _m_, '
                    f'(_L{2 * self._get_slot(reference.entry)}_, '
                    f'{reference.entry.columns}, {reference.column}), ({tuple(read.sizes)}, {tuple(read.steps)}), '
                    f'({read.mode}, {float(read.ghost or 0.0)}))'
                )
            return f'{NumbaPrinter._get_vector(reference)}[{self._get_index(reference, '_m_')}]'

        sums = [
            index
            for index, output in enumerate(kernel.outputs)
            if output.target is not None and output.target.source is ReadKind.SINGLE and mode == 'add'
        ]
        lines += [f'{INDENT}_sum{index}_ = 0.0' for index in sums]
        lines.append(f'{INDENT}for _m_ in prange(rows):')
        body, values = self._emit_values(kernel.outputs, read_single, 2)
        lines += body
        for index, (output, value) in enumerate(zip(kernel.outputs, values, strict=True)):
            if mode == 'concatenate':
                lines.append(f'{INDENT * 2}out[offset + {index} * rows + _m_] = {value}')
            elif index in sums:
                lines.append(f'{INDENT * 2}_sum{index}_ += {value}')
            else:
                lines.append(self._get_member_written(output, value, mode))
        for index in sums:
            target = self._get_target_of(kernel.outputs[index])
            lines.append(f'{INDENT}out[{self._get_index(target, None)}] += _sum{index}_')
        lines.append(f'{INDENT}return offset + {len(kernel.outputs)} * rows')
        self.code_ += ['', '', *NumbaPrinter._hoist_layout(lines)]

    def _add_pair_kernel(self, kernel: LawKernel, name: str, parallel: bool) -> None:
        """Add the source of a pair kernel that sums pair outputs over neighbours.

        The neighbours are found in the bounded cell grids.
        """
        pairs = self._get_pair_search_of(kernel)
        assert pairs.first is not None
        assert pairs.second is not None
        same = pairs.first == pairs.second
        columns = pairs.first.columns
        assert pairs.cutoff is not None
        if isinstance(pairs.cutoff, float):
            read = repr(pairs.cutoff)
        else:
            read = f'p[{self._get_index(Reference(pairs.cutoff, is_state=False, column=0), None)}]'
        lines = [
            f'@njit(cache=CACHE, parallel={parallel})',
            f'def {name}(t, x, p, L, out, offset):',
            f'{INDENT}_cutoff_ = {read}',
            f'{INDENT}_box_ = (np.full({columns}, PERIOD), PERIODIC)',
        ]
        for label, entry in (('a', pairs.first), ('b', pairs.second)) if not same else (('a', pairs.first),):
            start, rows = f'_L{2 * self._get_slot(entry)}_', f'_L{2 * self._get_slot(entry) + 1}_'
            cells = ', '.join(f'{part}_{label}' for part in ('shape', 'strides', 'starts', 'order'))
            positions = f'x[{start} : {start} + rows__{label}_ * {columns}].reshape((rows__{label}_, {columns}))'
            lines += [
                f'{INDENT}rows__{label}_ = {rows}',
                f'{INDENT}positions_{label} = {positions}',
                f'{INDENT}{cells} = _build_grid(positions_{label}, _cutoff_, _box_)',
            ]
        lines += self._get_single_reads(kernel, kernel.outputs)
        outputs = list(enumerate(kernel.outputs))
        if same:
            lines += self._get_pair_loop(kernel, outputs, '_a_', same=True)
        else:
            firsts, seconds = self._get_by_end(outputs)
            if firsts:
                lines += self._get_pair_loop(kernel, firsts, '_a_', same=False)
            if seconds:
                lines += self._get_pair_loop(kernel, seconds, '_b_', same=False)
        lines.append(f'{INDENT}return offset')
        period = pairs.period if pairs.period is not None else 1.0
        text = '\n'.join(NumbaPrinter._hoist_layout(lines)).replace('PERIODIC', str(pairs.period is not None))
        text = text.replace('PERIOD', repr(float(period)))
        self.code_ += ['', '', text]

    def _get_edge_kernel(self, kernel: LawKernel, name: str, mode: str) -> None:
        """Add the source of a kernel evaluated once per edge.

        Its laws read the ends and the edge member.
        """
        search = kernel.pairs
        assert search is not None
        assert search.method == 'edges'
        rows, ends = self._get_edge_rows(search)
        lines = ['@njit(cache=CACHE)', f'def {name}(t, x, p, L, out, offset):', f'{INDENT}rows = {rows}']
        lines += self._get_single_reads(kernel, kernel.outputs)
        members = {ReadKind.MEMBER: '_m_', ReadKind.FIRST: '_a_', ReadKind.SECOND: '_b_'}

        def read(item: Expression) -> str:
            reference = kernel.references[item]
            if NumbaPrinter._is_shared(reference):
                return str(item)
            return f'{NumbaPrinter._get_vector(reference)}[{self._get_index(reference, members[reference.source])}]'

        sums = [
            index
            for index, output in enumerate(kernel.outputs)
            if output.target is not None and output.target.source is ReadKind.SINGLE and mode == 'add'
        ]
        lines += [f'{INDENT}_sum{index}_ = 0.0' for index in sums]
        lines += [f'{INDENT}for _m_ in range(rows):', *ends]
        body, values = self._emit_values(kernel.outputs, read, 2)
        lines += body
        for index, (output, value) in enumerate(zip(kernel.outputs, values, strict=True)):
            if mode == 'concatenate':
                lines.append(f'{INDENT * 2}out[offset + {index} * rows + _m_] = {value}')
            elif index in sums:
                lines.append(f'{INDENT * 2}_sum{index}_ += {value}')
            else:
                target = output.target
                assert target is not None
                lines.append(
                    NumbaPrinter._get_written(output, self._get_index(target, members[target.source]), value, mode),
                )
        for index in sums:
            target = self._get_target_of(kernel.outputs[index])
            lines.append(f'{INDENT}out[{self._get_index(target, None)}] += _sum{index}_')
        lines.append(f'{INDENT}return offset + {len(kernel.outputs)} * rows')
        self.code_ += ['', '', *NumbaPrinter._hoist_layout(lines)]

    def _add_entry_function(
        self,
        name: str,
        kernels: list[str],
        mode: str,
        size_expression: str,
        *,
        reduced: bool,
    ) -> None:
        """Add a top-level function that evaluates the reductions and runs kernels.

        The kernels run into a new output vector.
        """
        start = {'add': 'np.zeros(x.size)', 'assign': 'x.copy()', 'concatenate': f'np.empty({size_expression})'}[mode]
        lines = [
            '@njit(cache=CACHE)',
            f'def {name}(t, x, p, L):',
            *([f'{INDENT}p = _reduce(t, x, p, L)'] if reduced else []),
            f'{INDENT}out = {start}',
            f'{INDENT}offset = 0',
        ]
        lines += [f'{INDENT}offset = {kernel}(t, x, p, L, out, offset)' for kernel in kernels]
        lines.append(f'{INDENT}return out')
        self.code_ += ['', '', *lines]

    def _get_reduction_read(self, name: str, read: _Read, index: int) -> str:
        """Return the line that reads one symbol of a reduction.

        It reads it for the member `_m_`, or once for a shared value.
        """
        vector = 'x' if read.is_state else 'p'
        if read.entry is None:
            array = f'_set{index}_{name}_'
            self.functions_[array] = np.asarray(read.index, dtype=np.int64)
            return f'{name} = {vector}[{array}[_m_]]'
        start = f'_L{2 * self._get_slot(read.entry)}_'
        if read.per_member:
            return f'{name} = {vector}[{start} + _m_ * {read.stride} + {read.column}]'
        return f'{name} = {vector}[{start} + {read.column}]'

    def _get_reduction_rows(self, reduction: ReductionKernel) -> str:
        """Return the code of the number of members a reduction reduces over."""
        if reduction.members is not None:
            return f'_L{2 * self._get_slot(reduction.members) + 1}_'
        return str(reduction.size)

    def _get_reduction_loop(
        self,
        reduction: ReductionKernel,
        index: int,
        body: list[str],
        *,
        parallel: bool,
    ) -> list[str]:
        """Return a loop over the reduced members that reads their symbols and runs a body."""
        reads = [
            f'{INDENT * 2}{self._get_reduction_read(str(item), read, index)}'
            for item, read in reduction.reads.items()
            if read.per_member
        ]
        condition = reduction.condition if reduction.condition is not None else 1
        printer = ExpressionPrinter('scalar', prefix=f'_r{index}cse').prepare()
        assignments, codes = self._get_printed(printer, [reduction.argument, condition])
        loop = 'prange' if parallel else 'range'
        return [
            f'{INDENT}for _m_ in {loop}(_n{index}_):',
            *reads,
            *(f'{INDENT * 2}{name} = {code}' for name, code in assignments),
            f'{INDENT * 2}_a_ = {codes[0]}',
            f'{INDENT * 2}_c_ = {codes[1]}',
            *(f'{INDENT * 2}{line}' for line in body),
        ]

    def _get_shaped_weights_lines(
        self,
        reduction: ReductionKernel,
        weights: _Read,
        index: int,
        count: str,
    ) -> list[str]:
        """Return the lines of a reduction weighted by a shaped parameter.

        The reduction is a product with its row-major block.
        """
        entry = weights.entry if weights.entry is not None else reduction.entry
        readers, size = entry.shape
        vector = 'x' if weights.is_state else 'p'
        start, block = f'_L{2 * self._get_slot(reduction.entry)}_', f'_L{2 * self._get_slot(entry)}_'
        cnt = f'_cnt{index}_'
        lines = [f'{INDENT}_values{index}_ = np.empty(_n{index}_)']
        body = [f'_values{index}_[_m_] = _a_ if _c_ else 0.0', count]
        lines += self._get_reduction_loop(reduction, index, body, parallel=True)
        divisor = f' / {cnt} if {cnt} > 0.0 else 0.0' if reduction.kind == 'mean' else ''
        return [
            *lines,
            f'{INDENT}for _i_ in prange({readers}):',
            f'{INDENT * 2}_s_ = 0.0',
            f'{INDENT * 2}for _k_ in range({size}):',
            f'{INDENT * 3}_s_ += {vector}[{block} + _i_ * {size} + _k_] * _values{index}_[_k_]',
            f'{INDENT * 2}p[{start} + _i_] = _s_{divisor}',
        ]

    def _log_sum_exp_lines(self, reduction: ReductionKernel, index: int, start: str) -> list[str]:
        """Return the lines of a log-sum-exp reduction.

        It is a sum of exponentials shifted by the largest value.
        """
        acc, cnt, top = f'_acc{index}_', f'_cnt{index}_', f'_top{index}_'
        largest = [
            f'if _c_ and ({cnt} == 0.0 or _a_ > {top}):',
            f'{INDENT}{top} = _a_',
            f'{cnt} += 1.0 if _c_ else 0.0',
        ]
        shifted = [f'{acc} += np.exp(_a_ - {top}) if _c_ else 0.0']
        return [
            f'{INDENT}{top} = 0.0',
            *self._get_reduction_loop(reduction, index, largest, parallel=False),
            *self._get_reduction_loop(reduction, index, shifted, parallel=True),
            f'{INDENT}p[{start}] = {top} + np.log({acc}) if {cnt} > 0.0 else 0.0',
        ]

    def _get_reduction_lines(self, reduction: ReductionKernel, index: int) -> list[str]:
        """Return the lines that compute one reduction into the extended parameter vector."""
        start = f'_L{2 * self._get_slot(reduction.entry)}_'
        acc, cnt = f'_acc{index}_', f'_cnt{index}_'
        lines = [f'{INDENT}_n{index}_ = {self._get_reduction_rows(reduction)}']
        lines += [
            f'{INDENT}{self._get_reduction_read(str(item), read, index)}'
            for item, read in reduction.reads.items()
            if not read.per_member
        ]
        lines += [f'{INDENT}{acc} = 0.0', f'{INDENT}{cnt} = 0.0']
        sums = [f'{acc} += _a_ if _c_ else 0.0', f'{cnt} += 1.0 if _c_ else 0.0']
        mean = f'({acc} / {cnt} if {cnt} > 0.0 else 0.0)'
        if isinstance(reduction.weights, _Read):
            return lines + self._get_shaped_weights_lines(reduction, reduction.weights, index, sums[1])
        if reduction.weights is not None:
            weights = scipy.sparse.csr_array(reduction.weights)
            for part in ('indptr', 'indices', 'data'):
                self.functions_[f'_w{index}_{part}_'] = np.asarray(getattr(weights, part))
            lines.append(f'{INDENT}_values{index}_ = np.empty(_n{index}_)')
            body = [f'_values{index}_[_m_] = _a_ if _c_ else 0.0', sums[1]]
            lines += self._get_reduction_loop(reduction, index, body, parallel=True)
            divisor = f' / {cnt} if {cnt} > 0.0 else 0.0' if reduction.kind == 'mean' else ''
            lines += [
                f'{INDENT}for _i_ in prange({weights.shape[0]}):',
                f'{INDENT * 2}_s_ = 0.0',
                f'{INDENT * 2}for _k_ in range(_w{index}_indptr_[_i_], _w{index}_indptr_[_i_ + 1]):',
                f'{INDENT * 3}_s_ += _w{index}_data_[_k_] * _values{index}_[_w{index}_indices_[_k_]]',
                f'{INDENT * 2}p[{start} + _i_] = _s_{divisor}',
            ]
            return lines
        if reduction.kind in {'max', 'min'}:
            better = '>' if reduction.kind == 'max' else '<'
            body = [
                f'if _c_ and ({cnt} == 0.0 or _a_ {better} {acc}):',
                f'{INDENT}{acc} = _a_',
                f'{cnt} += 1.0 if _c_ else 0.0',
            ]
            lines += self._get_reduction_loop(reduction, index, body, parallel=False)
            return [*lines, f'{INDENT}p[{start}] = {acc}']
        if reduction.kind == 'logsumexp':
            return lines + self._log_sum_exp_lines(reduction, index, start)
        lines += self._get_reduction_loop(reduction, index, sums, parallel=True)
        if reduction.kind == 'var':
            lines.append(f'{INDENT}_mean{index}_ = {mean}')
            lines.append(f'{INDENT}_sq{index}_ = 0.0')
            body = [f'_sq{index}_ += (_a_ - _mean{index}_) ** 2 if _c_ else 0.0']
            lines += self._get_reduction_loop(reduction, index, body, parallel=True)
            return [*lines, f'{INDENT}p[{start}] = _sq{index}_ / {cnt} if {cnt} > 0.0 else 0.0']
        value = {'sum': acc, 'count': cnt, 'mean': mean}[reduction.kind]
        return [*lines, f'{INDENT}p[{start}] = {value}']

    def _get_shared_search_lines(
        self,
        reduction: NeighborhoodKernel,
        index: int,
        searches: dict[str, int],
    ) -> list[str]:
        """Return the lines that find the neighbours of every member.

        They reuse an earlier search of the same members.

        A metric search reads only the state, which no reduction changes, so the same search finds the same neighbours
        within one call of `_reduce`. The reductions of the components of a vector, for example, search once. The
        searches maps the code of every metric search, with its index left out, to the index of its rows.

        Args:
            reduction:
                The neighbourhood reduction.

            index:
                The index of the reduction.

            searches:
                The earlier metric searches of the function, updated with this one.

        Returns:
            lines:
                The lines that give the rows `_ip<k>_` and neighbours `_ix<k>_`.
        """
        lines = self._search_lines(reduction, index)
        if reduction.search.method != 'metric':
            return lines
        key = re.sub(rf'\b(_[a-z]+){index}_', r'\1_', '\n'.join(lines))
        if key not in searches:
            searches[key] = index
            return lines
        earlier = searches[key]
        return [f'{INDENT}_ip{index}_, _ix{index}_ = _ip{earlier}_, _ix{earlier}_']

    def _search_lines(self, reduction: NeighborhoodKernel, index: int) -> list[str]:
        """Return the lines that find the neighbours of every member.

        They give rows `_ip<k>_` and neighbours `_ix<k>_`.
        """
        search = reduction.search
        if search.method == 'static':
            assert search.indptr is not None
            assert search.indices is not None
            rows = self._get_data_slot(f'__neighbours_{index}_indptr', search.indptr)
            neighbours = self._get_data_slot(f'__neighbours_{index}_indices', search.indices)
            lines = [
                f'{INDENT}_ip{index}_ = L[_L{2 * rows}_ : _L{2 * rows}_ + _L{2 * rows + 1}_]',
                f'{INDENT}_ix{index}_ = L[_L{2 * neighbours}_ : _L{2 * neighbours}_ + _L{2 * neighbours + 1}_]',
            ]
            if search.edges is not None:
                edges = self._get_data_slot(f'__neighbours_{index}_edges', search.edges)
                lines.append(f'{INDENT}_ie{index}_ = L[_L{2 * edges}_ : _L{2 * edges}_ + _L{2 * edges + 1}_]')
            return lines
        if search.method == 'edge_rows':
            assert search.source is not None
            assert search.target is not None
            assert search.active is not None
            starts = ', '.join(
                f'_L{2 * self._get_slot(entry)}_' for entry in (search.source, search.target, search.active)
            )
            call = (
                f'_edge_neighbours(p, ({starts}), _L{2 * self._get_slot(search.source) + 1}_, {search.size}, '
                f'({search.directed}, {search.center}))'
            )
            return [f'{INDENT}_ip{index}_, _ix{index}_, _ie{index}_ = {call}']
        assert search.method == 'metric'
        assert search.positions is not None
        assert search.neighbourhood is not None
        placed = search.positions if isinstance(search.positions, tuple) else (search.positions,)
        columns = sum(entry.columns for entry in placed)
        periods = search.periods if search.periods is not None else (1.0,) * columns
        periodic = search.periods is not None
        views = [
            f'x[_L{2 * self._get_slot(entry)}_ : _L{2 * self._get_slot(entry)}_ + {reduction.size} * {entry.columns}]'
            f'.reshape(({reduction.size}, {entry.columns}))'
            for entry in placed
        ]
        positions = views[0] if len(views) == 1 else f'np.hstack(({", ".join(views)}))'
        lines = [
            f'{INDENT}_pos{index}_ = {positions}',
            f'{INDENT}_per{index}_ = np.array([{", ".join(repr(float(item)) for item in periods)}])',
        ]
        neighbourhood = search.neighbourhood
        center = neighbourhood._get_center()
        if neighbourhood.kind == 'delaunay':
            error_msg = 'Delaunay neighbourhoods triangulate with SciPy, so they run on the NumPy backend, not Numba.'
            raise BackendError(error_msg)
        radius = neighbourhood._get_setting('radius') if neighbourhood.kind == 'radius' else None
        if neighbourhood.kind == 'nearest':
            k = neighbourhood._get_setting('k')
            call = f'_nearest_neighbours(_pos{index}_, {k}, _per{index}_, {periodic}, {center})'
            return [*lines, f'{INDENT}_ip{index}_, _ix{index}_ = {call}']
        if not neighbourhood._is_cone():
            call = f'_radius_neighbours(_pos{index}_, {radius!r}, _per{index}_, {periodic}, {center})'
            return [*lines, f'{INDENT}_ip{index}_, _ix{index}_ = {call}']
        direction = search.direction
        assert direction is not None
        first = f'_L{2 * self._get_slot(direction.entry)}_'
        held = 'x' if direction.is_state else 'p'
        if direction.angle:
            lines += [
                f'{INDENT}_dr{index}_ = np.empty(({reduction.size}, 2))',
                f'{INDENT}for _i_ in range({reduction.size}):',
                f'{INDENT * 2}_dr{index}_[_i_, 0] = math.cos({held}[{first} + _i_])',
                f'{INDENT * 2}_dr{index}_[_i_, 1] = math.sin({held}[{first} + _i_])',
            ]
        else:
            lines.append(
                f'{INDENT}_dr{index}_ = {held}[{first} : {first} + {reduction.size} * {columns}].reshape('
                f'({reduction.size}, {columns}))',
            )
        cosine = repr(float(np.cos(neighbourhood._get_number('angle'))))
        call = (
            f'_cone_neighbours(_pos{index}_, _dr{index}_, ({radius!r}, {cosine}), (_per{index}_, {periodic}), '
            f'{center})'
        )
        return [*lines, f'{INDENT}_ip{index}_, _ix{index}_ = {call}']

    def _get_pair_read_code(self, reduction: NeighborhoodKernel, item: Expression, index: int) -> str:
        """Return the code of one symbol of a neighbourhood reduction.

        It is the code for the reader `_i_` and the neighbour `_j_`.
        """
        pair = reduction.reads[item]
        read = pair.read
        vector = 'x' if read.is_state else 'p'
        assert read.entry is not None
        start = f'_L{2 * self._get_slot(read.entry)}_'
        if pair.side == 'shared':
            return f'{vector}[{start} + {read.column}]'
        member = {'reader': '_i_', 'edge': f'_ie{index}_[_e_]', 'pair': '_e_'}.get(pair.side, '_j_')
        if pair.position is not None:
            member = f'_j{pair.position}_'
        if pair.table is not None:
            slot = self._get_data_slot(f'__neighbours_{index}_{item}', pair.table)
            member = f'L[_L{2 * slot}_ + _j_]'
        value = f'{vector}[{start} + {member} * {read.stride} + {read.column}]'
        if not pair.image:
            return value
        search = reduction.search
        assert search.method == 'metric'
        assert search.positions is not None
        assert search.neighbourhood is not None
        assert search.periods is not None
        period = repr(float(search.periods[read.column if pair.axis is None else pair.axis]))
        own = f'{vector}[{start} + _i_ * {read.stride} + {read.column}]'
        del index
        return f'{own} - (({own} - {value}) - {period} * np.rint(({own} - {value}) / {period}))'

    def _get_component_lines(
        self,
        reduction: NeighborhoodKernel,
        index: int,
        assignments: Sequence[tuple[str, str]],
        active: str,
    ) -> list[str]:
        """Return the lines that collect the active pairs of every member.

        They also write the values of their components.
        """
        sides = {item: reduction.reads[item].side for item in reduction.symbols}
        readers = [item for item in reduction.symbols if sides[item] == 'reader']
        others = [item for item in reduction.symbols if sides[item] in {'other', 'edge', 'pair'}]
        firsts, seconds, count = f'_cf{index}_', f'_cs{index}_', f'_cn{index}_'
        target = f'_L{2 * self._get_slot(reduction.entry)}_'
        size = reduction.size
        call = f'_component_values({size}, {firsts}, {seconds}, {count}, {COMPONENT_KINDS[reduction.kind]})'
        return [
            f'{INDENT}{firsts} = np.empty(_ip{index}_[{size}], dtype=np.int64)',
            f'{INDENT}{seconds} = np.empty(_ip{index}_[{size}], dtype=np.int64)',
            f'{INDENT}{count} = 0',
            f'{INDENT}for _i_ in range({size}):',
            *(f'{INDENT * 2}{item} = {self._get_pair_read_code(reduction, item, index)}' for item in readers),
            f'{INDENT * 2}for _e_ in range(_ip{index}_[_i_], _ip{index}_[_i_ + 1]):',
            f'{INDENT * 3}_j_ = _ix{index}_[_e_]',
            *(f'{INDENT * 3}{item} = {self._get_pair_read_code(reduction, item, index)}' for item in others),
            *(f'{INDENT * 3}{name} = {code}' for name, code in assignments),
            f'{INDENT * 3}if {active} != 0.0:',
            f'{INDENT * 4}{firsts}[{count}] = _i_',
            f'{INDENT * 4}{seconds}[{count}] = _j_',
            f'{INDENT * 4}{count} += 1',
            f'{INDENT}p[{target} : {target} + {size}] = {call}',
        ]

    def _get_coefficient_code(self, reduction: NeighborhoodKernel, index: int) -> str:
        """Return the factor of the pair `_e_` of a neighbourhood reduction.

        It is read from the layout when it is an integer.
        """
        coefficients = reduction.coefficients
        if coefficients is None:
            return ''
        if np.array_equal(coefficients, np.rint(coefficients)):
            slot = self._get_data_slot(f'__neighbours_{index}_coefficients', np.rint(coefficients))
            return f' * L[_L{2 * slot}_ + _e_]'
        self.functions_[f'_cf{index}_'] = np.asarray(coefficients, dtype=float)
        return f' * _cf{index}_[_e_]'

    def _get_neighborhood_lines(
        self,
        reduction: NeighborhoodKernel,
        index: int,
        searches: dict[str, int] | None = None,
    ) -> list[str]:
        """Return the lines that compute a neighbourhood reduction of every member.

        They write it into the extended parameters. A search an earlier reduction already ran is reused, as
        `searches` records.
        """
        lines = self._get_shared_search_lines(reduction, index, {} if searches is None else searches)
        sides = {item: reduction.reads[item].side for item in reduction.symbols}
        shared = [item for item in reduction.symbols if sides[item] == 'shared']
        readers = [item for item in reduction.symbols if sides[item] == 'reader']
        others = [item for item in reduction.symbols if sides[item] in {'other', 'edge', 'pair'}]
        lines += [f'{INDENT}{item} = {self._get_pair_read_code(reduction, item, index)}' for item in shared]
        printer = ExpressionPrinter('scalar', prefix=f'_n{index}cse').prepare()
        assignments, codes = self._get_printed(printer, [reduction.argument, reduction.weight])
        kind = reduction.kind
        if kind in COMPONENT_KINDS:
            return lines + self._get_component_lines(reduction, index, assignments, codes[0])
        acc, weights, found, sets = f'_acc{index}_', f'_ws{index}_', f'_found{index}_', f'_sets{index}_'
        if kind == 'argmax':
            accumulate = [
                f'if not {found} or _w_ > {weights}:',
                f'{INDENT}{acc} = _a_',
                f'{INDENT}{weights} = _w_',
                f'{INDENT}{found} = True',
            ]
            value = f'{acc} if {found} else 0.0'
        elif kind in {'max', 'min'}:
            better = '>' if kind == 'max' else '<'
            accumulate = [
                '_v_ = _w_ * _a_',
                f'if not {found} or _v_ {better} {acc}:',
                f'{INDENT}{acc} = _v_',
                f'{INDENT}{found} = True',
            ]
            value = f'{acc} if {found} else 0.0'
        elif kind == 'count':
            accumulate = [f'{acc} += _w_ * (1.0 if _a_ != 0.0 else 0.0)']
            value = acc
        else:
            accumulate = [f'{acc} += _w_ * _a_', f'{weights} += _w_', f'{sets} += 1']
            count = f'(_ip{index}_[_i_ + 1] - _ip{index}_[_i_])' if reduction.hyperedge is None else sets
            value = {
                'sum': acc,
                'mean': f'{acc} / {count} if {count} > 0 else 0.0',
                'normalized-mean': f'{acc} / {weights} if {weights} != 0.0 else 0.0',
            }[kind]
        target = f'_L{2 * self._get_slot(reduction.entry)}_'
        loops = (
            self._set_loops(reduction, index) if reduction.hyperedge is not None else self._get_neighbour_loop(index)
        )
        depth = INDENT * (len(loops) // 2 + 2)
        lines += [
            f'{INDENT}for _i_ in prange({reduction.size}):',
            *(f'{INDENT * 2}{item} = {self._get_pair_read_code(reduction, item, index)}' for item in readers),
            f'{INDENT * 2}{acc} = 0.0',
            f'{INDENT * 2}{weights} = 0.0',
            f'{INDENT * 2}{found} = False',
            f'{INDENT * 2}{sets} = 0',
            *(f'{INDENT * 2}{line}' for line in loops),
            *(f'{depth}{item} = {self._get_pair_read_code(reduction, item, index)}' for item in others),
            *(f'{depth}{name} = {code}' for name, code in assignments),
            f'{depth}_a_ = {codes[0]}',
            f'{depth}_w_ = {codes[1]}{self._get_coefficient_code(reduction, index)}',
            *(f'{depth}{line}' for line in accumulate),
            f'{INDENT * 2}p[{target} + _i_] = {value}',
        ]
        return lines

    @staticmethod
    def _get_neighbour_loop(index: int) -> list[str]:
        """Return the lines of the loop over the neighbours `_j_` of the member `_i_`.

        The neighbour is the pair `_e_`.
        """
        return [f'for _e_ in range(_ip{index}_[_i_], _ip{index}_[_i_ + 1]):', f'{INDENT}_j_ = _ix{index}_[_e_]']

    @staticmethod
    def _set_loops(reduction: NeighborhoodKernel, index: int) -> list[str]:
        """Return the lines of the nested loops over the neighbour sets of member `_i_`.

        The neighbours of a set are `_j0_`, `_j1_`, and so on, in increasing neighbour order, so every set is visited
        once and reduced as it is visited.
        """
        assert reduction.hyperedge is not None
        lines = []
        start = f'_ip{index}_[_i_]'
        for position in range(reduction.hyperedge - 1):
            indent = INDENT * position
            lines += [
                f'{indent}for _e{position}_ in range({start}, _ip{index}_[_i_ + 1]):',
                f'{indent}{INDENT}_j{position}_ = _ix{index}_[_e{position}_]',
            ]
            start = f'_e{position}_ + 1'
        return lines

    def _reduce_function(self, reductions: _ReductionSchedule, parallel: bool) -> None:
        """Add the function that returns the parameter vector extended with reductions.

        It is extended with every reduction. The reductions are evaluated in dependency order.
        """
        extents = [
            f'_L{2 * self._get_slot(item.entry)}_ + _L{2 * self._get_slot(item.entry) + 1}_ * {item.entry.columns}'
            for item in reductions.steps
        ]
        size = extents[0] if len(extents) == 1 else f'max({", ".join(extents)})'
        lines = [
            f'@njit(cache=CACHE, parallel={parallel})',
            'def _reduce(t, x, p0, L):',
            f'{INDENT}p = np.empty({size})',
            f'{INDENT}p[: p0.size] = p0',
        ]
        searches: dict[str, int] = {}
        for index, reduction in enumerate(reductions.steps):
            if isinstance(reduction, NeighborhoodKernel):
                lines += self._get_neighborhood_lines(reduction, index, searches)
            else:
                lines += self._get_reduction_lines(reduction, index)
        lines.append(f'{INDENT}return p')
        self.code_ += ['', '', *NumbaPrinter._hoist_layout(lines)]
