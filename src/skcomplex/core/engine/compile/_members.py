"""Rewrite reads of other members of a group as reads of their positions."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import defaultdict

from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws import BaseLaw, JumpLaw, NoiseLaw, RateLaw, UpdateLaw
from ...components.laws.utils import shift_member
from ...components.spaces import LatticeSpace, Neighborhood
from ...components.spaces._lattice import BOUNDARIES
from ...errors import ValidationError
from .._enums import ReadKind
from .._utils import domain_of, symbol, vector
from ..problems._draw_recorder import _Draw
from ..problems._kernel_scope import KernelScope
from ..problems._law_kernel import LATTICE_BOUNDARIES, MODES
from ..problems._lowered_kernels import _BoundaryLaw
from ..problems._reference import Reference, _NeighborRead
from ._base import BaseLowering, BasePass
from ._compilation import Compilation

SHIFT = 'shift_member'


class MemberLowering(BaseLowering[list[BaseLaw], list[BaseLaw]]):
    """A lowering that rewrites reads of other members of a group by their offset.

    A law of a group may read the member next to the one it changes, such as the car ahead on a road or the next site of
    a ring of oscillators. This lowering rewrites every such read as a read through a table that gives, for every
    member, the position of the member at that offset. A parameter of a single element or interaction is the same for
    every member and stays as it is. It serves the cars of a road, the sites of a ring, and the neurons of a chain.

    Read more in the user guide, under Extend the library.

    Args:
        scope:
            The kernel scope of the component, which `_apply_references` replaces by a copy with the offset reads.

    Attributes:
        time_:
            The time symbol.

        shifted_:
            The member symbol, offset, boundary, and fill that every offset read reads.

    See Also:
        MemberShiftPass: The pass that runs this lowering.
        DrawLowering: Reads draws of other members too.

    Examples:
        >>> from skcomplex.core.engine.compile._members import MemberLowering
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
        >>> compilation = PassCompiler().prepare(LotkaVolterraSystem()).compilation_
        >>> MemberLowering(compilation.scopes[0][0]).prepare(compilation).time_
        t
    """

    time_: Expression
    shifted_: dict[Expression, tuple[Expression, int, str, float]]

    def __init__(self, scope: KernelScope) -> None:
        self.scope = scope

    def _prepare(self, context: Compilation | None) -> None:
        """Read the time of the compilation and start with no offset reads.

        Args:
            context:
                The compilation.

        Raises:
            ValidationError:
                The compilation has no layout yet.
        """
        super()._prepare(context)
        layout = self.compilation_.layout
        if layout is None:
            error_msg = 'The compilation has no layout yet. Run the layout pass before rewriting member offsets.'
            raise ValidationError(error_msg)
        self.time_ = layout.time
        self.shifted_ = {}
        self._reads: dict[tuple[Expression, int, str, float], Expression] = {}

    def _apply(self, inputs: list[BaseLaw] | None) -> None:
        """Set laws whose member offset reads are lowered to neighbour reads.

        The reads are of the index table of the group. A jump keeps a change whose target is not a symbolic expression,
        such as a request of another formalism.

        Args:
            inputs:
                The laws of the component.
        """
        result: list[BaseLaw] = []
        for law in inputs or []:
            if isinstance(law, JumpLaw) and law.request is not None:
                result.append(JumpLaw(self._lower(law.rate), request=law.request, request_params=law.request_params))
            elif isinstance(law, JumpLaw):
                changes: dict[Expression, float] = defaultdict(float)
                functions: dict[Expression, object] = {}
                for target, increment in law._get_changes().items():
                    key = SR(self._lower(target)) if isinstance(target, Expression) else target
                    if BaseLaw._is_function(increment):
                        functions[key] = increment
                    else:
                        changes[key] += float(SR(increment))
                result.append(JumpLaw(self._lower(law.rate), {**changes, **functions}))
            elif isinstance(law, RateLaw | NoiseLaw | UpdateLaw | _BoundaryLaw):
                result.append(BasePass._get_replaced(law, value=self._lower(law.value)))
            else:
                result.append(law)
        self.lowered_ = result

    def _is_single(self, item: Expression) -> bool:
        """Check whether a symbol is the time or a single element or interaction parameter.

        Such a symbol is alike for all members.
        """
        reference = self.scope.references.get(item)
        single = reference is not None and reference.source is ReadKind.SINGLE and not reference.is_state
        return item == self.time_ or single

    def _shift_draws(self, expression: Expression, offset: int, boundary: str, fill: float) -> Expression:
        """Return an expression with every draw wrapped in a member offset read.

        The lowering of draws reads the wrapped draws.
        """
        draws = _Draw._get_all_in(expression)
        if draws and BasePass._get_calls_of(expression, SHIFT):
            error_msg = (
                f'A law of {self.scope.owner} nests member offsets around a draw. Read a draw at one member offset.'
            )
            raise ValidationError(error_msg)
        calls = {draw.call: shift_member(draw.call, offset, boundary=boundary, fill=fill) for draw in draws}
        return expression.subs(calls) if calls else expression

    def _get_member(self, item: Expression) -> tuple[Expression, int, str | None, float]:
        """Return the member symbol a symbol reads, with its offset, boundary, and fill.

        They are the ones it is already read at.
        """
        if item in self.shifted_:
            return self.shifted_[item]
        reference = self.scope.references.get(item)
        if reference is None or reference.source is not ReadKind.MEMBER:
            name = reference.entry.name if reference is not None else str(item)
            error_msg = (
                f'A law of {self.scope.owner} reads {name} at a member offset, but shift_member reads only states and '
                'parameters of group members, bound through a role.'
            )
            raise ValidationError(error_msg)
        return item, 0, None, 0.0

    def _read(self, base: Expression, offset: int, boundary: str, fill: float) -> Expression:
        """Return the symbol that reads a member symbol at an offset.

        Its reference is registered the first time.
        """
        if not offset:
            return base
        key = (base, offset, boundary, fill)
        if key in self._reads:
            return self._reads[key]
        reference = self.scope.references[base]
        target = symbol(f'{base}__shift{len(self.shifted_)}', domain_of(base))
        read = self._get_neighbor_read(reference.entry.rows, offset, boundary, fill)
        self._add_reference(
            self.scope,
            target,
            Reference(reference.entry, reference.is_state, reference.column, ReadKind.NEIGHBOR, read),
        )
        self.shifted_[target] = key
        self._reads[key] = target
        return target

    def _shift(self, expression: Expression, offset: int, boundary: str, fill: float) -> Expression:
        """Return an expression read at the member at an offset of every member.

        The offset runs along the group order.

        Args:
            expression:
                The expression of member symbols, possibly already read at an offset.

            offset:
                The number of members along the group order.

            boundary:
                `'periodic'`, `'reflecting'`, or `'fixed'`.

            fill:
                The value read past the ends of a fixed boundary.

        Returns:
            shifted:
                The expression in symbols that read the offset members.

        Raises:
            ValidationError:
                The expression reads a single element, two groups, or nests reads with different boundaries. An
                expression of the values of single elements and interactions alone, such as a parameter of a single
                element, reads no member at an offset.
        """
        expression = self._shift_draws(SR(expression), offset, boundary, fill)
        members = {item: self._get_member(item) for item in expression.variables() if not self._is_single(item)}
        values = [item for item in expression.variables() if item != self.time_]
        if offset and values and not members:
            self._get_member(values[0])
        groups = {self.scope.references[base].entry.name.rpartition('.')[0] for base, *_ in members.values()}
        if len(groups) > 1:
            error_msg = (
                f'A law of {self.scope.owner} reads the groups {", ".join(sorted(groups))} at one member offset. '
                'shift_member reads the members of one group.'
            )
            raise ValidationError(error_msg)
        replacements = {}
        for item, (base, current, inner, inner_fill) in members.items():
            if inner is not None and (inner, inner_fill) != (boundary, fill):
                error_msg = (
                    f'A law of {self.scope.owner} nests member offsets with the boundaries {inner!r} and {boundary!r}. '
                    'Nested offsets add and take one boundary.'
                )
                raise ValidationError(error_msg)
            replacements[item] = self._read(base, current + offset, boundary, fill)
        return expression.subs(replacements)

    def _lower(self, value: object) -> object:
        """Return a law value with every member offset read replaced.

        The replacements are symbols that read the offset members.

        Args:
            value:
                The value of a law.

        Returns:
            lowered:
                The value with neighbour reads.
        """
        if isinstance(value, FreeModuleElement):
            return vector(self._lower(item) for item in value)
        if not isinstance(value, Expression) or not BasePass._get_calls_of(value, SHIFT):
            return value
        operator = value.operator()
        if getattr(operator, 'name', lambda: '')() != SHIFT:
            return operator(*(self._lower(item) for item in value.operands()))
        expression, offset, boundary, fill = self._shift_arguments(value)
        return self._shift(SR(self._lower(expression)), offset, boundary, fill)

    @staticmethod
    def _get_neighbor_read(rows: int, offset: int, boundary: str, fill: float) -> _NeighborRead:
        """Return the read of the member at an offset of every member of a group.

        The group has `rows` members.
        """
        lattice = LatticeSpace((rows,), boundary=boundary, fill=fill).prepare()
        table = lattice._get_index_table(Neighborhood('lattice', {'offsets': ((offset,),)}))[:, 0]
        ghost = fill if boundary == 'fixed' else None
        kind = next(kind for kind, name in LATTICE_BOUNDARIES.items() if name == boundary)
        return _NeighborRead(table, ghost, (rows,), (offset,), MODES[kind])

    @staticmethod
    def _shift_arguments(call: Expression) -> tuple[Expression, int, str, float]:
        """Return the expression, offset, boundary, and fill of a member offset read.

        Args:
            call:
                A call returned by `shift_member`.

        Returns:
            arguments:
                The expression of member symbols, the number of members along the group order, the boundary, and the
                value read past the ends of a fixed boundary.
        """
        expression, offset, boundary, fill = call.operands()
        return expression, int(offset), BOUNDARIES[int(boundary)].value, float(fill)


class MemberShiftPass(BasePass):
    """A pass that rewrites reads of other members of a group by their offset.

    A law of a group may read the member next to the one it changes, such as the car ahead on a ring road. The pass
    rewrites every such read as a read of a symbol whose value comes from the member at that offset.

    Read more in the user guide, under Extend the library.

    See Also:
        MemberLowering: Rewrites the reads of one component.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.engineering.traffic import OptimalVelocitySystem
        >>> compilation = PassCompiler().prepare(OptimalVelocitySystem()).compilation_
        >>> reads = [str(law.value) for _, laws in compilation.shifted for law in laws]
        >>> 'x_cars__shift0' in reads[-1]
        True
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('corrected', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('shifted',)

    def _apply(self, inputs: object = None) -> None:
        """Lower the member offset reads of the corrected laws."""
        compilation = self.compilation_
        compilation.shifted = []
        for scope, laws in Compilation._get_required(compilation.corrected, 'corrected'):
            lowering = MemberLowering(scope).prepare(compilation)
            compilation.shifted.append((scope, lowering.apply(laws).lowered_))
            lowering._apply_references()
