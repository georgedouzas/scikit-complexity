"""Compute every sum, mean, or other reduction of the laws once per evaluation."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace

from ...components.laws.terms import EventTerm
from .._enums import ReadKind
from ..problems._kernel_scope import KernelScope
from ..problems._neighborhood_kernel import _ReductionSchedule
from ._base import BasePass
from ._compilation import Compilation, _Declarations
from ._reduction_lowering import ReductionLowering


class ReductionsPass(BasePass):
    """A pass that makes every reduction of the laws computed once per evaluation.

    A law may read a sum or a mean over a group, such as the mean phase of the oscillators that pulls every oscillator.
    The pass replaces every reduction by a symbol, so it is computed once and then read by every member.

    Read more in the user guide, under Extend the library.

    See Also:
        ReductionLowering: Rewrites the reductions.

    Examples:
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> from sage.all__sagemath_symbolics import cos, sin
        >>> from skcomplex.systems import Element
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.laws.utils import reduction
        >>> from skcomplex.systems import System
        >>> oscillators = Element('oscillators', states={'theta': [0.0, 1.0, 2.0, 3.0]}, constants={'n_members': 4})
        >>> coupling = Interaction('coupling', constants={'K': 1.0},
        ...     laws=lambda s: [DynamicLaw(target=s.get_value('oscillators.theta', order=1),
        ...     rate=s.get_value('K') / reduction(1, kind='count') * (
        ...     reduction(sin(s.get_value('oscillators.theta'))) * cos(s.get_value('oscillators.theta')) - reduction(
        ...     cos(s.get_value('oscillators.theta'))) * sin(s.get_value('oscillators.theta'))))])
        >>> system = System(components=[oscillators, coupling])
        >>> compilation = PassCompiler().prepare(system).apply().compilation_
        >>> [(reduction.group, reduction.kind) for reduction in compilation.reductions.reductions]
        [('oscillators', 'count'), ('oscillators', 'sum'), ('oscillators', 'sum')]
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('drawn', 'drawn_apart', 'layout', 'draws', 'events')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('reduced', 'reduced_apart', 'reductions', 'events')

    def _apply(self, inputs: object = None) -> None:
        """Lower the reductions of the drawn laws, the laws set apart, and the events."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        reductions = ReductionLowering().prepare(compilation)
        scopes = Compilation._get_required(compilation.drawn, 'drawn')
        apart = Compilation._get_required(compilation.drawn_apart, 'drawn_apart')
        crossings = Compilation._get_required(compilation.events, 'events')
        lowered = reductions.apply([*scopes, *apart]).lowered_
        events = reductions.apply([(scope, [event]) for scope, event in crossings]).lowered_
        compilation.reduced = lowered[: len(scopes)]
        compilation.reduced_apart = lowered[len(scopes) :]
        compilation.events = [(scope, law) for scope, (law, *_) in events if isinstance(law, EventTerm)]
        reductions._apply_references()
        compilation._replace_scopes(
            {
                id(scope): self._get_pruned(scope, declarations)
                for scope, _ in [*compilation.reduced, *compilation.reduced_apart]
            },
        )
        compilation.reductions = _ReductionSchedule(
            tuple(reductions.found_.values()),
            reductions.constants_,
            tuple(reductions.neighbourhoods_.values()),
            tuple(reductions.sequence_),
        )

    @staticmethod
    def _get_pruned(scope: KernelScope, declarations: _Declarations) -> KernelScope:
        """Return a scope without the references of the groups read only in reductions."""
        if scope.pairs is not None:
            return scope
        owners = {
            reference.entry.name.rpartition('.')[0]
            for reference in scope.references.values()
            if reference.source is ReadKind.MEMBER
        }
        foreign = (owners & declarations.groups) - {scope.group, *scope.aligned}
        if not foreign:
            return scope
        operands = {
            symbol
            for reference in scope.references.values()
            if reference.source is ReadKind.DERIVED
            for symbol in reference.derived.symbols
        }
        references = {
            item: reference
            for item, reference in scope.references.items()
            if reference.source is not ReadKind.MEMBER
            or reference.entry.name.rpartition('.')[0] not in foreign
            or item in operands
        }
        return replace(scope, references=references)
