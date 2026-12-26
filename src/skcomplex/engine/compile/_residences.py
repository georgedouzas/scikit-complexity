"""Count how long the states of a map keep their values."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace

import numpy as np
from sage.all__sagemath_symbolics import RR, SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws.terms import BaseTerm, UpdateTerm
from ...components.laws.utils import where
from ...errors import ValidationError
from .._enums import ReadKind
from .._utils import components_of, symbol, vector
from ..problems import Entry
from ..problems._kernel_scope import KernelScope
from ..problems._reference import Reference
from ._base import BasePass
from ._compilation import Compilation
from ._layout import LayoutPass

RESIDENCE_PREFIX = '__residence'


class ResidencesPass(BasePass):
    """A pass that counts how long the states of a map keep their values.

    A law may read `residence(x)`, the number of steps a state has kept its value, such as the time a cell has stayed
    alive. The pass adds two hidden states per state read, its previous value and the count, and laws that update them
    at every step.

    Read more in the user guide, under Extend the library.

    See Also:
        OrdersPass: Rewrites derivatives and past values.

    Examples:
        >>> from skcomplex.components.laws.utils import residence
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> stay = Interaction('stay', roles={'target': 'state'}, laws=lambda s: [DynamicLaw(target=s.target.x,
        ...     update=residence(s.target.x))])
        >>> system = System(elements=[Element('state', values={'x': 0.0})], interactions=[stay])
        >>> system.prepare().states_
        ('state.x', '__residence_0.previous', '__residence_0.count')
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('lowered', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('lowered',)

    def _apply(self, inputs: object = None) -> None:
        """Replace the residences of the lowered laws by hidden states.

        The update laws of those states are added.
        """
        compilation = self.compilation_
        lowered = Compilation._get_required(compilation.lowered, 'lowered')
        replaced: dict[int, KernelScope] = {}
        for index, (scope, laws, block) in enumerate(lowered):
            if not any(self._get_calls_in(law) for law in laws):
                continue
            references: dict[Expression, Reference] = {}
            found = self._copy_with_residences(scope, laws, compilation, references)
            lowered[index] = (scope, found, block)
            replaced[id(scope)] = replace(scope, references={**scope.references, **references})
        compilation._replace_scopes(replaced)

    @staticmethod
    def _get_calls_in(law: BaseTerm) -> list[Expression]:
        """Return the residences that the values of a law read."""
        values = [item for item in law._get_values() if isinstance(item, Expression | FreeModuleElement)]
        return [
            call
            for value in values
            for item in components_of(value)
            if isinstance(item, Expression)
            for call in BasePass._get_calls_of(item, 'residence')
        ]

    @staticmethod
    def _declare(
        reference: Reference,
        compilation: Compilation,
        references: dict[Expression, Reference],
    ) -> tuple[Expression, Expression]:
        """Return the symbols of the hidden previous value and count of a state."""
        declarations = Compilation._get_required(compilation.layout, 'layout')
        entry = reference.entry
        members = entry.members if reference.source is ReadKind.MEMBER else None
        indices = reference.flat_indices if members is not None else np.asarray([reference.index])
        initial = np.concatenate([np.zeros(0), *declarations.initial_states])[indices]
        position = sum(item.name.startswith(RESIDENCE_PREFIX) for item in declarations.states) // 2
        shape = (members,) if members is not None else ()
        found = []
        for name, value in (('previous', initial), ('count', np.full(initial.shape, -1.0))):
            hidden = Entry(f'{RESIDENCE_PREFIX}_{position}.{name}', declarations.ends[True], shape, RR, members)
            declarations = LayoutPass._copy_with_entry(
                declarations,
                hidden,
                np.asarray(value, dtype=float),
                is_state=True,
            )
            item = symbol(f'_residence_{position}_{name}')
            references[item] = Reference(hidden, True, 0, reference.source)
            found.append(item)
        compilation.layout = declarations
        return found[0], found[1]

    @staticmethod
    def _copy_with_residences(
        scope: KernelScope,
        laws: list[BaseTerm],
        compilation: Compilation,
        references: dict[Expression, Reference],
    ) -> list[BaseTerm]:
        """Return update laws with every residence replaced by its count."""
        counts: dict[Expression, Expression] = {}
        added: list[BaseTerm] = []
        for law in laws:
            for call in ResidencesPass._get_calls_in(law):
                if not isinstance(law, UpdateTerm):
                    error_msg = (
                        f'A {law._get_name()} of {scope.owner} reads {call}, which only update laws of discrete time '
                        'read.'
                    )
                    raise ValidationError(error_msg)
                item = call.operands()[0]
                reference = scope.references.get(item)
                if (
                    reference is None
                    or not reference.is_state
                    or reference.source
                    not in {
                        ReadKind.SINGLE,
                        ReadKind.MEMBER,
                    }
                ):
                    error_msg = (
                        f'{scope.owner} reads {call}, but {item} is not a state of an element or a group member.'
                    )
                    raise ValidationError(error_msg)
                if call in counts:
                    continue
                previous, count = ResidencesPass._declare(reference, compilation, references)
                counts[call] = where(item == previous, count + 1, 0)
                added += [UpdateTerm(previous, item), UpdateTerm(count, counts[call])]
        return [*(ResidencesPass._get_substituted(law, counts) for law in laws), *added]

    @staticmethod
    def _get_substituted(law: BaseTerm, counts: dict[Expression, Expression]) -> BaseTerm:
        """Return an update law with its residences replaced by their counts."""
        if not isinstance(law, UpdateTerm) or not counts:
            return law
        value = law.value
        if isinstance(value, FreeModuleElement):
            value = vector(SR(item).subs(counts) for item in value)
        elif isinstance(value, Expression):
            value = value.subs(counts)
        order = law._get_sequence()
        if isinstance(order, Expression):
            return BasePass._get_replaced(law, value=value, schedule_params={'order': order.subs(counts)})
        return BasePass._get_replaced(law, value=value)
