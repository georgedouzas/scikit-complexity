"""Add the hidden state that counts the renewals of every renewal law."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re

import numpy as np
from sage.all__sagemath_symbolics import NN

from .._utils import symbol
from ..problems import Entry
from ..problems._kernel_scope import KernelScope
from ._base import BasePass
from ._census import CensusPass
from ._compilation import Compilation, _BoundRenewal, _Declarations
from ._laws import _RenewalLaw
from ._layout import LayoutPass


class DeclareRenewalsPass(BasePass):
    """A pass that adds the hidden state that counts the renewals of every renewal law.

    Every member renews on its own clock, and the pass adds a state that counts its renewals, which a trajectory
    records.

    Read more in the user guide, under Extend the library.

    See Also:
        _RenewalLaw: Renews states after random waiting times.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import JumpLaw
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.core.systems import System
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=lambda s: [JumpLaw(
        ...     waiting=draw('wait', 'pareto', b=0.5), reset={s.target.x: s.target.x + draw('step', 'norm')},
        ...     label='jumps')])
        >>> system = System(elements=[Element('walkers', values={'x': 0.0})], interactions=[jumps])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [entry.name for entry in compilation.layout.states]
        ['walkers.x', 'walkers.jumps~renewals']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('delayed', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('delayed', 'renewals')

    def _apply(self, inputs: object = None) -> None:
        """Declare the counts of the renewal laws."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        renewals: list[_BoundRenewal] = []
        for scope, laws in Compilation._get_required(compilation.delayed, 'delayed'):
            found = [law for law in laws if isinstance(law, _RenewalLaw)]
            for position, law in enumerate(found):
                label = law.label or (scope.owner if len(found) == 1 else f'{scope.owner}:{position}')
                declarations, renewal = DeclareRenewalsPass._declare_renewal(scope, law, declarations, label)
                renewals.append(renewal)
        compilation.layout, compilation.renewals = declarations, renewals

    @staticmethod
    def _declare_renewal(
        scope: KernelScope,
        law: _RenewalLaw,
        declarations: _Declarations,
        label: str,
    ) -> tuple[_Declarations, _BoundRenewal]:
        """Return the declarations with the hidden state that counts renewals."""
        group = CensusPass._get_renewal_group(scope, law)
        rows = scope.rows
        sanitized = re.sub(r'[^0-9A-Za-z]', '_', label)
        shape, members = ((rows,), rows) if rows > 1 else ((), None)
        entry = Entry(f'{group}.{sanitized}~renewals', declarations.ends[True], shape, NN, members)
        declarations = LayoutPass._copy_with_entry(declarations, entry, np.zeros(rows), is_state=True)
        return declarations, _BoundRenewal(
            scope,
            law,
            label,
            group,
            entry,
            symbol(f'renewals_{sanitized}', NN),
        )
