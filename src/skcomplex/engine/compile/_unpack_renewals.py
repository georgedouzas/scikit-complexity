"""Replace every jump that waits on a clock by its renewal law."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...components.laws.terms import JumpTerm
from ._base import BasePass
from ._compilation import Compilation
from ._laws import _RenewalLaw


class UnpackRenewalsPass(BasePass):
    """A pass that replaces every jump that waits on a clock by its renewal law.

    A jump with a random waiting time, such as a walker that rests and then jumps, runs on a clock of its own, and the
    pass writes it as a renewal law, which the solver runs.

    Read more in the user guide, under Extend the library.

    See Also:
        _RenewalLaw: Renews states after random waiting times.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.laws.utils import draw
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems import System
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=lambda s: [DynamicLaw(jumps={'jumps': {
        ...     'waiting': draw('wait', 'pareto', b=0.5), 'reset': {s.target.x: s.target.x + draw('step', 'norm')}}})])
        >>> system = System(elements=[Element('walkers', values={'x': 0.0})], interactions=[jumps])
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [type(law).__name__ for _, laws, _ in compilation.collected for law in laws]
        ['_RenewalLaw']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('collected',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('collected',)

    def _apply(self, inputs: object = None) -> None:
        """Replace the jumps on clocks of waiting times by renewals."""
        compilation = self.compilation_
        compilation.collected = [
            (
                scope,
                [
                    (
                        _RenewalLaw(law.waiting, law.reset, label=law.label)
                        if isinstance(law, JumpTerm) and law.waiting is not None
                        else law
                    )
                    for law in laws
                ],
                block,
            )
            for scope, laws, block in Compilation._get_required(compilation.collected, 'collected')
        ]
