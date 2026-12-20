"""Set renewal laws or agent rules apart from the laws kernels evaluate."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...errors import ValidationError
from ._base import BasePass
from ._compilation import Compilation
from ._laws import _RenewalLaw, _RuleLaw

LAWS = ('renewals', 'rules')


class SetApartPass(BasePass):
    """A pass that sets renewal laws or agent rules apart from the laws of kernels.

    A renewal law runs on a clock of its own member by member, so it compiles apart from the other laws. A rule is a
    Python function that changes agents, such as a trader who gives a coin, so the agent solver calls it in place of a
    compiled kernel, and the pass keeps the rules of every component.

    Read more in the user guide, under Extend the library.

    Args:
        laws:
            The laws the pass sets apart, `'renewals'` or `'rules'`.

    See Also:
        RenewalProblemPass: Compiles the renewal laws.
        AgentsProblemPass: Adds the rules to the problem.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.components.laws.utils import transfer
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> def give(view):
        ...     traders = list(view.get_agents('target'))
        ...     for giver in traders:
        ...         if giver.wealth > 0:
        ...             transfer(giver, traders[view.random_state.integers(len(traders))], 1.0, 'wealth')
        >>> gifts = Interaction('gifts', roles={'target': 'traders'}, laws=lambda s: [UpdateLaw(s, give)])
        >>> traders = Element('traders', values={'wealth': 1.0}, n_members=10)
        >>> system = System(elements=[traders], interactions=[gifts])
        >>> compilation = PassCompiler().prepare(system).apply().compilation_
        >>> [(scope.owner, len(rules)) for scope, rules in compilation.rules]
        [('traders', 0), ('gifts', 1)]
    """

    def __init__(self, laws: str = 'renewals') -> None:
        self.laws = laws

    def _check(self) -> None:
        """Raise an error for unknown laws."""
        super()._check()
        if self.laws not in LAWS:
            error_msg = f'The laws of SetApartPass are {self.laws!r}. Choose one of {", ".join(map(repr, LAWS))}.'
            raise ValidationError(error_msg)

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('reduced',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('reduced', 'rules') if self.laws == 'rules' else ('reduced',)

    def _apply(self, inputs: object = None) -> None:
        """Take the renewal laws or the rules out of the reduced laws."""
        compilation = self.compilation_
        reduced = Compilation._get_required(compilation.reduced, 'reduced')
        kind: type[_RuleLaw | _RenewalLaw] = _RenewalLaw
        if self.laws == 'rules':
            kind = _RuleLaw
            compilation.rules = [
                (scope, tuple(law for law in laws if isinstance(law, _RuleLaw))) for scope, laws in reduced
            ]
        compilation.reduced = [(scope, [law for law in laws if not isinstance(law, kind)]) for scope, laws in reduced]
