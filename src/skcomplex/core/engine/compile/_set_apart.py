"""Set renewal laws or the rules of agents apart from the laws that kernels evaluate."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...components.laws._rule import _RuleLaw
from ...errors import ValidationError
from ._base import BasePass
from ._compilation import Compilation
from ._laws import _RenewalLaw

LAWS = ('renewals', 'rules')


class SetApartPass(BasePass):
    """A pass that sets renewal laws or the rules of agents apart from the laws that kernels evaluate.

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
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.economics.econophysics import BoltzmannWealthSystem
        >>> from skcomplex.systems.physics.soft_matter import ContinuousTimeRandomWalkSystem
        >>> compilation = PassCompiler().prepare(ContinuousTimeRandomWalkSystem()).run().compilation_
        >>> [law for _, laws in compilation.reduced for law in laws]
        []
        >>> compilation = PassCompiler().prepare(BoltzmannWealthSystem()).run().compilation_
        >>> [(spec.owner, len(rules)) for spec, rules in compilation.rules]
        [('traders', 0), ('gifts', 1)]
    """

    def __init__(self, laws: str = 'renewals') -> None:
        self.laws = laws

    def _check(self) -> None:
        """Raise an error for unknown laws.

        Raises:
            ValidationError:
                The laws are not one of the choices.
        """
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

    def _run(self, inputs: object = None) -> None:
        """Take the renewal laws or the rules out of the reduced laws."""
        compilation = self.compilation_
        reduced = Compilation._get_required(compilation.reduced, 'reduced')
        kind = _RuleLaw if self.laws == 'rules' else _RenewalLaw
        if self.laws == 'rules':
            compilation.rules = [(spec, tuple(law for law in laws if isinstance(law, kind))) for spec, laws in reduced]
        compilation.reduced = [(spec, [law for law in laws if not isinstance(law, kind)]) for spec, laws in reduced]
