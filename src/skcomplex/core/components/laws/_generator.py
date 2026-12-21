"""Define the law that adds a Hermitian operator to the generator of an evolution."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import KW_ONLY, dataclass

from sage.all__sagemath_symbolics import Expression

from ..._tags import LawTags, Tags
from ...errors import ValidationError
from ._base import BaseLaw
from .utils import has_operator


@dataclass(frozen=True)
class GeneratorLaw(BaseLaw):
    """A law that adds a Hermitian operator to the generator of a linear evolution.

    The evolution is `dx/dt = -i H x`, where `H` is a Hermitian matrix on a tensor product of subsystems, such as the
    Hamiltonian of quantum mechanics, and every generator law adds its operator to `H`. Unlike `DissipatorLaw`, which
    adds an irreversible loss, it adds a reversible part that keeps the norm of the state, so it suits a state that
    evolves by a unitary map, as a closed quantum system does. It appears in quantum mechanics, where it gives the
    Schrödinger equation of spins and atoms, and in quantum walks on networks, which search a graph.

    Read more in the user guide, under Laws.

    Args:
        operator:
            The Hermitian operator, an expression of local operators of the namespaces the law receives.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        DissipatorLaw: Adds one Lindblad term, a collapse operator and its rate.
        RateLaw: Adds a rate to a time derivative of a value.

    Examples:
        >>> from sage.all__sagemath_symbolics import SR, var
        >>> from skcomplex.core.components.laws import GeneratorLaw
        >>> from skcomplex.core.components.laws.utils import local_operator
        >>> z = local_operator(SR.symbol('q'), SR.symbol('z'))
        >>> GeneratorLaw(var('h') * z).operator
        h*local_operator(q, z)
    """

    operator: object
    _: KW_ONLY
    label: str = ''

    def _get_targets(self) -> tuple[object, ...]:
        """Return no states.

        The generator changes the operator state of the whole system.
        """
        return ()

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('rate', 'operator', time=frozenset({'continuous'})))

    def _check(self) -> None:
        """Raise an error for a function as the operator, or one without local operators."""
        super()._check()
        if callable(self.operator) and not isinstance(self.operator, Expression):
            error_msg = (
                'Generators need symbolic operators, so a generator cannot be a function. Give the coefficient '
                'as a `series` of time, or use a `RateLaw` with a function on the states of a classical system.'
            )
            raise ValidationError(error_msg)
        if not has_operator(self.operator):
            error_msg = f'A generator takes an operator built from local operators, but got {self.operator!r}.'
            raise ValidationError(error_msg)

    def _get_value(self, inputs: object) -> object:
        """Return the operator with its coefficients at given symbol values.

        The symbols are those the coefficients read.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            operator:
                The operator with its coefficients.
        """
        return self._evaluate(self.operator, inputs)
