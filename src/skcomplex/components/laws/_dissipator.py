"""Define the law that adds one Lindblad term to an open linear evolution."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import KW_ONLY, dataclass

from sage.all__sagemath_symbolics import SR, Expression

from ..._tags import LawTags, Tags
from ...errors import ValidationError
from ._base import BaseTerm
from .utils import has_operator


@dataclass(frozen=True)
class DissipatorTerm(BaseTerm):
    """A law that adds one Lindblad term, a collapse operator and its rate.

    An open system loses coherence to its surroundings, and the Lindblad master equation writes that loss as a sum of
    terms, each with a collapse operator `L` and a rate. The law adds `rate * (L rho L^† - (L^† L rho + rho L^† L) / 2)`
    to the rate of the density matrix `rho`. Unlike `GeneratorTerm`, which adds a reversible part to the evolution, it
    adds an irreversible part that drives the state toward a mixture, so it suits a system that exchanges energy or
    information with an environment. It appears in quantum optics, where an atom decays by spontaneous emission and a
    cavity leaks photons, and in quantum computing, where qubits lose their phase.

    Read more in the user guide, under Laws.

    Args:
        operator:
            The collapse operator `L`, an expression of local operators of the namespaces the law receives.

        rate:
            The non-negative rate, a number or a Sage expression of parameters and time.

        label:
            The name of the law, or the empty string for a law without one.

    See Also:
        GeneratorTerm: Adds a Hermitian operator to the generator of a linear evolution.
        NoiseTerm: Adds a random change to a derivative of a value.

    Examples:
        >>> from sage.all__sagemath_symbolics import SR, var
        >>> from skcomplex.components.laws.terms import DissipatorTerm
        >>> from skcomplex.components.laws.utils import local_operator
        >>> minus = local_operator(SR.symbol('q'), SR.symbol('minus'))
        >>> DissipatorTerm(minus, 2 * var('gamma')).rate
        2*gamma
    """

    operator: object
    rate: object = 1.0
    _: KW_ONLY
    label: str = ''

    def _get_targets(self) -> tuple[object, ...]:
        """Return no states.

        The dissipator changes the operator state of the whole system.
        """
        return ()

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('rate', 'operator', time=frozenset({'continuous'})))

    def _check(self) -> None:
        """Raise an error for a function as operator or rate, or a bad operator or rate.

        It raises it for no local operators, or a rate of another type.
        """
        super()._check()
        if any(callable(item) and not isinstance(item, Expression) for item in (self.operator, self.rate)):
            error_msg = (
                'Dissipators need symbolic operators and rates, so neither can be a function. Give the rate as a '
                '`series` of time, or give a function as the `rate` of a `DynamicLaw` on the states of a classical '
                'system.'
            )
            raise ValidationError(error_msg)
        if not has_operator(self.operator):
            error_msg = f'A dissipator takes an operator built from local operators, but got {self.operator!r}.'
            raise ValidationError(error_msg)
        try:
            rate = SR(self.rate)
        except (TypeError, ValueError):
            rate = None
        if rate is None or has_operator(rate):
            error_msg = f'The rate of a dissipator is a number or a symbolic expression, but got {self.rate!r}.'
            raise ValidationError(error_msg)

    def _get_value(self, inputs: object) -> object:
        """Return the operator and the rate at given symbol values.

        The symbols are those they read.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            values:
                The operator and the rate.
        """
        return self._evaluate((self.operator, self.rate), inputs)
