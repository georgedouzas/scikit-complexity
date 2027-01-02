"""Express observables and paths of a system in the symbols of its states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Observable


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('system')))
def express(namespace: SimpleNamespace, expression: Observable | str) -> Expression | SimpleNamespace:
    """Return an observable or a dotted path of a system in the symbols of its states.

    An observable gives its formula, such as `x_S + x_I + x_R` for the total population of an epidemic, and a path
    gives the symbol of its state, such as `x_prey` for `'prey.x'` in a food web, a vector of symbols for a vector
    state, or the namespace of the states of an element. The namespace is that of a symbolic analysis, such as the
    `namespace` of the result of `invariants`, so the money of an economy or the charge of a circuit becomes a
    formula that the symbolic analyses differentiate and bracket.

    Read more in the user guide, under Analyse.

    Args:
        namespace:
            The namespace of the symbols of the states and constants of the system, where `s.<element>.<state>` is
            the symbol of a state.

        expression:
            An `Observable` without group, or the path of a state or an element, such as `'prey.x'`.

    Returns:
        formula:
            The formula of the observable, or what the path names in the symbols of the states.

    Raises:
        AnalysisError:
            The system has no element or state at the path.

    See Also:
        invariants: Returns the namespace of a system and whether expressions are conserved.

    Examples:
        >>> from skcomplex.analysis import express, invariants
        >>> from skcomplex.types import Observable
        >>> from skcomplex.systems import Element
        >>> from skcomplex.systems import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.systems import System
        >>> infection = Interaction('infection', constants={'beta': 0.001}, laws=lambda s: [
        ...     DynamicLaw(target=(x := s.get_value('S.x')), rate=-s.get_value('beta') * x * s.get_value('I.x')),
        ...     DynamicLaw(target=(y := s.get_value('I.x')), rate=s.get_value('beta') * x * y)])
        >>> elements = [Element('S', states={'x': 990.0}), Element('I', states={'x': 10.0})]
        >>> namespace = invariants(System(components=[*elements, infection])).namespace
        >>> express(namespace, Observable('total', lambda s: s.S.x + s.I.x)), express(namespace, 'I.x')
        (x_I + x_S, x_I)
    """
    if isinstance(expression, Observable):
        formula = expression.expression
        scope = namespace if expression.element is None else express(namespace, expression.element)
        return SR(formula(scope) if callable(formula) else formula)
    value: Expression | SimpleNamespace = namespace
    for part in expression.replace('/', '.').split('.'):
        if not hasattr(value, part):
            error_msg = (
                f'The system has no element or state at {expression!r}. Give the path of a state, such as `a.x`.'
            )
            raise AnalysisError(error_msg)
        value = getattr(value, part)
    return value
