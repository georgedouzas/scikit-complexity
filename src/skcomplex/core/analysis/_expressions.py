"""Express observables and paths of a system in the symbols of its states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression

from ..components import ObservableSpec
from ..enums import DataKind
from ..errors import AnalysisError
from ._analysis_tags import AnalysisTags

TAGS = AnalysisTags(DataKind.SYSTEM)


def express(namespace: SimpleNamespace, expression: ObservableSpec | str) -> Expression | SimpleNamespace:
    """Return an observable or a dotted path of a system in the symbols of its states.

    An observable gives its formula, such as `x_S + x_I + x_R` for the total population of an epidemic, and a path
    gives the symbol of its state, such as `x_prey` for `'prey.x'` in a food web, a vector of symbols for a vector
    state, or the namespace of the states of an element. The namespace is that of a symbolic analysis, such as the
    `namespace` of the result of `invariants`, so the money of an economy or the charge of a circuit becomes a
    formula that the symbolic analyses differentiate and bracket.

    Read more in the user guide, under Analyse.

    Args:
        namespace:
            The namespace of the symbols of the states and parameters of the system, where `s.<element>.<state>` is
            the symbol of a state.

        expression:
            An `ObservableSpec` without group, or the path of a state or an element, such as `'prey.x'`.

    Returns:
        formula:
            The formula of the observable, or what the path names in the symbols of the states.

    Raises:
        AnalysisError:
            The system has no element or state at the path.

    See Also:
        invariants: Returns the namespace of a system and whether expressions are conserved.

    Examples:
        >>> from skcomplex.core.analysis import express, invariants
        >>> from skcomplex.core.components import ObservableSpec
        >>> from skcomplex.systems.biology.epidemiology import SIRSystem
        >>> namespace = invariants(SIRSystem()).namespace
        >>> express(namespace, ObservableSpec('total', lambda s: s.S.x + s.I.x + s.R.x)), express(namespace, 'I.x')
        (x_I + x_R + x_S, x_I)
    """
    if isinstance(expression, ObservableSpec):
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
