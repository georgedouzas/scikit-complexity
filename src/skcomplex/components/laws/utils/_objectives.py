"""Define the helpers of run objectives, costs over a run or at its end."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping

from sage.all__sagemath_symbolics import SR, Expression

from ....errors import ValidationError
from ._operators import _OperatorFunction

INTEGRAL = _OperatorFunction('run_integral', nargs=1, latex_name=r'\int')
FINAL = _OperatorFunction('run_final', nargs=1, latex_name=r'\Phi')
RUN_OPERATORS = (INTEGRAL, FINAL)


class _RunObjective:
    """The costs of a run objective, which `integral` and `final` mark."""

    @staticmethod
    def _get_calls(expression: Expression) -> list[Expression]:
        """Return every call of `integral` and `final` in an expression, outer calls first."""
        found: list[Expression] = []
        stack = [expression]
        while stack:
            item = stack.pop()
            if item.operator() in RUN_OPERATORS:
                found.append(item)
                continue
            stack.extend(item.operands())
        return found

    @staticmethod
    def _holds_helpers(value: object) -> bool:
        """Return whether a value holds `integral` or `final`, also inside containers."""
        if isinstance(value, Mapping):
            return any(_RunObjective._holds_helpers(item) for pair in value.items() for item in pair)
        if isinstance(value, list | tuple):
            return any(_RunObjective._holds_helpers(item) for item in value)
        return isinstance(value, Expression) and bool(_RunObjective._get_calls(value))

    @staticmethod
    def _get_costs(objective: object) -> tuple[Expression, Expression] | None:
        """Return the running and the terminal cost of a run objective, or `None`.

        The objective is a sum of multiples of `integral` and `final` calls, which the costs collect by linearity.

        Args:
            objective:
                The objective of a run, an expression or any other value.

        Returns:
            The running and the terminal cost, or `None` when the objective holds no run calls.

        Raises:
            ValidationError:
                The objective holds `integral` or `final` other than as terms of a sum, or one inside the other.
        """
        if not isinstance(objective, Expression):
            return None
        calls = _RunObjective._get_calls(objective)
        if not calls:
            return None
        holders = {call: SR.symbol(f'run_term_{index}') for index, call in enumerate(calls)}
        linear = objective.subs(holders)
        nested = [call for call in calls if _RunObjective._get_calls(call.operands()[0])]
        rest = linear.subs(dict.fromkeys(holders.values(), 0))
        coefficients = [linear.diff(holder) for holder in holders.values()]
        if nested or any(item.has(holder) for item in [rest, *coefficients] for holder in holders.values()):
            error_msg = (
                f'A run objective adds up multiples of `integral` and `final`, such as `integral(s.x ** 2) + '
                f'final(s.x ** 2)`, not {objective}.'
            )
            raise ValidationError(error_msg)
        running, terminal = SR(0), SR(0)
        for call, coefficient in zip(calls, coefficients, strict=True):
            if call.operator() == INTEGRAL:
                running += coefficient * call.operands()[0]
            else:
                terminal += coefficient * call.operands()[0]
        return running, terminal


def integral(expression: object) -> Expression:
    """Return the integral of an expression over a run, a running cost of an objective.

    A `StaticLaw` whose objective holds it is a run objective, minimised over the controls in its `over`, such as
    `StaticLaw(objective=integral(q * s.x ** 2 + r * s.u ** 2), over=[s.u])` for a linear-quadratic regulator. The
    controls are values that no dynamic law changes, bounded by their domains, and an optimal control solver finds
    them. It appears only in the objective of a `StaticLaw`.

    Read more in the user guide, under Control.

    Args:
        expression:
            The cost per unit of time, an expression of states, controls, constants, and time.

    Returns:
        cost:
            The running cost, a term of a run objective.

    See Also:
        final: Returns the cost at the end of a run.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws.utils import integral
        >>> integral(var('x') ** 2)
        run_integral(x^2)
    """
    return INTEGRAL(SR(expression))


def final(expression: object) -> Expression:
    """Return the value of an expression at the end of a run, a terminal cost.

    A `StaticLaw` whose objective holds it is a run objective, such as `StaticLaw(objective=integral(s.u ** 2) +
    final(10 * s.x ** 2), over=[s.u])`, which pulls the state to zero at the end. It appears only in the objective of
    a `StaticLaw`.

    Read more in the user guide, under Control.

    Args:
        expression:
            The cost at the end time, an expression of states, constants, and time.

    Returns:
        cost:
            The terminal cost, a term of a run objective.

    See Also:
        integral: Returns the running cost of a run.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws.utils import final
        >>> final(var('x') ** 2)
        run_final(x^2)
    """
    return FINAL(SR(expression))
