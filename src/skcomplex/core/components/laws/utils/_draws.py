"""Define random draws, values drawn from distributions at every step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ....enums import DrawKind
from ....errors import ValidationError
from ._operators import _OperatorFunction

RELAXED_KINDS = frozenset({DrawKind.BERNOULLI, DrawKind.CATEGORICAL})
PARAMETERS: dict[str, dict[str, float | None]] = {
    DrawKind.UNIFORM: {'loc': 0, 'scale': 1},
    DrawKind.NORM: {'loc': 0, 'scale': 1},
    DrawKind.BERNOULLI: {'p': None},
    DrawKind.CATEGORICAL: {'weights': None},
}
DRAWS: dict[str, SimpleNamespace] = {}
DRAW_FUNCTIONS: dict[str, _OperatorFunction] = {}


class _DrawFunction(_OperatorFunction):
    """Value drawn at every step under a label, with a derivative of 0."""

    def _derivative_(self, *arguments: Expression, diff_param: object = None) -> Expression:
        """Return 0, since a draw does not change with what it is differentiated by."""
        del arguments, diff_param
        return SR(0)


def get_draw_arguments(name: str, distribution: str, parameters: Mapping[str, object]) -> dict[str, object]:
    """Return the arguments of a draw by keyword, with their defaults.

    It checks the arguments of a distribution of `DrawKind`, such as the `p` of a Bernoulli draw, and fills in their
    defaults, such as `loc=0` and `scale=1` of a normal draw. The compiler checks the name and the keywords of any other
    distribution of `scipy.stats`. `draw` reads it, and so do solvers that draw inside agents, such as the steps of a
    walker, the offers of a trader, and the infections of a contact.

    Read more in the user guide, under Laws.

    Args:
        name:
            The name of the draw, for the messages.

        distribution:
            The name of the distribution.

        parameters:
            The parameters given by keyword.

    Returns:
        arguments:
            The arguments by keyword, with the defaults of a distribution of `DrawKind`.

    Raises:
        ValidationError:
            The distribution is not given by its name, or an argument of a distribution of `DrawKind` is missing
            or unknown.

    See Also:
        draw: Builds a draw from a distribution of `scipy.stats`.

    Examples:
        >>> from skcomplex.core.components.laws.utils._draws import get_draw_arguments
        >>> get_draw_arguments('step', 'norm', {'scale': 2})
        {'loc': 0, 'scale': 2}
    """
    if not isinstance(distribution, str):
        error_msg = (
            f"The draw {name!r} takes the name of a distribution of scipy.stats, such as 'norm' or 'pareto', or "
            f"'categorical', not {distribution!r}."
        )
        raise ValidationError(error_msg)
    if distribution not in PARAMETERS:
        return dict(parameters)
    defaults = PARAMETERS[distribution]
    unknown = sorted(set(parameters) - set(defaults))
    if unknown:
        error_msg = (
            f'The {distribution} draw {name!r} takes the arguments {", ".join(defaults)}, but got '
            f'{", ".join(unknown)}.'
        )
        raise ValidationError(error_msg)
    arguments = {keyword: parameters.get(keyword, default) for keyword, default in defaults.items()}
    missing = [keyword for keyword, value in arguments.items() if value is None]
    if missing:
        error_msg = f'The {distribution} draw {name!r} needs the argument {", ".join(missing)}.'
        raise ValidationError(error_msg)
    return arguments


def draw(
    name: str,
    distribution: str,
    *,
    temperature: float | None = None,
    hard: bool = False,
    **parameters: object,
) -> Expression:
    """Return a value drawn from a distribution at every step.

    A new value is drawn at every step or renewal from a distribution of `scipy.stats` with its parameters, such as
    `x + draw('step', 'norm', loc=0, scale=1)` for a random walk or `draw('wait', 'pareto', b=alpha, scale=2)` for a
    waiting time with a heavy tail. Every use of the same name in one element reads the same value within a step, and
    every member of a group draws its own. Every backend draws `'uniform'` and `'norm'` with `loc` and `scale`, which
    default to 0 and 1, and `'bernoulli'` with `p` itself, besides `'categorical'` with `weights`, the index of a
    category drawn with a probability proportional to its weight. Any other distribution is sampled by its `rvs`
    method with the random numbers of the run. With a temperature `T`, the JAX backend gives a smooth value close to a
    Bernoulli or categorical draw, such as `sigmoid((logit p - logit u) / T)` for the uniform value `u` of the step
    (Maddison et al. 2017), which tends to the exact draw as `T` tends to 0, so runs have gradients in its arguments,
    and every other backend draws exactly. Draws give the shocks to a price, the infection of a contact, the action of
    an agent, and the sizes of firms.

    Read more in the user guide, under Laws.

    Args:
        name:
            The name of the draw, a valid Python name.

        distribution:
            The name of a distribution of `scipy.stats`, such as `'norm'`, `'uniform'`, `'bernoulli'`, `'pareto'` or
            `'levy_stable'`, or `'categorical'`.

        temperature:
            The positive temperature of the smooth value of a Bernoulli or categorical draw on JAX, or `None` for the
            exact draw.

        hard:
            Whether the JAX value is the exact draw with the gradient of the smooth value.

        **parameters:
            The parameters of the distribution by their names in `scipy.stats`, numbers or expressions of states and
            parameters, and the list `weights` of a categorical draw.

    Returns:
        draw:
            The symbolic draw.

    Raises:
        ValidationError:
            The name is not a valid Python name, the distribution or a parameter is unknown, a parameter is missing,
            a categorical draw has no weights, the temperature is not positive or is given to another draw, or `hard`
            is given without a temperature.

    See Also:
        DrawKind: Names the distributions every backend draws itself.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import draw
        >>> var('x') + draw('step', 'norm', loc=0, scale=1)
        x + norm_step(0, 1)
        >>> draw('wait', 'pareto', b=var('alpha'), scale=2)
        pareto_wait_b_scale(alpha, 2)
    """
    if not isinstance(name, str) or not name.isidentifier():
        error_msg = f'The name of a draw must be a valid Python name, such as `turn`, but it is {name!r}.'
        raise ValidationError(error_msg)
    arguments = get_draw_arguments(name, distribution, parameters)
    if temperature is None and hard:
        error_msg = f'The draw {name!r} takes `hard=True` only with a temperature.'
        raise ValidationError(error_msg)
    if temperature is not None and distribution not in RELAXED_KINDS:
        error_msg = (
            f'The {distribution} draw {name!r} has a temperature, but only Bernoulli and categorical draws take one. '
            'Remove the temperature.'
        )
        raise ValidationError(error_msg)
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature <= 0
    ):
        error_msg = f'The draw {name!r} takes a positive temperature, but got {temperature!r}.'
        raise ValidationError(error_msg)
    if distribution == DrawKind.CATEGORICAL:
        weights = arguments['weights']
        if isinstance(weights, str) or not isinstance(weights, Sequence) or not len(weights):
            error_msg = f'The categorical draw {name!r} needs a list of at least one weight, but got {weights!r}.'
            raise ValidationError(error_msg)
        keywords: tuple[str, ...] = ()
        values = tuple(weights)
    else:
        keywords, values = tuple(arguments), tuple(arguments.values())
    fields = SimpleNamespace(
        distribution=str(distribution),
        name=name,
        keywords=keywords,
        temperature=temperature,
        hard=hard,
    )
    suffix = ''.join(f'_{keyword}' for keyword in keywords) if distribution not in PARAMETERS else ''
    label = f'{distribution}_{name}{suffix}'
    if temperature is not None:
        label += '_relaxed' + re.sub(r'\W', '_', repr(float(temperature))) + ('_hard' if hard else '')
    DRAWS[label] = fields
    if label not in DRAW_FUNCTIONS:
        DRAW_FUNCTIONS[label] = _DrawFunction(label)
    return DRAW_FUNCTIONS[label](*(SR(value) for value in values))


def draws_in(expression: object) -> list[SimpleNamespace]:
    """Return every random draw of an expression with its arguments.

    The compiler reads them to draw the values of every step, such as the draws `u` and `flip` in
    `x * u + draw('flip', 'bernoulli', p=u)` for `u = draw('u', 'uniform')`, each call listed once and outer draws
    before the draws in their arguments. It finds the random headings of walkers, the shocks to prices, and the flips
    of spins.

    Read more in the user guide, under Extend the library.

    Args:
        expression:
            A symbolic expression, a number, a vector of expressions, or a sequence of them.

    Returns:
        draws:
            The draws as plain records, with their distribution, name, keywords, temperature, `hard`, arguments and
            call, each call listed once, outer draws before the draws in their arguments.

    See Also:
        draw: Builds a draw from a distribution of `scipy.stats`.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.components.laws.utils._draws import draws_in
        >>> x, u = var('x'), draw('u', 'uniform')
        >>> [item.name for item in draws_in(x * u + draw('flip', 'bernoulli', p=u))]
        ['u', 'flip']
    """
    items = list(expression) if isinstance(expression, FreeModuleElement | list | tuple) else [expression]
    stack = [SR(item) for item in items if isinstance(item, Expression | int | float)]
    found: dict[str, SimpleNamespace] = {}
    while stack:
        item = stack.pop()
        operator = item.operator()
        if operator is None:
            continue
        name = getattr(operator, 'name', lambda: '')()
        if name in DRAWS:
            found.setdefault(
                str(item),
                SimpleNamespace(**vars(DRAWS[name]), arguments=tuple(item.operands()), call=item),
            )
        stack.extend(reversed(item.operands()))
    return list(found.values())
