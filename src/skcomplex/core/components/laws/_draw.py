"""Define the record of a random draw in an expression."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass

from sage.all__sagemath_symbolics import Expression

from ...enums import DrawKind
from ...errors import ValidationError

RELAXED_KINDS = frozenset({DrawKind.BERNOULLI, DrawKind.CATEGORICAL})
PARAMETERS: dict[str, dict[str, float | None]] = {
    DrawKind.UNIFORM: {'loc': 0, 'scale': 1},
    DrawKind.NORM: {'loc': 0, 'scale': 1},
    DrawKind.BERNOULLI: {'p': None},
    DrawKind.CATEGORICAL: {'weights': None},
}


@dataclass(frozen=True)
class _Draw:
    """A random draw in an expression, with its distribution and its name.

    The function `draw`, such as `draw('flip', 'bernoulli', p=0.5)`, builds it and the compiler reads it. The
    distribution is the name of a distribution of `scipy.stats` or `'categorical'`, and the keywords name the
    arguments in their order. Every backend draws the distributions of `DrawKind` itself, and samples any other one
    with its `rvs` method. The arguments and the symbolic call are those of the expression it was found in, empty for
    the draw of a function. With a temperature, a Bernoulli or categorical draw is replaced by a smooth draw that the
    JAX backend can take derivatives through, and `hard` gives the exact value with the derivatives of the smooth draw.
    """

    distribution: str
    name: str
    keywords: tuple[str, ...] = ()
    arguments: tuple[Expression, ...] = ()
    call: Expression | None = None
    temperature: float | None = None
    hard: bool = False

    @staticmethod
    def _get_arguments(name: str, distribution: str, parameters: Mapping[str, object]) -> dict[str, object]:
        """Return the arguments of a draw by keyword, with their defaults.

        The compiler checks the name and the keywords of any other distribution of `scipy.stats`.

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

    @property
    def sampled(self) -> bool:
        """Whether the `rvs` method of its distribution of `scipy.stats` samples the draw."""
        return self.distribution not in PARAMETERS

    @property
    def parameters(self) -> dict[str, Expression]:
        """Arguments of a sampled draw by keyword, empty for a distribution of `DrawKind`."""
        return dict(zip(self.keywords, self.arguments, strict=True)) if self.sampled else {}
