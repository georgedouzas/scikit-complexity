"""Define the record of a random draw in an expression."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass

from sage.all__sagemath_symbolics import Expression

from ...enums import DrawKind

RELAXED_KINDS = frozenset({DrawKind.BERNOULLI, DrawKind.CATEGORICAL})


@dataclass(frozen=True)
class _Draw:
    """A random draw in an expression, with its kind and its name.

    The draw functions, such as `bernoulli('flip', 0.5)`, build it and the compiler reads it. The kind is a
    `DrawKind`, and a draw of kind `'draw'` also holds the name of its `scipy.stats` distribution and the keywords of
    its arguments. The arguments and the symbolic call are those of the expression it was found in, empty for the draw
    of a function. With a temperature, a Bernoulli or categorical draw is replaced by a smooth draw that the JAX backend
    can take derivatives through, and `hard` gives the exact value with the derivatives of the smooth draw.
    """

    kind: str
    name: str
    distribution: str | None = None
    keywords: tuple[str, ...] = ()
    arguments: tuple[Expression, ...] = ()
    call: Expression | None = None
    temperature: float | None = None
    hard: bool = False

    @property
    def parameters(self) -> dict[str, Expression]:
        """Arguments of a draw from a `scipy.stats` distribution by keyword."""
        return dict(zip(self.keywords, self.arguments, strict=True)) if self.kind == 'draw' else {}
