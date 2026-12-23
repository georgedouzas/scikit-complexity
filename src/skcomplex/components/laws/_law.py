"""Define the abstract base of the two laws."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...base import _BaseParameters
from ...types import Call


class BaseLaw(_BaseParameters):
    """An abstract law, a statement of how values change or which values hold.

    A law is written as a scikit-learn estimator. Its constructor takes every field by keyword and only stores it, so
    `get_params`, `set_params`, and `clone` work on it, and its fields are checked when the interaction that states it
    is prepared, never when it is built. It is no component, so it has no `prepare` and is not added to a system on
    its own. An interaction returns its laws in `laws_`, and the compiler lowers each law into the terms it holds. Its
    two children say how the values of a falling ball, an epidemic, or a market change, and which values a circuit or
    a diet allows.

    Read more in the user guide, under Laws.

    See Also:
        DynamicLaw: States how values change over time.
        StaticLaw: States which values are allowed or chosen.
        Interaction: Returns the laws of the elements its roles bind.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws import DynamicLaw
        >>> n, r = var('n r')
        >>> DynamicLaw(target=n, rate=r * n).set_params(rate=-r * n).rate
        -n*r
    """

    def _check(self) -> None:
        """Raise an error for a field the law cannot take.

        The interaction that states the law calls it when it is prepared. The law checks every `Call` it holds as a
        field, and a child chains with `super()._check()` and then checks its own fields.

        Raises:
            ValidationError:
                A call of the law is relative and has arguments too.
        """
        for value in self.get_params(deep=False).values():
            if isinstance(value, Call):
                value._check()
