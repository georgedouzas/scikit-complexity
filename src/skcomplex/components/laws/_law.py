"""Define the abstract base of the two laws."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping

from ...base import _BaseParameters
from ...errors import ValidationError
from ...types import Call
from ._base import BaseTerm

MOVED_SETTINGS = {
    'schedule': 'the solver parameter `schedules`, keyed by the label of the law',
    'schedule_params': 'the key `order` of `update_params`',
    'phase': 'the key `laws` of a phase of the solver parameter `phases`',
    'infeasible': '`objective_params` of a `StaticLaw`',
    'duals': '`objective_params` of a `StaticLaw`',
}


class BaseLaw(_BaseParameters, ABC):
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

    def _get_name(self) -> str:
        """Return the name of the law in messages, its class and its label."""
        label = self.get_params(deep=False)['label']
        return f'{type(self).__name__} {label!r}' if label else type(self).__name__

    def _get_error(self, message: str) -> ValidationError:
        """Return the error of a field of the law, with the name of the law first."""
        return ValidationError(f'{self._get_name()}: {message}')

    def _check_exclusive(self, first: str, second: str, fix: str) -> None:
        """Raise an error when the law holds two fields that exclude each other."""
        params = self.get_params(deep=False)
        if params[first] is not None and params[second] is not None:
            error_msg = f'`{first}` and `{second}` exclude each other. {fix}'
            raise self._get_error(error_msg)

    def _check_keys(self, name: str, value: object, known: Collection[str], required: Collection[str] = ()) -> None:
        """Raise an error for a settings dict with an unknown or a missing key."""
        if value is None:
            return
        if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
            error_msg = f'`{name}` must be a dict keyed by name, not {value!r}.'
            raise self._get_error(error_msg)
        for key in value:
            if key in MOVED_SETTINGS and key not in known:
                error_msg = f'`{name}` takes no key {key!r}. Give it as {MOVED_SETTINGS[key]}.'
                raise self._get_error(error_msg)
            if key not in known:
                error_msg = f'`{name}` takes no key {key!r}. Use one of {sorted(known)}.'
                raise self._get_error(error_msg)
        missing = [key for key in required if key not in value]
        if missing:
            error_msg = f'`{name}` needs the key {missing[0]!r}.'
            raise self._get_error(error_msg)

    @abstractmethod
    def _get_terms(self) -> list[BaseTerm]:
        """Return the terms the law holds, which the compiler reads in its place."""

    def _check(self) -> None:
        """Raise an error for a field the law cannot take.

        The interaction that states the law calls it when it is prepared. The law checks its label and every `Call` it
        holds as a field, and a child chains with `super()._check()` and then checks its own fields. Each error names
        the law, the field, and the fix.

        Raises:
            ValidationError:
                A field is invalid, named in the message.
        """
        params = self.get_params(deep=False)
        if not isinstance(params['label'], str):
            error_msg = f'`label` must be a string, not {params["label"]!r}.'
            raise self._get_error(error_msg)
        for value in params.values():
            if isinstance(value, Call):
                value._check()
