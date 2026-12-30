"""Define the abstract element, the component of a system that holds its states."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar, Self

from ..._tags import Tags
from ...errors import ValidationError
from ...types import Declaration, Visual
from ..base import BaseComponent, _State
from ..laws.terms import BaseTerm
from ..spaces import BaseSpace


class BaseElement(BaseComponent[BaseSpace]):
    """An abstract element, the component of a system that holds its values.

    An element holds the values of one thing or of a group of members, such as the height and mass of a ball in
    `Element('ball', states={'x': 10.0}, constants={'m': 1.0})`. A value that a law changes is a state, and every
    other value is a constant. A subclass takes each value as a plain argument of its `__init__` and stores it under
    the same name, as a scikit-learn estimator does. It holds no laws, which interactions state, and it is drawn as
    `_get_visual` returns, by default its private class attribute `_visual`, a tuple of the name of a visual of the
    engine, or a visual class, and the options it is built with, such as `('points', {'position': 'x'})`. Its
    subclasses hold a population in ecology, a chemical in a reactor, and an account in a bank.

    Read more in the user guide, under Elements.

    Args:
        label:
            The name of the element, unique among the components of its system, such as `'rabbits'`.

    Attributes:
        default_visual_:
            How the element is drawn by default, the `_visual` of its class.

    See Also:
        Element: Holds named values of one thing or of many members.

    Examples:
        >>> from skcomplex.components.elements import BaseElement
        >>> from skcomplex.systems import Element
        >>> ball = Element('ball', constants={'x': 10.0, 'm': 1.0})
        >>> isinstance(ball, BaseElement), ball.label
        (True, 'ball')
    """

    _visual: ClassVar[Visual] = ('scalars', {})

    values: Mapping[str, object] | None = None
    """The values given as data by name, or `None` for an element that declares its values."""

    def _prepare(self, context: BaseSpace | None = None) -> None:
        """Set `default_visual_`, the drawing of the element its class gives.

        Args:
            context:
                The space the element inherits from its system, which an element does not read.
        """
        self.default_visual_ = self._get_visual()

    def _get_visual(self) -> Visual:
        """Return how the element is drawn, the `_visual` of its class by default."""
        return self._visual

    def _get_compiler(self) -> object:
        """Return the compiler a value of the element names, or `None` for the general one.

        A value names a compiler through its own `_get_compiler`, as the Hilbert space of a quantum state names the
        compiler of operator dynamics, also when it is given in `values`. A subclass may name one itself, as a word that
        rewrites does.
        """
        given = self.values
        for value in [*self.get_params(deep=False).values(), *(given.values() if isinstance(given, dict) else ())]:
            named = getattr(value, '_get_compiler', None)
            if callable(named) and not isinstance(value, type):
                return named()
        return None

    def _prepare_in(self, context: BaseSpace | None = None) -> Self:
        """Prepare the element on its space, checking that it holds values and no laws.

        Laws come from interactions, so an element whose `_prepare` sets `laws_` is rejected. Gravity on a ball, for
        example, is an interaction whose `_prepare` sets
        `self.laws_ = [DynamicLaw(target=s.get_value('ball.x', order=2), rate=-s.get_value('g'))]`.

        Args:
            context:
                The space the element inherits from its system, or `None`.

        Returns:
            self:
                The prepared element.

        Raises:
            ValidationError:
                The `_prepare` of the element sets `laws_`.
        """
        if hasattr(self, 'laws_'):
            del self.laws_
        super()._prepare_in(context)
        if hasattr(self, 'laws_'):
            error_msg = (
                f'Element {self.label!r} sets laws_ in _prepare, but an element holds values only. Write the law in '
                'an interaction instead, such as a Gravity interaction whose _prepare sets '
                "self.laws_ = [DynamicLaw(target=s.get_value('ball.x', order=2), rate=-s.get_value('g'))]."
            )
            raise ValidationError(error_msg)
        return self

    def _get_domain_tags(self) -> frozenset[str]:
        """Return the domain tags of the states of the element."""
        domains = {fields['domain_tag'] for fields in self.get_states().values()}
        return frozenset(domain for domain in domains if domain is not None)

    def _get_tags(self) -> Tags:
        """Return the tags of the element.

        The tags are the domains of its states and the laws its class lists.
        """
        held = replace(BaseTerm._get_tags_of_laws(self._get_declared_laws()), domains=self._get_domain_tags())
        return replace(BaseComponent._get_tags(self), kind='element', system_tags=held)

    def get_states(self) -> dict[str, Declaration]:
        """Return the states of the element with their declarations.

        The states are those its class declares and those it takes as data, and a declaration is a dict of its kind
        and its fields, as `get_declarations` gives it.

        Returns:
            states:
                The declaration of every state, by name.
        """
        declarations = self._get_own_declarations()
        return {
            name: self._get_fields_of(declaration)
            for name, declaration in declarations.items()
            if isinstance(declaration, _State)
        }
